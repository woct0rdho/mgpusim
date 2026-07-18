package cu

import (
	"log"

	"github.com/sarchlab/akita/v5/mem/memprotocol"
	"github.com/sarchlab/akita/v5/messaging"
	"github.com/sarchlab/akita/v5/timing"
	"github.com/sarchlab/akita/v5/tracing"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/protocol"
	"github.com/sarchlab/mgpusim/v5/amd/sampling"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

// Scheduler does its job
type Scheduler interface {
	Run() bool
	Pause()
	Resume()
	Flush()
}

// SchedulerImpl implements scheduler
// A Scheduler is the controlling unit of a compute unit. It decides which
// wavefront to fetch and to issue.
type SchedulerImpl struct {
	cu                *ComputeUnit
	fetchArbiter      WfArbiter
	issueArbiter      WfArbiter
	internalExecuting []*wavefront.Wavefront

	barrierBuffer     []*wavefront.Wavefront
	barrierBufferSize int

	cyclesNoProgress                  int
	stopTickingAfterNCyclesNoProgress int

	isPaused bool
}

// NewScheduler returns a newly created scheduler, injecting dependency
// of the compute unit, the fetch arbiter, and the issue arbiter.
func NewScheduler(
	cu *ComputeUnit,
	fetchArbiter WfArbiter,
	issueArbiter WfArbiter,
) *SchedulerImpl {
	s := new(SchedulerImpl)
	s.cu = cu
	s.fetchArbiter = fetchArbiter
	s.issueArbiter = issueArbiter

	s.barrierBufferSize = cu.comp.Spec().Timing.Scheduler.BarrierBufferSize
	s.barrierBuffer = make([]*wavefront.Wavefront, 0, s.barrierBufferSize)

	s.stopTickingAfterNCyclesNoProgress =
		cu.comp.Spec().Timing.Scheduler.StopTickingAfterNoProgress

	return s
}

// Run runs scheduler
func (s *SchedulerImpl) Run() bool {
	madeProgress := false
	if s.isPaused == false {
		if s.cu.comp.Spec().Timing.Scoreboard.Enabled {
			madeProgress = s.tickScoreboards() || madeProgress
		}
		madeProgress = s.EvaluateInternalInst() || madeProgress
		madeProgress = s.DecodeNextInst() || madeProgress
		madeProgress = s.DoIssue() || madeProgress
		madeProgress = s.DoFetch() || madeProgress
	}
	if !madeProgress {
		s.cyclesNoProgress++
	} else {
		s.cyclesNoProgress = 0
	}

	if s.cyclesNoProgress > s.stopTickingAfterNCyclesNoProgress {
		return false
	}
	return true
}

func (s *SchedulerImpl) tickScoreboards() bool {
	ticked := false
	for _, wfPool := range s.cu.WfPools {
		for _, wf := range wfPool.wfs {
			if wf.Scoreboard != nil && wf.Scoreboard.AnyBusy() {
				wf.Scoreboard.Tick()
				ticked = true
			}
		}
	}
	return ticked
}

// DecodeNextInst checks
func (s *SchedulerImpl) DecodeNextInst() bool {
	madeProgress := false
	for _, wfPool := range s.cu.WfPools {
		for _, wf := range wfPool.wfs {
			if len(wf.InstBuffer) == 0 {
				wf.InstBufferStartPC = wf.PC() & 0xffffffffffffffc0
				continue
			}

			if wf.State != wavefront.WfReady {
				continue
			}

			if wf.InstToIssue != nil {
				continue
			}

			if !s.wfHasAtLeast4BytesInInstBuffer(wf) {
				continue
			}

			inst, err := s.cu.Decoder.Decode(
				wf.InstBuffer[wf.PC()-wf.InstBufferStartPC:])
			if err == nil {
				wf.InstToIssue = wavefront.NewInst(inst)
				madeProgress = true
			}
		}
	}
	return madeProgress
}

func (s *SchedulerImpl) wfHasAtLeast4BytesInInstBuffer(
	wf *wavefront.Wavefront,
) bool {
	return len(wf.InstBuffer[wf.PC()-wf.InstBufferStartPC:]) >= 4
}

// DoFetch function of the scheduler will fetch instructions from the
// instruction memory. It fetches for up to 4 wavefronts per cycle to
// reduce startup latency for streaming workloads.
func (s *SchedulerImpl) DoFetch() bool {
	madeProgress := false
	wfs := s.fetchArbiter.Arbitrate(s.cu.WfPools)

	fetchLimit := min(s.cu.comp.Spec().Timing.Frontend.FetchWidth, len(wfs))
	for idx := 0; idx < fetchLimit; idx++ {
		wf := wfs[idx]

		if len(wf.InstBuffer) == 0 {
			wf.InstBufferStartPC = wf.PC() & 0xffffffffffffffc0
		}
		addr := wf.InstBufferStartPC + uint64(len(wf.InstBuffer))
		addr = addr & 0xffffffffffffffc0
		req := memprotocol.ReadReq{
			MsgMeta: messaging.MsgMeta{
				ID:  timing.GetIDGenerator().Generate(),
				Src: s.cu.instMemPort().AsRemote(),
				Dst: s.cu.comp.State.InstMem,
			},
			Address:        addr,
			AccessByteSize: 64,
			PID:            wf.PID(),
		}

		if !s.cu.instMemPort().CanSend() {
			continue
		}

		s.cu.instMemPort().Send(req)

		info := new(InstFetchReqInfo)
		info.Wavefront = wf
		info.Req = req
		info.Address = addr
		info.FetchTaskID = timing.GetIDGenerator().Generate()
		s.cu.InFlightInstFetch = append(s.cu.InFlightInstFetch, info)
		wf.IsFetching = true
		if s.cu.FrontendStateTracker != nil {
			s.cu.FrontendStateTracker.RecordFetchRequest()
		}

		madeProgress = true

		tracing.StartTask(s.cu.comp, tracing.TaskStart{
			ID:       info.FetchTaskID,
			ParentID: wf.UID,
			Kind:     "fetch",
			What:     "fetch",
			// Give instruction fetch its own unit location instead of letting it
			// fall back to the bare CU name (singleKindLocation's default). That
			// keeps "one location, one kind": the bare CU name is no longer a task
			// row, and fetch can't collide with the sampled wavefront task (which
			// also used to fall back to the bare CU name).
			Location: s.cu.comp.Name() + ".InstFetcher",
		})
		if wf.InFlightInsts == 0 && !wfHasInstructionReady(wf) {
			// Fetching while nothing is in flight: the wavefront is stalled with no
			// instruction available, waiting on the fetch path. (A prefetch issued
			// while an instruction executes leaves InFlightInsts > 0 and is silent;
			// a fetch-ahead with decoded/available bytes is also silent because the
			// real blocker is the execution unit that has not accepted the ready
			// instruction yet.
			s.cu.markWfMilestone(wf, tracing.MilestoneKindHardwareResource,
				s.cu.comp.Name()+".InstFetcher")
		}
		tracing.TraceReqInitiate(s.cu.comp, req, info.FetchTaskID)
	}

	return madeProgress
}

// DoIssue function of the scheduler issues fetched instruction to the decoding
// units
func (s *SchedulerImpl) DoIssue() bool {
	madeProgress := false

	if s.isPaused == false {
		wfs := s.issueArbiter.Arbitrate(s.cu.WfPools)
		for _, wf := range wfs {
			if wf.InstToIssue.ExeUnit == insts.ExeUnitSpecial {
				madeProgress = s.issueToInternal(wf) || madeProgress

				continue
			}

			unit := s.getUnitToIssueTo(wf.InstToIssue.ExeUnit)
			if unit.CanAcceptWave() {
				wf.SetDynamicInst(wf.InstToIssue)
				wf.InstToIssue = nil

				s.cu.logInstTask(wf, wf.DynamicInst(), false)

				if wf.Scoreboard != nil {
					timingSpec := s.cu.comp.Spec().Timing
					latency := scoreboardLatency(
						timingSpec.Scoreboard,
						wf.DynamicInst().Inst,
					)
					latency += additionalOutstandingLoadDependentIntAddLatency(
						timingSpec.VALU,
						wf,
						wf.DynamicInst().Inst,
					)
					if latency > 0 {
						wf.Scoreboard.MarkBusy(wf.DynamicInst().Inst, latency)
					}
				}

				s.recordWaveIssue(wf, wf.DynamicInst())

				unit.AcceptWave(wf)
				wf.State = wavefront.WfRunning

				madeProgress = true
			}
		}
	}
	return madeProgress
}

func (s *SchedulerImpl) issueToInternal(wf *wavefront.Wavefront) bool {
	wf.SetDynamicInst(wf.InstToIssue)
	wf.InstToIssue = nil
	s.internalExecuting = append(s.internalExecuting, wf)
	wf.State = wavefront.WfRunning

	s.cu.logInstTask(wf, wf.DynamicInst(), false)
	s.recordWaveIssue(wf, wf.DynamicInst())

	return true
}

func (s *SchedulerImpl) getUnitToIssueTo(u insts.ExeUnit) SubComponent {
	switch u {
	case insts.ExeUnitBranch:
		return s.cu.BranchUnit
	case insts.ExeUnitLDS:
		return s.cu.LDSDecoder
	case insts.ExeUnitVALU:
		return s.cu.VectorDecoder
	case insts.ExeUnitVMem:
		return s.cu.VectorMemDecoder
	case insts.ExeUnitScalar:
		return s.cu.ScalarDecoder
	default:
		log.Panic("not sure where to dispatch the instruction")
	}
	return nil
}

// EvaluateInternalInst updates the status of the instruction being executed
// in the scheduler.
//
//nolint:funlen
func (s *SchedulerImpl) EvaluateInternalInst() bool {
	if s.internalExecuting == nil {
		return false
	}

	madeProgress := false

	newExecuting := make([]*wavefront.Wavefront, 0)
	for _, executing := range s.internalExecuting {
		instProgress := false
		instCompleted := false
		passBarrier := false
		instName := executing.Inst().InstName

		switch {
		case instName == "s_endpgm" || executing.Inst().Opcode == 1:
			instProgress, instCompleted = s.evalSEndPgm(executing)
		case instName == "s_barrier" || executing.Inst().Opcode == 10:
			instProgress, instCompleted, passBarrier = s.evalSBarrier(executing)

			if passBarrier {
				s.removeAllWfFromInternalExecuting(executing.WG, &newExecuting)
				s.removeAllWfFromInternalExecuting(
					executing.WG, &s.internalExecuting)
			}
		case instName == "s_waitcnt" || executing.Inst().Opcode == 12:
			instProgress, instCompleted = s.evalSWaitCnt(executing)
		case instName == "s_waitcnt_vmcnt":
			instProgress, instCompleted = s.evalSWaitCntVMCnt(executing)
		case instName == "s_waitcnt_lgkmcnt":
			instProgress, instCompleted = s.evalSWaitCntLGKMCnt(executing)
		case instName == "s_waitcnt_expcnt", instName == "s_waitcnt_vscnt":
			instProgress, instCompleted = s.evalSWaitCntNoOp(executing)
		case instName == "s_waitcnt_depctr":
			instProgress, instCompleted = s.evalSWaitCntDepCtr(executing)
		case instName == "s_clause":
			instProgress, instCompleted = s.evalSClause(executing)
		case instName == "s_delay_alu":
			instProgress, instCompleted = s.evalSDelayALU(executing)
		case instName == "s_setprio":
			instProgress, instCompleted = s.evalSSetPrio(executing)
		case instName == "buffer_gl0_inv":
			instProgress, instCompleted = s.evalBufferGL0Inv(executing)
		default:
			// The program has to make progress
			s.clearClauseState(executing)
			s.cu.UpdatePCAndSetReady(executing)
			instProgress = true
			instCompleted = true
		}
		madeProgress = instProgress || madeProgress

		if instCompleted {
			s.cu.logInstTask(executing, executing.DynamicInst(), true)
		} else {
			newExecuting = append(newExecuting, executing)
		}
	}

	s.internalExecuting = newExecuting

	return madeProgress
}

func (s *SchedulerImpl) evalSEndPgm(
	wf *wavefront.Wavefront,
) (madeProgress bool, instCompleted bool) {
	if wf.OutstandingVectorMemAccess > 0 ||
		wf.OutstandingScalarMemAccess > 0 {
		return false, false
	}

	// sampling
	now := s.cu.CurrentTime()
	if *sampling.SampledRunnerFlag {
		issuetime, found := s.cu.wftime[wf.UID]
		if found {
			finishtime := now
			wf.FinishTime = finishtime
			wf.IssueTime = issuetime
			delete(s.cu.wftime, wf.UID)
		}
	}

	allCompleted := s.areAllOtherWfsInWGCompleted(wf.WG, wf)

	// The only path that cannot retire this tick is the work-group-completing
	// one when the ACE port is full. Decide that here, before emitting the
	// milestone, so a retry does not re-emit it.
	if allCompleted && !s.cu.acePort().CanSend() {
		return false, false
	}

	// S_ENDPGM will retire this tick: mark the end of the drain wait exactly
	// once, before any branch below ends the inst task (the barrier and
	// executing paths close it via logInstTask).
	s.markMemDrained(wf, "s_endpgm")

	// Cap the wavefront's final execution burst with a work milestone before it
	// completes. The tail can keep InFlightInsts > 0 (e.g. a long outstanding
	// VMem) right up to S_ENDPGM, so no count->0 work milestone fires on its own;
	// without this the busy tail would be left unattributed.
	s.cu.markWfMilestone(wf, tracing.MilestoneKindWork, "execution")

	if allCompleted {
		s.sendWGCompletionMessage(wf.WG)

		wf.State = wavefront.WfCompleted

		s.resetRegisterValue(wf)
		s.cu.clearWGResource(wf.WG)

		tracing.EndTask(s.cu.comp, tracing.TaskEnd{ID: wf.UID})
		tracing.TraceReqComplete(s.cu.comp, wf.WG.MapReq)
	} else if s.areAllOtherWfsInWGAtBarrier(wf.WG, wf) {
		s.passBarrier(wf.WG)
		s.resetRegisterValue(wf)

		wf.State = wavefront.WfCompleted

		tracing.EndTask(s.cu.comp, tracing.TaskEnd{ID: wf.UID})
	} else if s.atLeaseOneWfIsExecuting(wf.WG) {
		s.resetRegisterValue(wf)

		wf.State = wavefront.WfCompleted

		s.cu.logInstTask(wf, wf.DynamicInst(), true)
		tracing.EndTask(s.cu.comp, tracing.TaskEnd{ID: wf.UID})
	} else {
		panic("never")
	}

	return true, true
}

func (s *SchedulerImpl) areAllOtherWfsInWGCompleted(
	wg *wavefront.WorkGroup,
	currWf *wavefront.Wavefront,
) bool {
	for _, wf := range wg.Wfs {
		if wf == currWf {
			continue
		}

		if wf.State != wavefront.WfCompleted {
			return false
		}
	}

	return true
}

func (s *SchedulerImpl) atLeaseOneWfIsExecuting(
	wg *wavefront.WorkGroup,
) bool {
	for _, wf := range wg.Wfs {
		if wf.State == wavefront.WfRunning || wf.State == wavefront.WfReady {
			return true
		}
	}

	return false
}

func (s *SchedulerImpl) sendWGCompletionMessage(
	wg *wavefront.WorkGroup,
) (done bool) {
	mapReq := wg.MapReq
	dispatcher := mapReq.Src

	msg := protocol.WGCompletionMsg{
		MsgMeta: messaging.MsgMeta{
			ID:  timing.GetIDGenerator().Generate(),
			Src: s.cu.acePort().AsRemote(),
			Dst: dispatcher,
		},
		RspToIDs: []uint64{mapReq.ID},
	}

	if !s.cu.acePort().CanSend() {
		return false
	}

	s.cu.acePort().Send(msg)

	return true
}

func (s *SchedulerImpl) areAllOtherWfsInWGAtBarrier(
	wg *wavefront.WorkGroup,
	currWf *wavefront.Wavefront,
) bool {
	for _, wf := range wg.Wfs {
		if wf == currWf {
			continue
		}

		if wf.State != wavefront.WfAtBarrier &&
			wf.State != wavefront.WfCompleted {
			return false
		}
	}

	return true
}

func (s *SchedulerImpl) resetRegisterValue(wf *wavefront.Wavefront) {
	if wf.CodeObject.WIVgprCount > 0 {
		vRegFile := s.cu.VRegFile[wf.SIMDID].(*SimpleRegisterFile)
		vRegStorage := vRegFile.storage
		data := make([]byte, wf.CodeObject.WIVgprCount*4)
		for i := 0; i < wf.LaneCount(); i++ {
			offset := uint64(wf.VRegOffset + vRegFile.ByteSizePerLane*i)
			copy(vRegStorage[offset:], data)
		}
	}

	if wf.CodeObject.WFSgprCount > 0 {
		sRegFile := s.cu.SRegFile.(*SimpleRegisterFile)
		sRegStorage := sRegFile.storage
		data := make([]byte, wf.CodeObject.WFSgprCount*4)
		offset := uint64(wf.SRegOffset)
		copy(sRegStorage[offset:], data)
	}
}

func (s *SchedulerImpl) evalSBarrier(
	wf *wavefront.Wavefront,
) (madeProgress bool, instCompleted bool, passBarrier bool) {
	if len(wf.WG.Wfs) <= 1 {
		s.cu.UpdatePCAndSetReady(wf)
		return true, true, false
	}

	wf.State = wavefront.WfAtBarrier

	wg := wf.WG
	allAtBarrier := s.areAllWfInWGAtBarrier(wg)

	if allAtBarrier {
		s.passBarrier(wg)
		return true, true, true
	}

	if len(s.barrierBuffer) < s.barrierBufferSize {
		s.barrierBuffer = append(s.barrierBuffer, wf)
		return true, true, false
	}

	return false, false, false
}

func (s *SchedulerImpl) areAllWfInWGAtBarrier(wg *wavefront.WorkGroup) bool {
	for _, wf := range wg.Wfs {
		if wf.State != wavefront.WfAtBarrier {
			return false
		}
	}
	return true
}

func (s *SchedulerImpl) passBarrier(
	wg *wavefront.WorkGroup,
) {
	s.removeAllWfFromBarrierBuffer(wg)
	s.setAllWfStateToReady(wg)
}

func (s *SchedulerImpl) setAllWfStateToReady(
	wg *wavefront.WorkGroup,
) {
	for _, wf := range wg.Wfs {
		s.cu.logInstTask(wf, wf.DynamicInst(), true)

		if wf.State == wavefront.WfCompleted {
			continue
		}

		s.cu.UpdatePCAndSetReady(wf)
	}
}

func (s *SchedulerImpl) removeAllWfFromBarrierBuffer(wg *wavefront.WorkGroup) {
	newBarrierBuffer := make([]*wavefront.Wavefront, 0, s.barrierBufferSize)
	for _, wavefront := range s.barrierBuffer {
		if wavefront.WG != wg {
			newBarrierBuffer = append(newBarrierBuffer, wavefront)
		}
	}
	s.barrierBuffer = newBarrierBuffer
}

func (s *SchedulerImpl) removeAllWfFromInternalExecuting(
	wg *wavefront.WorkGroup,
	internalExecuting *[]*wavefront.Wavefront,
) {
	newInternalExecuting := make([]*wavefront.Wavefront, 0)
	for _, wavefront := range *internalExecuting {
		if wavefront.WG != wg {
			newInternalExecuting = append(newInternalExecuting, wavefront)
		}
	}
	*internalExecuting = newInternalExecuting
}

func (s *SchedulerImpl) evalSWaitCnt(
	wf *wavefront.Wavefront,
) (madeProgress bool, instCompleted bool) {
	done := true
	inst := wf.Inst()

	if wf.OutstandingScalarMemAccess > inst.LKGMCNT {
		done = false
	}

	if wf.OutstandingVectorMemAccess > inst.VMCNT {
		done = false
	}

	if done {
		// The outstanding memory accesses the S_WAITCNT was waiting on have
		// drained to the requested counts: mark the end of that wait.
		s.markMemDrained(wf, "s_waitcnt")
		s.cu.UpdatePCAndSetReady(wf)
		return true, true
	}

	return false, false
}

func (s *SchedulerImpl) evalSWaitCntVMCnt(
	wf *wavefront.Wavefront,
) (madeProgress bool, instCompleted bool) {
	limit := 0
	if wf.Inst().SImm16 != nil {
		limit = int(uint16(wf.Inst().SImm16.IntValue))
	}

	if wf.OutstandingVectorMemAccess > limit {
		return false, false
	}

	s.markMemDrained(wf, "s_waitcnt_vmcnt")
	s.cu.UpdatePCAndSetReady(wf)
	return true, true
}

func (s *SchedulerImpl) evalSWaitCntLGKMCnt(
	wf *wavefront.Wavefront,
) (madeProgress bool, instCompleted bool) {
	limit := 0
	if wf.Inst().SImm16 != nil {
		limit = int(uint16(wf.Inst().SImm16.IntValue))
	}

	if wf.OutstandingScalarMemAccess > limit {
		return false, false
	}

	s.markMemDrained(wf, "s_waitcnt_lgkmcnt")
	s.cu.UpdatePCAndSetReady(wf)
	return true, true
}

func (s *SchedulerImpl) evalSWaitCntNoOp(
	wf *wavefront.Wavefront,
) (madeProgress bool, instCompleted bool) {
	s.cu.UpdatePCAndSetReady(wf)
	return true, true
}

// markMemDrained records a "data" milestone on a wavefront's instruction task,
// marking the moment the memory accesses it was waiting on have drained.
func (s *SchedulerImpl) markMemDrained(wf *wavefront.Wavefront, what string) {
	tracing.AddMilestone(s.cu.comp, tracing.Milestone{
		TaskID: wf.DynamicInst().ID,
		Kind:   tracing.MilestoneKindData,
		What:   what,
	})
}

func (s *SchedulerImpl) evalSWaitCntDepCtr(
	wf *wavefront.Wavefront,
) (madeProgress bool, instCompleted bool) {
	usesOnlyVaVdst := false
	if wf.Scoreboard != nil {
		sb := wf.Scoreboard
		inst := wf.Inst()
		usesOnlyVaVdst = inst.DepCtrHoldCnt == 1 &&
			inst.DepCtrSaSdst == 1 &&
			inst.DepCtrVaSdst == 7 &&
			inst.DepCtrVaSsrc == 1 &&
			inst.DepCtrVaVcc == 1 &&
			inst.DepCtrVmVsrc == 7

		if usesOnlyVaVdst && inst.DepCtrVaVdst == 0 {
			if sb.AnyLoadBusy() {
				wf.WaitCntDepCtrDelay = 0
				return false, false
			}
		} else if sb.AnyVGPRBusy() {
			wf.WaitCntDepCtrDelay = 0
			return false, false
		}
	}

	if usesOnlyVaVdst && wf.Inst().DepCtrVaVdst == 0 {
		if wf.WaitCntDepCtrDelay == 0 {
			wf.WaitCntDepCtrDelay =
				s.cu.comp.Spec().Timing.Scheduler.WaitCntDepCtrVaVdstLatency
			return false, false
		}

		wf.WaitCntDepCtrDelay--
		if wf.WaitCntDepCtrDelay > 0 {
			return false, false
		}
	}

	wf.WaitCntDepCtrDelay = 0
	if usesOnlyVaVdst && wf.Inst().DepCtrVaVdst == 0 && wf.HasLastVectorLoadDst {
		wf.PostDepCtrLoadConsumerBonusCount =
			s.cu.comp.Spec().Timing.VALU.PostDepCtrLoadConsumerBonusCount
	}

	s.cu.UpdatePCAndSetReady(wf)
	return true, true
}

func (s *SchedulerImpl) evalSClause(
	wf *wavefront.Wavefront,
) (madeProgress bool, instCompleted bool) {
	length := 0
	if wf.Inst().SImm16 != nil {
		length = int(uint16(wf.Inst().SImm16.IntValue)&0x3f) + 1
	}

	if length >= 2 && length <= 63 {
		wf.PendingClauseLength = length
		wf.ActiveClauseLength = 0
	}

	s.cu.UpdatePCAndSetReady(wf)
	return true, true
}

func (s *SchedulerImpl) evalSDelayALU(
	wf *wavefront.Wavefront,
) (madeProgress bool, instCompleted bool) {
	wf.DelayALURules = s.decodeDelayALURules(wf)
	s.cu.UpdatePCAndSetReady(wf)
	return true, true
}

func (s *SchedulerImpl) evalSSetPrio(
	wf *wavefront.Wavefront,
) (madeProgress bool, instCompleted bool) {
	if wf.Inst().SImm16 != nil {
		wf.UserPriority = uint8(uint16(wf.Inst().SImm16.IntValue) & 0x3)
	}

	s.cu.UpdatePCAndSetReady(wf)
	return true, true
}

func (s *SchedulerImpl) evalBufferGL0Inv(
	wf *wavefront.Wavefront,
) (madeProgress bool, instCompleted bool) {
	s.cu.UpdatePCAndSetReady(wf)
	return true, true
}

func (s *SchedulerImpl) recordWaveIssue(wf *wavefront.Wavefront, inst *wavefront.Inst) {
	if inst == nil || inst.Inst == nil {
		return
	}

	if wf.PendingClauseLength > 0 {
		s.startPendingClause(wf, inst.Inst)
	}

	s.consumeDelayALURules(wf)
	currentCycle := s.currentCycle()

	switch inst.ExeUnit {
	case insts.ExeUnitVALU:
		s.recordVALUIssueCycle(wf, currentCycle)
	case insts.ExeUnitScalar, insts.ExeUnitBranch, insts.ExeUnitSpecial:
		wf.LastScalarIssueCycle = currentCycle
		wf.HasScalarIssue = true
	}

	if s.cu.comp.Spec().Timing.VectorMemory.EnableGlobalLoadB128HotReload &&
		isGlobalLoadB128Inst(inst.Inst) {
		if wf.HasIssuedGlobalLoadB128 {
			wf.LastGlobalLoadB128IssueGap = wf.IssuedInstsSinceLastGlobalLoadB128Issue
			wf.HasLastGlobalLoadB128IssueGap = true
		} else {
			wf.HasLastGlobalLoadB128IssueGap = false
		}
		wf.IssuedInstsSinceLastGlobalLoadB128Issue = 0
	} else if wf.HasIssuedGlobalLoadB128 {
		wf.IssuedInstsSinceLastGlobalLoadB128Issue++
	}

	if wf.ActiveClauseLength > 0 {
		if inst.ExeUnit == wf.ActiveClauseExeUnit {
			wf.ActiveClauseLength--
			if wf.ActiveClauseLength == 0 {
				wf.ActiveClauseExeUnit = 0
			}
		} else {
			s.clearClauseState(wf)
		}
	}
}

func (s *SchedulerImpl) startPendingClause(wf *wavefront.Wavefront, inst *insts.Inst) {
	if inst == nil || inst.ExeUnit == insts.ExeUnitSpecial ||
		inst.ExeUnit == insts.ExeUnitScalar || inst.ExeUnit == insts.ExeUnitBranch {
		wf.PendingClauseLength = 0
		return
	}

	wf.ActiveClauseExeUnit = inst.ExeUnit
	wf.ActiveClauseLength = wf.PendingClauseLength
	wf.PendingClauseLength = 0
}

func (s *SchedulerImpl) clearClauseState(wf *wavefront.Wavefront) {
	wf.PendingClauseLength = 0
	wf.ActiveClauseLength = 0
	wf.ActiveClauseExeUnit = 0
}

func (s *SchedulerImpl) recordVALUIssueCycle(wf *wavefront.Wavefront, cycle uint64) {
	if wf.RecentVALUIssueCount < len(wf.RecentVALUIssueCycles) {
		wf.RecentVALUIssueCount++
	}

	for i := wf.RecentVALUIssueCount - 1; i > 0; i-- {
		wf.RecentVALUIssueCycles[i] = wf.RecentVALUIssueCycles[i-1]
	}

	wf.RecentVALUIssueCycles[0] = cycle
}

func (s *SchedulerImpl) currentCycle() uint64 {
	return s.cu.comp.Spec().Freq.Cycle(s.cu.CurrentTime())
}

func (s *SchedulerImpl) decodeDelayALURules(wf *wavefront.Wavefront) []wavefront.DelayALURule {
	inst := wf.Inst()
	if inst == nil || inst.SImm16 == nil {
		return nil
	}

	encoded := uint16(inst.SImm16.IntValue)
	instID0 := int(encoded & 0xf)
	instSkip := int((encoded >> 4) & 0x7)
	instID1 := int((encoded >> 7) & 0xf)

	rules := make([]wavefront.DelayALURule, 0, 2)
	if readyCycle, ok := s.delayALUReadyCycle(wf, instID0); ok {
		rules = append(rules, wavefront.DelayALURule{InstructionOffset: 0, ReadyCycle: readyCycle})
	}

	if readyCycle, ok := s.delayALUReadyCycle(wf, instID1); ok {
		rules = append(rules, wavefront.DelayALURule{
			InstructionOffset: delayALUInstructionOffset(instSkip),
			ReadyCycle:        readyCycle,
		})
	}

	return rules
}

func (s *SchedulerImpl) delayALUReadyCycle(wf *wavefront.Wavefront, depCode int) (uint64, bool) {
	switch {
	case depCode == 0:
		return 0, false
	case depCode >= 1 && depCode <= 4:
		if depCode > wf.RecentVALUIssueCount {
			return 0, false
		}
		latency := s.cu.comp.Spec().Timing.Scheduler.DelayALUVectorDependencyLatency
		return wf.RecentVALUIssueCycles[depCode-1] + uint64(latency), true
	case depCode >= 5 && depCode <= 7:
		index := depCode - 4
		if index > wf.RecentVALUIssueCount {
			return 0, false
		}
		latency := s.cu.comp.Spec().Timing.Scheduler.DelayALUVectorDependencyLatency
		return wf.RecentVALUIssueCycles[index-1] + uint64(latency), true
	case depCode >= 9 && depCode <= 11:
		if !wf.HasScalarIssue {
			return 0, false
		}
		return wf.LastScalarIssueCycle + uint64(depCode-8), true
	default:
		return 0, false
	}
}

func (s *SchedulerImpl) consumeDelayALURules(wf *wavefront.Wavefront) {
	if len(wf.DelayALURules) == 0 {
		return
	}

	remaining := make([]wavefront.DelayALURule, 0, len(wf.DelayALURules))
	for _, rule := range wf.DelayALURules {
		if rule.InstructionOffset == 0 {
			continue
		}

		rule.InstructionOffset--
		remaining = append(remaining, rule)
	}

	wf.DelayALURules = remaining
}

func delayALUInstructionOffset(instSkip int) int {
	switch instSkip {
	case 0:
		return 0
	case 1:
		return 1
	case 2:
		return 2
	case 3:
		return 3
	case 4:
		return 4
	case 5:
		return 5
	default:
		return 0
	}
}

// Pause pauses
func (s *SchedulerImpl) Pause() {
	s.isPaused = true
}

// Resume resumes
func (s *SchedulerImpl) Resume() {
	s.isPaused = false
}

// Flush flushes
func (s *SchedulerImpl) Flush() {
	s.barrierBuffer = nil
	s.internalExecuting = nil
}
