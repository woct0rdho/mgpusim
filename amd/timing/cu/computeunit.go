package cu

import (
	"log"
	"reflect"

	"github.com/sarchlab/akita/v5/hooking"
	"github.com/sarchlab/akita/v5/mem/memprotocol"
	"github.com/sarchlab/akita/v5/messaging"
	"github.com/sarchlab/akita/v5/timing"
	"github.com/sarchlab/akita/v5/tracing"
	"github.com/sarchlab/mgpusim/v5/amd/emu"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/kernels"
	"github.com/sarchlab/mgpusim/v5/amd/protocol"
	"github.com/sarchlab/mgpusim/v5/amd/sampling"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

// A ComputeUnit provides a detailed and accurate simulation of a GCN3
// ComputeUnit. It is the (single) middleware of the timing compute-unit
// component: its Tick method reproduces the v4 ComputeUnit.Tick body, and it
// also serves as the timing.Handler for wavefront-completion events.
//
// TODO(akita5): state purity — the fields below (wavefront pools, in-flight
// access records, sub-units, register files) hold pointers and cannot live in
// the component State yet.
type ComputeUnit struct {
	comp   *Comp
	engine timing.EventScheduler

	// Handler IDs that the custom events of this CU dispatch on.
	wfCompletionHandlerID string

	WfDispatcher WfDispatcher
	Decoder      emu.Decoder
	WfPools      []*WavefrontPool

	InFlightInstFetch            []*InstFetchReqInfo
	InFlightScalarMemAccess      []*ScalarMemAccessInfo
	InFlightVectorMemAccess      []VectorMemAccessInfo
	pendingVectorLoadCompletions []pendingVectorLoadCompletion

	shadowInFlightInstFetch       []*InstFetchReqInfo
	shadowInFlightScalarMemAccess []*ScalarMemAccessInfo
	shadowInFlightVectorMemAccess []VectorMemAccessInfo

	Scheduler        Scheduler
	BranchUnit       SubComponent
	VectorMemDecoder SubComponent
	VectorMemUnit    SubComponent
	ScalarDecoder    SubComponent
	VectorDecoder    SubComponent
	LDSDecoder       SubComponent
	ScalarUnit       SubComponent
	SIMDUnit         []SubComponent
	LDSUnit          SubComponent
	SRegFile         RegisterFile
	VRegFile         []RegisterFile

	// Port instances, resolved lazily from the component (ports are assigned
	// externally after Build). Tests may set these fields directly.
	ToACE       messaging.Port
	ToInstMem   messaging.Port
	ToScalarMem messaging.Port
	ToVectorMem messaging.Port
	ToCP        messaging.Port

	// wftime records, for sampling, the time each wavefront was mapped.
	wftime map[uint64]timing.VTimeInPicoSec

	WavefrontStateTracker      *WavefrontStateTracker
	FrontendStateTracker       *FrontendStateTracker
	SchedulerPopulationTracker *SchedulerPopulationTracker
}

type pendingVectorLoadCompletion struct {
	wf        *wavefront.Wavefront
	inst      *wavefront.Inst
	remaining int
}

// Comp returns the component this middleware belongs to.
func (cu *ComputeUnit) Comp() *Comp {
	return cu.comp
}

func (cu *ComputeUnit) acePort() messaging.Port {
	if cu.ToACE == nil {
		cu.ToACE = cu.comp.GetPortByName(DispatchPortName)
	}

	return cu.ToACE
}

func (cu *ComputeUnit) instMemPort() messaging.Port {
	if cu.ToInstMem == nil {
		cu.ToInstMem = cu.comp.GetPortByName(InstMemPortName)
	}

	return cu.ToInstMem
}

func (cu *ComputeUnit) scalarMemPort() messaging.Port {
	if cu.ToScalarMem == nil {
		cu.ToScalarMem = cu.comp.GetPortByName(ScalarMemPortName)
	}

	return cu.ToScalarMem
}

func (cu *ComputeUnit) vectorMemPort() messaging.Port {
	if cu.ToVectorMem == nil {
		cu.ToVectorMem = cu.comp.GetPortByName(VectorMemPortName)
	}

	return cu.ToVectorMem
}

func (cu *ComputeUnit) cpPort() messaging.Port {
	if cu.ToCP == nil {
		cu.ToCP = cu.comp.GetPortByName(CtrlPortName)
	}

	return cu.ToCP
}

// CurrentTime returns the current simulation time.
func (cu *ComputeUnit) CurrentTime() timing.VTimeInPicoSec {
	return cu.comp.CurrentTime()
}

// Tick ticks. The order of the four phases reproduces the v4
// ComputeUnit.Tick body exactly.
func (cu *ComputeUnit) Tick() bool {
	madeProgress := false

	madeProgress = cu.runPipeline() || madeProgress
	madeProgress = cu.sendToCP() || madeProgress
	madeProgress = cu.processInput() || madeProgress
	madeProgress = cu.doFlush() || madeProgress

	if cu.FrontendStateTracker != nil {
		cu.FrontendStateTracker.Tick()
	}

	if cu.SchedulerPopulationTracker != nil {
		cu.SchedulerPopulationTracker.Tick()
	}

	if cu.WavefrontStateTracker != nil {
		cu.WavefrontStateTracker.Tick()
	}

	return madeProgress
}

//nolint:gocyclo
func (cu *ComputeUnit) runPipeline() bool {
	madeProgress := false

	if !cu.comp.State.IsPaused {
		madeProgress = cu.advancePendingVectorLoadCompletions() || madeProgress
		madeProgress = cu.BranchUnit.Run() || madeProgress
		madeProgress = cu.ScalarUnit.Run() || madeProgress
		madeProgress = cu.ScalarDecoder.Run() || madeProgress
		for _, simdUnit := range cu.SIMDUnit {
			madeProgress = simdUnit.Run() || madeProgress
		}
		madeProgress = cu.VectorDecoder.Run() || madeProgress
		madeProgress = cu.LDSUnit.Run() || madeProgress
		madeProgress = cu.LDSDecoder.Run() || madeProgress
		madeProgress = cu.VectorMemUnit.Run() || madeProgress
		madeProgress = cu.VectorMemDecoder.Run() || madeProgress
		madeProgress = cu.Scheduler.Run() || madeProgress
	}

	return madeProgress
}

func (cu *ComputeUnit) advancePendingVectorLoadCompletions() bool {
	madeProgress := false
	remaining := cu.pendingVectorLoadCompletions[:0]

	for _, completion := range cu.pendingVectorLoadCompletions {
		if completion.remaining > 0 {
			completion.remaining--
		}

		if completion.remaining > 0 {
			remaining = append(remaining, completion)
			continue
		}

		cu.finalizeVectorLoadCompletion(completion.wf, completion.inst, true)
		madeProgress = true
	}

	cu.pendingVectorLoadCompletions = remaining
	return madeProgress
}

func (cu *ComputeUnit) doFlush() bool {
	madeProgress := false
	if cu.comp.State.IsFlushing {
		// If a flush request arrives before the shadow buffer requests have
		// been sent out.
		if cu.comp.State.IsSendingOutShadowBufferReqs {
			madeProgress =
				cu.reInsertShadowBufferReqsToOriginalBuffers() || madeProgress
		}
		madeProgress = cu.flushPipeline() || madeProgress
	}

	if cu.comp.State.IsSendingOutShadowBufferReqs {
		madeProgress = cu.checkShadowBuffers() || madeProgress
	}

	return madeProgress
}

func (cu *ComputeUnit) processInput() bool {
	madeProgress := false

	state := &cu.comp.State
	if !state.IsPaused || state.IsSendingOutShadowBufferReqs {
		madeProgress = cu.processInputFromACE() || madeProgress
		madeProgress = cu.processInputFromInstMem() || madeProgress
		madeProgress = cu.processInputFromScalarMem() || madeProgress
		madeProgress = cu.processInputFromVectorMem() || madeProgress
	}

	madeProgress = cu.processInputFromCP() || madeProgress

	return madeProgress
}

func (cu *ComputeUnit) processInputFromCP() bool {
	req := cu.cpPort().PeekIncoming()
	if req == nil {
		return false
	}

	switch req := req.(type) {
	case protocol.CUPipelineRestartReq:
		return cu.handlePipelineResume(req)
	case protocol.CUPipelineFlushReq:
		return cu.handlePipelineFlushReq(req)
	default:
		panic("unknown msg type")
	}
}

func (cu *ComputeUnit) handlePipelineFlushReq(
	req protocol.CUPipelineFlushReq,
) bool {
	state := &cu.comp.State
	state.IsFlushing = true
	state.HasFlushReq = true
	state.FlushReqID = req.ID
	state.FlushReqSrc = req.Src

	cu.cpPort().RetrieveIncoming()

	return true
}

func (cu *ComputeUnit) handlePipelineResume(
	req protocol.CUPipelineRestartReq,
) bool {
	// v4 sent the restart response unconditionally and panicked when the
	// port was full. v5 ports panic on Send when full, so the request stays
	// queued until the response can go out.
	if !cu.cpPort().CanSend() {
		return false
	}

	state := &cu.comp.State
	state.IsSendingOutShadowBufferReqs = true

	rsp := protocol.CUPipelineRestartRsp{
		MsgMeta: messaging.MsgMeta{
			ID:    timing.GetIDGenerator().Generate(),
			Src:   cu.cpPort().AsRemote(),
			Dst:   req.Src,
			RspTo: req.ID,
		},
	}
	cu.cpPort().Send(rsp)

	cu.cpPort().RetrieveIncoming()

	return true
}

func (cu *ComputeUnit) sendToCP() bool {
	state := &cu.comp.State
	if !state.HasPendingCPRsp {
		return false
	}

	if !cu.cpPort().CanSend() {
		return false
	}

	rsp := protocol.CUPipelineFlushRsp{
		MsgMeta: messaging.MsgMeta{
			ID:    timing.GetIDGenerator().Generate(),
			Src:   cu.cpPort().AsRemote(),
			Dst:   state.PendingCPRspDst,
			RspTo: state.PendingCPRspTo,
		},
	}
	cu.cpPort().Send(rsp)

	state.HasPendingCPRsp = false

	return true
}

func (cu *ComputeUnit) flushPipeline() bool {
	state := &cu.comp.State

	if !state.HasFlushReq {
		return false
	}

	if state.IsHandlingWfCompletionEvent {
		return false
	}

	cu.shadowInFlightInstFetch = nil
	cu.shadowInFlightScalarMemAccess = nil
	cu.shadowInFlightVectorMemAccess = nil

	cu.populateShadowBuffers()
	cu.endInflightTracingTasks()
	cu.setWavesToReady()
	cu.Scheduler.Flush()
	cu.flushInternalComponents()
	cu.Scheduler.Pause()
	state.IsPaused = true

	state.HasPendingCPRsp = true
	state.PendingCPRspDst = state.FlushReqSrc
	state.PendingCPRspTo = state.FlushReqID
	state.HasFlushReq = false
	state.IsFlushing = false

	return true
}

func (cu *ComputeUnit) flushInternalComponents() {
	cu.BranchUnit.Flush()

	cu.ScalarUnit.Flush()
	cu.ScalarDecoder.Flush()

	for _, simdUnit := range cu.SIMDUnit {
		simdUnit.Flush()
	}

	cu.VectorDecoder.Flush()
	cu.LDSUnit.Flush()
	cu.LDSDecoder.Flush()
	cu.VectorMemDecoder.Flush()
	cu.VectorMemUnit.Flush()
}

// endInflightTracingTasks ends the tracing tasks that a pipeline flush drops,
// so they do not leak as started-never-ended. A flush resets every running
// wavefront to WfReady (setWavesToReady) and clears the sub-unit pipeline
// stages and the scheduler's internalExecuting slice; an instruction sitting in
// one of those stages is re-issued from scratch (with a new ID) after the
// restart, so its "inst" task would otherwise never end. Such a wavefront is in
// the WfRunning state, so ending the inst task of every running wavefront
// covers all sub-unit stages and internalExecuting uniformly.
//
// In-flight memory accesses are not dropped: they are preserved in the shadow
// buffers and re-sent, and their inst tasks end when the (shadowed) response
// returns. Those wavefronts have already advanced past the issuing instruction
// and sit in WfReady, so the WfRunning filter correctly skips them and the inst
// task is not double-ended. The shadowed accesses' req_out tasks are ended in
// populateShadowBuffers, where the re-send regenerates the message ID.
func (cu *ComputeUnit) endInflightTracingTasks() {
	for _, wfPool := range cu.WfPools {
		for _, wf := range wfPool.wfs {
			if wf.State != wavefront.WfRunning {
				continue
			}

			if inst := wf.DynamicInst(); inst != nil {
				// This running inst's task is force-ended here, bypassing
				// logInstTask, so keep the in-flight counter balanced.
				if wf.InFlightInsts > 0 {
					wf.InFlightInsts--
				}
				tracing.EndTaskOnReset(cu.comp, inst.ID)
			}
		}
	}
}

func (cu *ComputeUnit) processInputFromACE() bool {
	req := cu.acePort().RetrieveIncoming()
	if req == nil {
		return false
	}

	switch req := req.(type) {
	case protocol.MapWGReq:
		return cu.handleMapWGReq(req)
	default:
		panic("unknown req type")
	}
}

// Handle processes the custom events of the compute unit (the regular tick
// events are dispatched to the component's own handler).
func (cu *ComputeUnit) Handle(evt timing.Event) error {
	ctx := hooking.HookCtx{
		Domain: cu.comp,
		Pos:    timing.HookPosBeforeEvent,
		Item:   evt,
	}
	cu.comp.InvokeHook(ctx)

	switch evt := evt.(type) {
	case wavefront.WfCompletionEvent:
		cu.handleWfCompletionEvent(evt)
	default:
		log.Panicf("Unable to process event of type %s",
			reflect.TypeOf(evt))
	}

	ctx.Pos = timing.HookPosAfterEvent
	cu.comp.InvokeHook(ctx)

	return nil
}

func (cu *ComputeUnit) handleWfCompletionEvent(
	evt wavefront.WfCompletionEvent,
) {
	wf := evt.Wf
	wf.State = wavefront.WfCompleted
	s := cu.Scheduler.(*SchedulerImpl)

	if !s.areAllOtherWfsInWGCompleted(wf.WG, wf) {
		return
	}

	now := evt.Time()

	done := s.sendWGCompletionMessage(wf.WG)
	if !done {
		newEvent := wavefront.NewWfCompletionEvent(
			cu.comp.Spec().Freq.NextTick(now), cu.wfCompletionHandlerID, wf)
		cu.engine.Schedule(newEvent)

		return
	}

	s.resetRegisterValue(wf)
	cu.clearWGResource(wf.WG)

	// This path only runs for sampled wavefronts, each of which opened its own
	// "wavefront" task in handleMapWGReq. The work-group completes as a unit
	// here, so end every wavefront's task, not just the one whose completion
	// event fired — otherwise the other wavefronts' tasks leak.
	for _, wgWf := range wf.WG.Wfs {
		tracing.EndTask(cu.comp, tracing.TaskEnd{ID: wgWf.UID})
	}
	tracing.TraceReqComplete(cu.comp, wf.WG.MapReq)
}

func (cu *ComputeUnit) handleMapWGReq(
	req protocol.MapWGReq,
) bool {
	now := cu.CurrentTime()

	wg := cu.wrapWG(req.WorkGroup, req)

	tracing.TraceReqReceive(cu.comp, req)

	// sampling
	skipSimulate := false
	if *sampling.SampledRunnerFlag {
		for _, wf := range wg.Wfs {
			cu.wftime[wf.UID] = now
		}

		wfpredicttime, wfsampled := sampling.SampledEngineInstance.Predict()
		predtime := wfpredicttime
		skipSimulate = wfsampled

		for _, wf := range wg.Wfs {
			if skipSimulate {
				predictedTime := predtime + now
				wf.State = wavefront.WfSampledCompleted
				newEvent := wavefront.NewWfCompletionEvent(
					predictedTime, cu.wfCompletionHandlerID, wf)
				cu.engine.Schedule(newEvent)
				tracing.StartTask(cu.comp, tracing.TaskStart{
					ID:       wf.UID,
					ParentID: tracing.MsgIDAtReceiver(req, cu.comp),
					Kind:     "wavefront",
					What:     "wavefront",
					// The sampled fast path forgot the location, so the wavefront task
					// fell back to the bare CU name and collided with fetch. Pin it to
					// the same .WFPool location the normal path uses.
					Location: cu.comp.Name() + ".WFPool",
				})
			}
		}
	}

	if !skipSimulate {
		for i, wf := range wg.Wfs {
			location := req.Wavefronts[i]
			cu.WfPools[location.SIMDID].AddWf(wf)
			cu.WfDispatcher.DispatchWf(wf, req.Wavefronts[i])
			wf.State = wavefront.WfReady

			tracing.StartTask(cu.comp, tracing.TaskStart{
				ID:       wf.UID,
				ParentID: tracing.MsgIDAtReceiver(req, cu.comp),
				Kind:     "wavefront",
				What:     "wavefront",
				Location: cu.comp.Name() + ".WFPool",
			})
		}
	}

	cu.comp.State.Running = true
	cu.comp.TickLater()

	return true
}

func (cu *ComputeUnit) clearWGResource(wg *wavefront.WorkGroup) {
	for _, wf := range wg.Wfs {
		wfPool := cu.WfPools[wf.SIMDID]
		wfPool.RemoveWf(wf)
	}
}

func (cu *ComputeUnit) hasMoreWfsToRun() bool {
	for _, wfpool := range cu.WfPools {
		if len(wfpool.wfs) > 0 {
			return true
		}
	}
	return false
}

func (cu *ComputeUnit) wrapWG(
	raw *kernels.WorkGroup,
	req protocol.MapWGReq,
) *wavefront.WorkGroup {
	wg := wavefront.NewWorkGroup(raw, req)

	lds := make([]byte, req.WorkGroup.Packet.GroupSegmentSize)
	wg.LDS = lds

	for _, rawWf := range req.WorkGroup.Wavefronts {
		wf := wavefront.NewWavefront(rawWf)
		wf.RegAccessor = &CURegFileAccessor{CU: cu, WF: wf}
		wg.Wfs = append(wg.Wfs, wf)
		wf.WG = wg
		wf.SetPID(req.PID)
		wf.Scratch = cu.initScratch(wf, req)
	}

	return wg
}

func (cu *ComputeUnit) initScratch(
	wf *wavefront.Wavefront,
	req protocol.MapWGReq,
) []byte {
	privateSegmentSize := req.WorkGroup.Packet.PrivateSegmentSize
	if privateSegmentSize == 0 {
		if wf.CodeObject == nil {
			return nil
		}

		privateSegmentSize = wf.CodeObject.PrivateSegmentByteSize
	}
	privateSegmentSize = cu.requiredScratchBytesPerLane(wf.CodeObject, privateSegmentSize)
	if privateSegmentSize == 0 {
		return nil
	}

	perLaneBytes := int((privateSegmentSize + 3) &^ 3)
	return make([]byte, perLaneBytes*wf.LaneCount())
}

func (cu *ComputeUnit) requiredScratchBytesPerLane(
	co *insts.KernelCodeObject,
	base uint32,
) uint32 {
	return emu.RequiredScratchBytesPerLane(cu.Decoder, co, base)
}

func (cu *ComputeUnit) processInputFromInstMem() bool {
	rsp := cu.instMemPort().RetrieveIncoming()
	if rsp == nil {
		return false
	}

	switch rsp := rsp.(type) {
	case memprotocol.DataReadyRsp:
		cu.handleFetchReturn(rsp)
	default:
		log.Panicf("cannot handle request of type %s from InstMem port",
			reflect.TypeOf(rsp))
	}
	return true
}

func (cu *ComputeUnit) handleFetchReturn(
	rsp memprotocol.DataReadyRsp,
) bool {
	matchIdx := -1
	for i, info := range cu.InFlightInstFetch {
		if info.Req.ID == rsp.RspTo {
			matchIdx = i
			break
		}
	}
	if matchIdx < 0 {
		return false
	}

	info := cu.InFlightInstFetch[matchIdx]
	wf := info.Wavefront
	addr := info.Address
	wasWaitingForFetch := wf.InFlightInsts == 0 && !wfHasInstructionReady(wf)
	cu.InFlightInstFetch = append(
		cu.InFlightInstFetch[:matchIdx],
		cu.InFlightInstFetch[matchIdx+1:]...)

	if addr == wf.InstBufferStartPC+uint64(len(wf.InstBuffer)) {
		wf.InstBuffer = append(wf.InstBuffer, rsp.Data...)
	}

	wf.IsFetching = false
	wf.LastFetchTime = cu.CurrentTime()
	if cu.FrontendStateTracker != nil {
		cu.FrontendStateTracker.RecordFetchedBytes(len(rsp.Data))
	}

	if wasWaitingForFetch {
		// The fetched instruction bytes arrived while nothing was executing: the
		// interval since the fetch went out was spent waiting for this data.
		cu.markWfMilestone(wf, tracing.MilestoneKindData, "inst_fetch")
	}

	tracing.TraceReqFinalize(cu.comp, info.Req)
	tracing.EndTask(cu.comp, tracing.TaskEnd{ID: info.FetchTaskID})
	return true
}

func (cu *ComputeUnit) processInputFromScalarMem() bool {
	rsp := cu.scalarMemPort().RetrieveIncoming()
	if rsp == nil {
		return false
	}

	switch rsp := rsp.(type) {
	case memprotocol.DataReadyRsp:
		cu.handleScalarDataLoadReturn(rsp)
	default:
		log.Panicf("cannot handle request of type %s from ScalarMem port",
			reflect.TypeOf(rsp))
	}
	return true
}

func (cu *ComputeUnit) handleScalarDataLoadReturn(
	rsp memprotocol.DataReadyRsp,
) {
	matchIdx := -1
	for i, info := range cu.InFlightScalarMemAccess {
		if info.Req.ID == rsp.RspTo {
			matchIdx = i
			break
		}
	}
	if matchIdx < 0 {
		return
	}

	info := cu.InFlightScalarMemAccess[matchIdx]
	req := info.Req

	wf := info.Wavefront
	access := RegisterAccess{
		WaveOffset: wf.SRegOffset,
		Reg:        info.DstSGPR,
		RegCount:   len(rsp.Data) / 4,
		Data:       rsp.Data,
	}
	cu.SRegFile.Write(access)

	cu.InFlightScalarMemAccess = append(
		cu.InFlightScalarMemAccess[:matchIdx],
		cu.InFlightScalarMemAccess[matchIdx+1:]...)

	tracing.TraceReqFinalize(cu.comp, req)

	if cu.allTransactionsReturned(info.pending) {
		wf.OutstandingScalarMemAccess--
	}

	// Coalesced responses can return out of order, so isLastRead (the last
	// request generated) is not necessarily the last received. End the inst
	// task and mark the data wait only once no access for this instruction is
	// still in flight.
	if !cu.hasInFlightScalarMemFor(info.Inst) {
		cu.markInstDataReturned(info.Inst, "smem")
		cu.logInstTask(wf, info.Inst, true)
		cu.UpdatePCAndSetReady(wf)
	}
}

func (cu *ComputeUnit) allTransactionsReturned(pending *int) bool {
	if pending == nil {
		return true
	}

	*pending = *pending - 1
	return *pending == 0
}

// markInstDataReturned records a "data" milestone on a memory instruction's
// task when its last memory response returns. The instruction's task ends at
// that same moment, so this closes the otherwise-unattributed gap between the
// memory request going out (or the in-flight slot being acquired) and the data
// coming back.
func (cu *ComputeUnit) markInstDataReturned(inst *wavefront.Inst, what string) {
	tracing.AddMilestone(cu.comp, tracing.Milestone{
		TaskID: inst.ID,
		Kind:   tracing.MilestoneKindData,
		What:   what,
	})
}

// hasInFlightVectorMemFor reports whether any vector-memory transaction for the
// given instruction is still in flight — including siblings parked in the
// shadow buffer during a flush resend but not yet re-sent.
func (cu *ComputeUnit) hasInFlightVectorMemFor(inst *wavefront.Inst) bool {
	for _, info := range cu.InFlightVectorMemAccess {
		if info.Inst == inst {
			return true
		}
	}

	for _, info := range cu.shadowInFlightVectorMemAccess {
		if info.Inst == inst {
			return true
		}
	}

	return false
}

// hasInFlightScalarMemFor reports whether any scalar-memory access for the given
// instruction is still in flight — including shadow-buffered siblings that have
// not been re-sent yet.
func (cu *ComputeUnit) hasInFlightScalarMemFor(inst *wavefront.Inst) bool {
	for _, info := range cu.InFlightScalarMemAccess {
		if info.Inst == inst {
			return true
		}
	}

	for _, info := range cu.shadowInFlightScalarMemAccess {
		if info.Inst == inst {
			return true
		}
	}

	return false
}

func (cu *ComputeUnit) processInputFromVectorMem() bool {
	madeProgress := false
	for i := 0; i < cu.comp.Spec().Timing.VectorMemory.ResponseProcessWidth; i++ {
		rsp := cu.vectorMemPort().RetrieveIncoming()
		if rsp == nil {
			break
		}

		switch rsp := rsp.(type) {
		case memprotocol.DataReadyRsp:
			cu.handleVectorDataLoadReturn(rsp)
		case memprotocol.WriteDoneRsp:
			cu.handleVectorDataStoreRsp(rsp)
		default:
			log.Panicf("cannot handle rsp of type %s from vector mem port",
				reflect.TypeOf(rsp))
		}
		madeProgress = true
	}
	return madeProgress
}

//nolint:gocyclo
func (cu *ComputeUnit) handleVectorDataLoadReturn(
	rsp memprotocol.DataReadyRsp,
) {
	matchIdx := -1
	for i, info := range cu.InFlightVectorMemAccess {
		if info.Read != nil && info.Read.ID == rsp.RspTo {
			matchIdx = i
			break
		}
	}
	if matchIdx < 0 {
		return
	}

	info := cu.InFlightVectorMemAccess[matchIdx]
	cu.InFlightVectorMemAccess = append(
		cu.InFlightVectorMemAccess[:matchIdx],
		cu.InFlightVectorMemAccess[matchIdx+1:]...)
	tracing.TraceReqFinalize(cu.comp, *info.Read)

	wf := info.Wavefront
	inst := info.Inst

	for _, laneInfo := range info.laneInfo {
		offset := laneInfo.addrOffsetInCacheLine
		access := RegisterAccess{}
		access.WaveOffset = wf.VRegOffset
		access.Reg = laneInfo.reg
		access.RegCount = laneInfo.regCount
		access.LaneID = laneInfo.laneID
		access.Data = vectorLoadData(inst, rsp.Data, offset, laneInfo.regCount)
		if access.Data == nil {
			continue
		}
		cu.VRegFile[wf.SIMDID].Write(access)
	}

	if cu.allTransactionsReturned(info.pending) {
		completionLatency := vmemCompletionLatency(
			cu.comp.Spec().Timing.VectorMemory,
			info.Inst.Inst,
		)
		if info.IssuedAsync && completionLatency > 0 {
			cu.pendingVectorLoadCompletions = append(
				cu.pendingVectorLoadCompletions,
				pendingVectorLoadCompletion{
					wf:        wf,
					inst:      info.Inst,
					remaining: completionLatency,
				},
			)
			return
		}

		cu.finalizeVectorLoadCompletion(wf, info.Inst, info.IssuedAsync)
	}
}

func (cu *ComputeUnit) finalizeVectorLoadCompletion(
	wf *wavefront.Wavefront,
	inst *wavefront.Inst,
	issuedAsync bool,
) {
	if wf == nil || inst == nil {
		return
	}

	wf.OutstandingVectorMemAccess--
	if inst.FormatType == insts.FLAT {
		wf.OutstandingScalarMemAccess--
	}
	if wf.OutstandingVectorMemAccess <= 0 {
		wf.OutstandingLoadDependentIntAddIssueCount = 0
	}

	if issuedAsync {
		cu.clearVectorLoadPending(wf, inst.Inst)
	}
	cu.recordLastVectorLoadDst(wf, inst.Inst)
	cu.applyVectorLoadResultLatency(wf, inst.Inst)
	cu.markInstDataReturned(inst, "vmem")
	cu.logInstTask(wf, inst, true)

	if !issuedAsync {
		cu.UpdatePCAndSetReady(wf)
	}
	if vectorMemUnit, ok := cu.VectorMemUnit.(*VectorMemoryUnit); ok {
		vectorMemUnit.numInstInFlight--
	}
}

func (cu *ComputeUnit) applyVectorLoadResultLatency(
	wf *wavefront.Wavefront,
	inst *insts.Inst,
) {
	cu.applyVectorLoadResultLatencyWithBase(
		wf,
		inst,
		vmemResultReadyLatency(cu.comp.Spec().Timing.VectorMemory, inst),
	)
}

func (cu *ComputeUnit) applyVectorLoadResultLatencyWithBase(
	wf *wavefront.Wavefront,
	inst *insts.Inst,
	baseLatency int,
) {
	if wf == nil || inst == nil || wf.Scoreboard == nil {
		return
	}

	latency := baseLatency
	latency += cu.additionalVectorLoadPeerLatency(wf, inst)
	if latency <= 0 {
		return
	}

	wf.Scoreboard.MarkLoadBusy(inst, latency)
}

func (cu *ComputeUnit) markVectorLoadPending(
	wf *wavefront.Wavefront,
	inst *insts.Inst,
) {
	if wf == nil || inst == nil || wf.Scoreboard == nil {
		return
	}

	wf.Scoreboard.MarkPending(inst)
}

func (cu *ComputeUnit) clearVectorLoadPending(
	wf *wavefront.Wavefront,
	inst *insts.Inst,
) {
	if wf == nil || inst == nil || wf.Scoreboard == nil {
		return
	}

	wf.Scoreboard.ClearPending(inst)
}

func (cu *ComputeUnit) recordLastVectorLoadDst(
	wf *wavefront.Wavefront,
	inst *insts.Inst,
) {
	if wf == nil || inst == nil || inst.Dst == nil || inst.Dst.Register == nil ||
		!inst.Dst.Register.IsVReg() {
		wf.HasLastVectorLoadDst = false
		wf.LastVectorLoadDstBase = 0
		wf.LastVectorLoadDstCount = 0
		return
	}

	regCount := inst.Dst.RegCount
	if regCount < 1 {
		regCount = 1
	}

	wf.LastVectorLoadDstBase = inst.Dst.Register.RegIndex()
	wf.LastVectorLoadDstCount = regCount
	wf.HasLastVectorLoadDst = true
}

func (cu *ComputeUnit) shouldIssueVectorLoadAsynchronously(
	wf *wavefront.Wavefront,
	inst *insts.Inst,
) bool {
	if cu == nil || wf == nil || inst == nil {
		return false
	}

	if wf.Scoreboard == nil {
		return false
	}

	return vmemCompletionLatency(cu.comp.Spec().Timing.VectorMemory, inst) > 0
}

func (cu *ComputeUnit) additionalVectorLoadPeerLatency(
	wf *wavefront.Wavefront,
	inst *insts.Inst,
) int {
	if wf == nil || inst == nil || !isGlobalLoadB128Inst(inst) {
		return 0
	}

	vmemTiming := cu.comp.Spec().Timing.VectorMemory
	if !vmemTiming.EnableGlobalLoadB128PeerModel ||
		wf.SIMDID < 0 || wf.SIMDID >= len(cu.WfPools) {
		return 0
	}

	overloadedWGP := cu.isGlobalLoadB128WGPOverloaded(wf)
	peerState := cu.globalLoadB128PeerState(wf)

	latency := 0
	if peerState.hasNonLoadWave {
		latency += vmemTiming.GlobalLoadB128PeerWaveLatency
	}
	if overloadedWGP && peerState.hasVectorMem {
		latency += vmemTiming.GlobalLoadB128PeerVMemLatency
	}
	if overloadedWGP && peerState.hasLoadWave {
		latency += vmemTiming.GlobalLoadB128PeerLoadLatency
	}
	if overloadedWGP && peerState.hasInflightLoadWave {
		latency += vmemTiming.GlobalLoadB128PeerInflightLatency
	}
	if overloadedWGP {
		latency += vmemTiming.GlobalLoadB128WGPOverloadLatency
	}
	if !overloadedWGP && peerState.hasLoadWave && !peerState.hasNonLoadWave &&
		cu.globalLoadB128PeerWaveCountInWG(wf.WG) == len(cu.WfPools) {
		idleLoadSIMDs := len(cu.WfPools) - cu.activeGlobalLoadB128SIMDCountInWG(wf.WG)
		latency -= globalLoadB128SparsePairIdleSIMDBonus(
			vmemTiming,
			idleLoadSIMDs,
		)
	}

	return latency
}

type globalLoadB128PeerState struct {
	hasNonLoadWave      bool
	hasVectorMem        bool
	hasLoadWave         bool
	hasInflightLoadWave bool
}

func (cu *ComputeUnit) globalLoadB128PeerState(
	wf *wavefront.Wavefront,
) globalLoadB128PeerState {
	state := globalLoadB128PeerState{}
	for _, other := range cu.WfPools[wf.SIMDID].wfs {
		if other == wf || other.State == wavefront.WfCompleted {
			continue
		}

		otherIsLoadWave := cu.isGlobalLoadB128PeerWave(other)
		if otherIsLoadWave {
			state.hasLoadWave = true
		} else {
			state.hasNonLoadWave = true
		}

		if other.OutstandingVectorMemAccess > 0 {
			state.hasVectorMem = true
			if otherIsLoadWave {
				state.hasInflightLoadWave = true
			}
		}
	}

	return state
}

func (cu *ComputeUnit) isGlobalLoadB128PeerWave(wf *wavefront.Wavefront) bool {
	if wf == nil {
		return false
	}

	if wf.HasIssuedGlobalLoadB128 {
		return true
	}

	if isGlobalLoadB128Inst(wf.Inst()) {
		return true
	}

	if wf.InstToIssue != nil && isGlobalLoadB128Inst(wf.InstToIssue.Inst) {
		return true
	}

	lookahead := cu.comp.Spec().Timing.VectorMemory.GlobalLoadB128PeerLookaheadInsts
	return cu.hasUpcomingGlobalLoadB128(wf, lookahead)
}

func (cu *ComputeUnit) hasUpcomingGlobalLoadB128(wf *wavefront.Wavefront, maxInsts int) bool {
	if cu == nil || wf == nil || cu.Decoder == nil || maxInsts <= 0 {
		return false
	}

	if len(wf.InstBuffer) == 0 || wf.PC() < wf.InstBufferStartPC {
		return false
	}

	offset := wf.PC() - wf.InstBufferStartPC
	if offset >= uint64(len(wf.InstBuffer)) {
		return false
	}

	buf := wf.InstBuffer[offset:]
	for i := 0; i < maxInsts && len(buf) >= 4; i++ {
		inst, err := cu.Decoder.Decode(buf)
		if err != nil || inst == nil || inst.ByteSize <= 0 {
			return false
		}

		if isGlobalLoadB128Inst(inst) {
			return true
		}

		if inst.ByteSize > len(buf) {
			return false
		}

		buf = buf[inst.ByteSize:]
	}

	return false
}

func (cu *ComputeUnit) activeGlobalLoadB128WaveCount() int {
	count := 0
	for _, wfPool := range cu.WfPools {
		for _, wf := range wfPool.wfs {
			if wf == nil || wf.State == wavefront.WfCompleted {
				continue
			}

			if isGlobalLoadB128Inst(wf.Inst()) ||
				(wf.InstToIssue != nil && isGlobalLoadB128Inst(wf.InstToIssue.Inst)) {
				count++
			}
		}
	}

	return count
}

func (cu *ComputeUnit) activeGlobalLoadB128WaveCountInWG(wg *wavefront.WorkGroup) int {
	if wg == nil {
		return cu.activeGlobalLoadB128WaveCount()
	}

	count := 0
	for _, wf := range wg.Wfs {
		if wf == nil || wf.State == wavefront.WfCompleted {
			continue
		}

		if isGlobalLoadB128Inst(wf.Inst()) ||
			(wf.InstToIssue != nil && isGlobalLoadB128Inst(wf.InstToIssue.Inst)) {
			count++
		}
	}

	return count
}

func (cu *ComputeUnit) activeGlobalLoadB128SIMDCountInWG(wg *wavefront.WorkGroup) int {
	seen := make(map[int]struct{})
	if wg == nil {
		for _, wfPool := range cu.WfPools {
			for _, wf := range wfPool.wfs {
				if wf == nil || wf.State == wavefront.WfCompleted {
					continue
				}

				if !cu.isGlobalLoadB128PeerWave(wf) {
					continue
				}

				seen[wf.SIMDID] = struct{}{}
			}
		}

		return len(seen)
	}

	for _, wf := range wg.Wfs {
		if wf == nil || wf.State == wavefront.WfCompleted {
			continue
		}

		if !cu.isGlobalLoadB128PeerWave(wf) {
			continue
		}

		seen[wf.SIMDID] = struct{}{}
	}

	return len(seen)
}

func (cu *ComputeUnit) globalLoadB128PeerWaveCountInWG(wg *wavefront.WorkGroup) int {
	if wg == nil {
		count := 0
		for _, wfPool := range cu.WfPools {
			for _, wf := range wfPool.wfs {
				if wf == nil || wf.State == wavefront.WfCompleted {
					continue
				}

				if cu.isGlobalLoadB128PeerWave(wf) {
					count++
				}
			}
		}

		return count
	}

	count := 0
	for _, wf := range wg.Wfs {
		if wf == nil || wf.State == wavefront.WfCompleted {
			continue
		}

		if cu.isGlobalLoadB128PeerWave(wf) {
			count++
		}
	}

	return count
}

func globalLoadB128SparsePairIdleSIMDBonus(
	timingSpec VectorMemoryTimingSpec,
	idleLoadSIMDs int,
) int {
	switch idleLoadSIMDs {
	case 1:
		return timingSpec.GlobalLoadB128SparseOneSIMDBonus
	case 2:
		return timingSpec.GlobalLoadB128SparseTwoSIMDBonus
	default:
		return 0
	}
}

func (cu *ComputeUnit) observeGlobalLoadB128Activity(wf *wavefront.Wavefront) {
	timingSpec := cu.comp.Spec().Timing.VectorMemory
	if !timingSpec.EnableGlobalLoadB128HotReload &&
		!timingSpec.EnableGlobalLoadB128PeerModel {
		return
	}

	if wf == nil || !isGlobalLoadB128Inst(wf.Inst()) {
		return
	}

	wf.HasIssuedGlobalLoadB128 = true

	if wf.WG == nil {
		return
	}

	if cu.globalLoadB128PeerWaveCountInWG(wf.WG) > len(cu.WfPools) {
		wf.WG.SawGlobalLoadB128Overload = true
	}
}

func (cu *ComputeUnit) isGlobalLoadB128WGPOverloaded(wf *wavefront.Wavefront) bool {
	if wf == nil {
		return false
	}

	if wf.WG == nil {
		return cu.globalLoadB128PeerWaveCountInWG(nil) > len(cu.WfPools)
	}

	return wf.WG.SawGlobalLoadB128Overload ||
		cu.globalLoadB128PeerWaveCountInWG(wf.WG) > len(cu.WfPools)
}

func vectorLoadData(
	inst *wavefront.Inst,
	data []byte,
	offset uint64,
	regCount int,
) []byte {
	if inst.FormatType == insts.FLAT && inst.InstName == "flat_load_ubyte" {
		return insts.Uint32ToBytes(uint32(data[offset]))
	}

	if inst.FormatType == insts.FLAT && inst.InstName == "flat_load_ushort" {
		lo := uint32(data[offset])
		hi := uint32(0)
		if offset+1 < uint64(len(data)) {
			hi = uint32(data[offset+1])
		}
		return insts.Uint32ToBytes(lo | hi<<8)
	}

	end := offset + uint64(4*regCount)
	if end > uint64(len(data)) {
		end = uint64(len(data))
		if offset >= end {
			return nil
		}
	}

	return data[offset:end]
}

func (cu *ComputeUnit) handleVectorDataStoreRsp(
	rsp memprotocol.WriteDoneRsp,
) {
	matchIdx := -1
	for i, info := range cu.InFlightVectorMemAccess {
		if info.Write != nil && info.Write.ID == rsp.RspTo {
			matchIdx = i
			break
		}
	}
	if matchIdx < 0 {
		return
	}

	info := cu.InFlightVectorMemAccess[matchIdx]
	cu.InFlightVectorMemAccess = append(
		cu.InFlightVectorMemAccess[:matchIdx],
		cu.InFlightVectorMemAccess[matchIdx+1:]...)
	tracing.TraceReqFinalize(cu.comp, *info.Write)

	wf := info.Wavefront
	if cu.allTransactionsReturned(info.pending) {
		wf.OutstandingVectorMemAccess--
		if info.Inst.FormatType == insts.FLAT {
			wf.OutstandingScalarMemAccess--
		}
	}

	// Coalesced responses can return out of order; end the inst task and mark
	// the data wait only once no transaction for this instruction remains in
	// flight (see handleVectorDataLoadReturn).
	if !cu.hasInFlightVectorMemFor(info.Inst) {
		cu.markInstDataReturned(info.Inst, "vmem")
		cu.logInstTask(wf, info.Inst, true)
		cu.UpdatePCAndSetReady(wf)
		if vectorMemUnit, ok := cu.VectorMemUnit.(*VectorMemoryUnit); ok {
			vectorMemUnit.numInstInFlight--
		}
	}
}

// UpdatePCAndSetReady is self explained
func (cu *ComputeUnit) UpdatePCAndSetReady(wf *wavefront.Wavefront) {
	wf.State = wavefront.WfReady
	wf.SetPC(wf.PC() + uint64(wf.Inst().ByteSize))
	cu.removeStaleInstBuffer(wf)
}

func (cu *ComputeUnit) removeStaleInstBuffer(wf *wavefront.Wavefront) {
	if len(wf.InstBuffer) != 0 {
		for wf.PC() >= wf.InstBufferStartPC+64 {
			wf.InstBuffer = wf.InstBuffer[64:]
			wf.InstBufferStartPC += 64
		}
	}
}

func wfHasInstructionReady(wf *wavefront.Wavefront) bool {
	if wf.InstToIssue != nil {
		return true
	}

	if len(wf.InstBuffer) == 0 || wf.PC() < wf.InstBufferStartPC {
		return false
	}

	offset := wf.PC() - wf.InstBufferStartPC
	if offset > uint64(len(wf.InstBuffer)) {
		return false
	}

	return len(wf.InstBuffer[int(offset):]) >= 4
}

func (cu *ComputeUnit) flushCUBuffers() {
	cu.InFlightInstFetch = nil
	cu.InFlightScalarMemAccess = nil
	cu.InFlightVectorMemAccess = nil
	cu.pendingVectorLoadCompletions = nil
}

// markWfMilestone records a milestone on the wavefront task itself (TaskID
// wf.UID), not on its instruction. These tile the wavefront's life into
// execution (work) and the reasons for a gap between instructions — waiting
// to fetch (hardware_resource), waiting for the fetched bytes (data), and
// waiting for the exec unit to accept the issue (hardware_resource). They are
// only emitted while nothing is in flight (see logInstTask), so they never
// overlap and a prefetch overlapping execution stays silent.
func (cu *ComputeUnit) markWfMilestone(
	wf *wavefront.Wavefront, kind tracing.MilestoneKind, what string,
) {
	tracing.AddMilestone(cu.comp, tracing.Milestone{
		TaskID: wf.UID,
		Kind:   kind,
		What:   what,
	})
}

func (cu *ComputeUnit) logInstTask(
	wf *wavefront.Wavefront,
	inst *wavefront.Inst,
	completed bool,
) {
	if completed {
		wf.InFlightInsts--
		if wf.InFlightInsts == 0 {
			// The last in-flight instruction finished: close the execution burst
			// as work, so the gap that follows is attributed separately.
			cu.markWfMilestone(wf, tracing.MilestoneKindWork, "execution")
		}
		tracing.EndTask(cu.comp, tracing.TaskEnd{ID: inst.ID})
		return
	}

	if wf.InFlightInsts == 0 {
		// Issuing after a gap (nothing was in flight): the time since the last
		// milestone was spent waiting to issue this instruction — decode is ~1
		// cycle, so it is dominated by waiting for the exec unit to accept the
		// wave. Attribute it to that unit as a hardware resource.
		cu.markWfMilestone(wf, tracing.MilestoneKindHardwareResource,
			cu.comp.Name()+"."+cu.execUnitToString(inst.ExeUnit))
	}
	wf.InFlightInsts++

	tracing.StartTask(cu.comp, tracing.TaskStart{
		ID:       inst.ID,
		ParentID: wf.UID,
		Kind:     "inst",
		What:     cu.execUnitToString(inst.ExeUnit),
		Location: cu.comp.Name() + "." + cu.execUnitToString(inst.ExeUnit),
		Detail: map[string]interface{}{
			"inst": inst,
			"wf":   wf,
		},
	})
}

func (cu *ComputeUnit) execUnitToString(u insts.ExeUnit) string {
	switch u {
	case insts.ExeUnitVALU:
		return "VALU"
	case insts.ExeUnitScalar:
		return "Scalar"
	case insts.ExeUnitVMem:
		return "VMem"
	case insts.ExeUnitBranch:
		return "Branch"
	case insts.ExeUnitLDS:
		return "LDS"
	case insts.ExeUnitGDS:
		return "GDS"
	case insts.ExeUnitSpecial:
		return "Special"
	}
	panic("unknown exec unit")
}

func (cu *ComputeUnit) reInsertShadowBufferReqsToOriginalBuffers() bool {
	cu.comp.State.IsSendingOutShadowBufferReqs = false
	for i := 0; i < len(cu.shadowInFlightVectorMemAccess); i++ {
		cu.InFlightVectorMemAccess = append(
			cu.InFlightVectorMemAccess, cu.shadowInFlightVectorMemAccess[i])
	}

	for i := 0; i < len(cu.shadowInFlightScalarMemAccess); i++ {
		cu.InFlightScalarMemAccess = append(
			cu.InFlightScalarMemAccess, cu.shadowInFlightScalarMemAccess[i])
	}

	for i := 0; i < len(cu.shadowInFlightInstFetch); i++ {
		cu.InFlightInstFetch = append(
			cu.InFlightInstFetch, cu.shadowInFlightInstFetch[i])
	}

	return true
}

func (cu *ComputeUnit) checkShadowBuffers() bool {
	numReqsPendingToSend :=
		len(cu.shadowInFlightScalarMemAccess) +
			len(cu.shadowInFlightVectorMemAccess) +
			len(cu.shadowInFlightInstFetch)

	if numReqsPendingToSend == 0 {
		cu.comp.State.IsSendingOutShadowBufferReqs = false
		cu.Scheduler.Resume()
		cu.comp.State.IsPaused = false
		return true
	}

	return cu.sendOutShadowBufferReqs()
}

func (cu *ComputeUnit) sendOutShadowBufferReqs() bool {
	madeProgress := false

	madeProgress = cu.sendScalarShadowBufferAccesses() || madeProgress
	madeProgress = cu.sendVectorShadowBufferAccesses() || madeProgress
	madeProgress = cu.sendInstFetchShadowBufferAccesses() || madeProgress

	return madeProgress
}

func (cu *ComputeUnit) sendScalarShadowBufferAccesses() bool {
	if len(cu.shadowInFlightScalarMemAccess) > 0 {
		info := cu.shadowInFlightScalarMemAccess[0]

		info.Req.ID = timing.GetIDGenerator().Generate()
		if cu.scalarMemPort().CanSend() {
			cu.scalarMemPort().Send(info.Req)
			// The resend has a fresh message ID; open a replacement req_out
			// task (the original was ended in populateShadowBuffers) so the
			// post-flush round trip is traced and TraceReqFinalize matches.
			tracing.TraceReqInitiate(cu.comp, info.Req, info.Inst.ID)
			cu.InFlightScalarMemAccess =
				append(cu.InFlightScalarMemAccess, info)
			cu.shadowInFlightScalarMemAccess =
				cu.shadowInFlightScalarMemAccess[1:]
			return true
		}
	}

	return false
}

func (cu *ComputeUnit) sendVectorShadowBufferAccesses() bool {
	if len(cu.shadowInFlightVectorMemAccess) > 0 {
		info := cu.shadowInFlightVectorMemAccess[0]
		if info.Read != nil {
			info.Read.ID = timing.GetIDGenerator().Generate()
			if cu.vectorMemPort().CanSend() {
				cu.vectorMemPort().Send(*info.Read)
				tracing.TraceReqInitiate(cu.comp, *info.Read, info.Inst.ID)
				cu.InFlightVectorMemAccess = append(
					cu.InFlightVectorMemAccess, info)
				cu.shadowInFlightVectorMemAccess =
					cu.shadowInFlightVectorMemAccess[1:]
				return true
			}
		} else if info.Write != nil {
			info.Write.ID = timing.GetIDGenerator().Generate()
			if cu.vectorMemPort().CanSend() {
				cu.vectorMemPort().Send(*info.Write)
				tracing.TraceReqInitiate(cu.comp, *info.Write, info.Inst.ID)
				cu.InFlightVectorMemAccess = append(
					cu.InFlightVectorMemAccess, info)
				cu.shadowInFlightVectorMemAccess =
					cu.shadowInFlightVectorMemAccess[1:]
				return true
			}
		}
	}
	return false
}

func (cu *ComputeUnit) sendInstFetchShadowBufferAccesses() bool {
	if len(cu.shadowInFlightInstFetch) > 0 {
		info := cu.shadowInFlightInstFetch[0]
		info.Req.ID = timing.GetIDGenerator().Generate()
		if cu.instMemPort().CanSend() {
			cu.instMemPort().Send(info.Req)
			tracing.TraceReqInitiate(cu.comp, info.Req, info.FetchTaskID)
			cu.InFlightInstFetch = append(cu.InFlightInstFetch, info)
			cu.shadowInFlightInstFetch = cu.shadowInFlightInstFetch[1:]
			return true
		}
	}
	return false
}

func (cu *ComputeUnit) populateShadowBuffers() {
	// The shadowed accesses are re-sent after the restart with freshly
	// generated message IDs (see sendOutShadowBufferReqs), and the resend opens
	// a fresh req_out task for the new ID. End the original req_out tasks —
	// keyed on the old message ID — here, so they are not left unfinalized
	// across the flush. EndTaskOnReset is a no-op for an access that was
	// buffered but never sent (no req_out was opened).
	for i := 0; i < len(cu.InFlightInstFetch); i++ {
		tracing.EndTaskOnReset(cu.comp, cu.InFlightInstFetch[i].Req.ID)
		cu.shadowInFlightInstFetch = append(
			cu.shadowInFlightInstFetch, cu.InFlightInstFetch[i])
	}

	for i := 0; i < len(cu.InFlightScalarMemAccess); i++ {
		tracing.EndTaskOnReset(cu.comp, cu.InFlightScalarMemAccess[i].Req.ID)
		cu.shadowInFlightScalarMemAccess = append(
			cu.shadowInFlightScalarMemAccess, cu.InFlightScalarMemAccess[i])
	}

	for i := 0; i < len(cu.InFlightVectorMemAccess); i++ {
		info := cu.InFlightVectorMemAccess[i]
		if info.Read != nil {
			tracing.EndTaskOnReset(cu.comp, info.Read.ID)
		}
		if info.Write != nil {
			tracing.EndTaskOnReset(cu.comp, info.Write.ID)
		}
		cu.shadowInFlightVectorMemAccess = append(
			cu.shadowInFlightVectorMemAccess, info)
	}

	cu.InFlightScalarMemAccess = nil
	cu.InFlightInstFetch = nil
	cu.InFlightVectorMemAccess = nil
}

func (cu *ComputeUnit) setWavesToReady() {
	for _, wfPool := range cu.WfPools {
		for _, wf := range wfPool.wfs {
			if wf.State != wavefront.WfCompleted {
				wf.State = wavefront.WfReady
				wf.IsFetching = false
			}
		}
	}
}
