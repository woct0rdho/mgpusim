package cu

import (
	"errors"
	"log"
	"slices"
	"strings"

	"github.com/sarchlab/akita/v5/mem/memprotocol"
	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/akita/v5/sim/tasks"
	"github.com/sarchlab/akita/v5/sim/timing"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/protocol"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

// Scheduler does its job
type Scheduler interface {
	Run() bool
}

// SchedulerImpl implements scheduler
// A Scheduler is the controlling unit of a compute unit. It decides which
// wavefront to fetch and to issue.
type SchedulerImpl struct {
	cu           *ComputeUnit
	fetchArbiter WfArbiter
	issueArbiter WfArbiter

	barrierBufferSize int

	stopTickingAfterNCyclesNoProgress int

	scoreboardEnabled bool

	// uniformVALUCycles drops the longer register-busy time of f64
	// instructions.
	uniformVALUCycles bool

	// issueRotation is set when the issue arbiter serves one SIMD per cycle.
	issueRotation bool

	// sccToBranchCycles is Spec.SCCToBranchCycles.
	sccToBranchCycles int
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

	s.barrierBufferSize = 16
	if cu != nil && cu.comp != nil {
		if maxWaves := cu.comp.Spec.SIMDCount * cu.comp.Spec.WfPoolSize; maxWaves > s.barrierBufferSize {
			s.barrierBufferSize = maxWaves
		}
	}

	s.stopTickingAfterNCyclesNoProgress = 4

	return s
}

// Run runs scheduler
func (s *SchedulerImpl) Run() bool {
	madeProgress := s.EvaluateInternalInst()
	madeProgress = s.decodeNextInst(s.scoreboardEnabled) || madeProgress
	madeProgress = s.DoIssue() || madeProgress
	if s.issueRotation {
		s.wakeForIssueTurns()
	}
	madeProgress = s.DoFetch() || madeProgress
	if !madeProgress {
		s.state().NoProgress++
	} else {
		s.state().NoProgress = 0
	}

	if s.state().NoProgress > s.stopTickingAfterNCyclesNoProgress {
		if s.hasPendingWork() {
			return true
		}
		return false
	}
	return true
}

func (s *SchedulerImpl) waveHasPendingWork(
	wf *Wavefront, now timing.VTimeInPicoSec, cycle uint64,
) bool {
	state := wf.execution()
	return state.IsFetching ||
		state.LaunchReadyAt > now ||
		state.OutstandingScalarMemAccess > 0 ||
		state.OutstandingVectorMemAccess > 0 ||
		state.OutstandingVectorMemStore > 0 ||
		state.WaitCntDepCtrDelay > 0 ||
		wf.state().SleepUntil > now ||
		state.GetregNotBefore > now ||
		state.BlockFetchNotBefore > now ||
		state.DepCtrVaSdstReady > now ||
		state.DepCtrVaVccReady > now ||
		state.DepCtrSaSdstReady > now ||
		state.DepCtrVaSsrcReady > now ||
		(s.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
			state.SCCBranchNotBefore > now) ||
		state.BranchRedirectNotBefore > now ||
		wf.state().BarrierEnterCycle > cycle ||
		wf.state().BarrierReleaseCycle > cycle ||
		wf.state().VA_VDSTNotBefore > cycle ||
		wf.state().VM_VSRCNotBefore > cycle ||
		wf.state().VMemToLDSNotBefore > cycle ||
		wf.state().LDSReturnVisibleAt > cycle ||
		state.State == wavefront.WfAtBarrier
}

// hasPendingWork reports whether an asynchronous result -- an instruction
// fetch, a memory return, a branch-redirect bubble, or a WMMA pipe slot -- will
// make the scheduler runnable later. The no-progress cutoff must not stop the
// clock while such work is outstanding, or the event that would wake the
// scheduler never arrives.
func (s *SchedulerImpl) hasPendingWork() bool {
	now := s.cu.CurrentTime()
	cycle := s.cu.comp.Spec.Freq.Cycle(now)

	for _, pool := range s.cu.WfPools {
		for _, handle := range pool.ids() {
			if s.waveHasPendingWork(s.cu.wave(handle), now, cycle) {
				return true
			}
		}
	}

	for i := range s.cu.SIMDUnit {
		simd := s.cu.simdUnit(i)
		simd.pruneWMMAPipe(cycle)
		simd.pruneVALUCredits(cycle)
		simd.pruneVALUFIFO(cycle)
		simd.pruneTransFIFO(cycle)
		if len(simd.state().WMMAPipe) > 0 ||
			len(simd.state().VALUCredits) > 0 ||
			len(simd.state().VALUFIFO) > 0 ||
			len(simd.state().TransFIFO) > 0 ||
			simd.state().VALUIssueFreeAt > cycle ||
			simd.state().TransIssueFreeAt > cycle {
			return true
		}
	}
	if s.cu.comp.Spec.ArchitectureType == arch.RDNA35 {
		for i := range s.cu.ScalarUnits {
			if scalar, ok := s.cu.ScalarUnits[i].(*ScalarUnit); ok {
				scalar.pruneSALUFIFO(cycle)
				if len(scalar.state().SALUFIFO) > 0 {
					return true
				}
			}
		}
	}

	return false
}

// wakeForIssueTurns schedules a tick at the next turn of every SIMD, other
// than the one served in this cycle, that has an instruction its execution
// unit could accept. Without it the compute unit could go idle while such an
// instruction only waits for its SIMD's turn.
func (s *SchedulerImpl) wakeForIssueTurns() {
	served := s.cu.servedSIMD()
	now := s.cu.CurrentTime()

	for simd, wfPool := range s.cu.WfPools {
		if simd != served && s.hasIssuableInst(wfPool) {
			s.cu.comp.TickAt(s.cu.nextIssueTurn(simd, now))
		}
	}
}

// hasIssuableInst reports whether a wavefront in the pool could issue now if
// it were the pool's turn.
func (s *SchedulerImpl) hasIssuableInst(wfPool *WavefrontPool) bool {
	for _, handle := range wfPool.ids() {
		wf := wfPool.cu.wave(handle)
		if wf.execution().State != wavefront.WfReady {
			continue
		}

		inst := wf.NextInst()
		if inst == nil || s.cu.sccBranchWaits(wf, inst) || s.cu.waitsForOrderedVector(wf, inst) ||
			s.cu.matrixCoreWaits(wf, inst) {
			continue
		}

		if s.cu.issueDelayed(wf, inst) {
			continue
		}
		if s.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
			inst.ExeUnit == insts.ExeUnitLDS &&
			!s.cu.ldsCanAcceptWaveFor(wf) {
			continue
		}

		if inst.ExeUnit == insts.ExeUnitSpecial ||
			s.getUnitToIssueTo(inst.ExeUnit, wf).CanAcceptWave() {
			return true
		}
	}

	return false
}

// DecodeNextInst decodes the next instruction of each ready wavefront.
func (s *SchedulerImpl) DecodeNextInst() bool {
	return s.decodeNextInst(false)
}

// Internal instructions do not consult the register scoreboard. Age the
// counters during the decode walk, before arbitration checks hazards.
//
//nolint:gocognit,funlen
func (s *SchedulerImpl) decodeNextInst(tickScoreboards bool) bool {
	madeProgress := false
	for _, pool := range s.cu.WfPools {
		for _, handle := range pool.ids() {
			wf := pool.cu.wave(handle)
			wave := wf.state()
			if tickScoreboards && wave.HasScoreboard && wave.Scoreboard.AnyBusy() {
				wave.Scoreboard.Tick()
				madeProgress = true
			}

			state := &wave.Execution
			if len(state.InstBuffer) == 0 {
				state.InstBufferStartPC = state.PC &^ (s.cu.fetchUnitByteSize() - 1)
				continue
			}
			if state.State != wavefront.WfReady || state.ToIssueID != 0 {
				continue
			}

			for {
				if state.PC < state.InstBufferStartPC ||
					state.PC > state.InstBufferStartPC+uint64(len(state.InstBuffer)) {
					break
				}
				buf := state.InstBuffer[state.PC-state.InstBufferStartPC:]
				if len(buf) < 4 {
					break
				}
				inst, err := s.cu.decodeNext(buf)
				if err != nil {
					s.mustBeSupported(wf, err)
					break
				}
				if s.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
					inst.ExeUnit == insts.ExeUnitSpecial &&
					inst.InstName == "s_delay_alu" && inst.SImm16 != nil &&
					uint16(inst.SImm16.IntValue) != 0 &&
					state.LastIssuedExeUnit != insts.ExeUnitBranch {
					// Per the RDNA 3.5 ISA manual (S_DELAY_ALU), s_delay_alu
					// executes in zero cycles when it co-issues with the
					// preceding instruction; at a branch target there is no
					// preceding instruction in the stream, so it consumes one
					// issue cycle via evalSDelayALU.
					state.DelayALURules = decodeDelayALURulesForInst(inst)
					taskID := s.cu.comp.TaskTracker().StartTask(
						s.cu.comp, tasks.StartInfo{
							ParentID: s.cu.comp.State.WFTasks[wf.UID],
							Kind:     "inst",
							What:     "Special",
							Location: s.cu.comp.Name() + ".Special",
						})
					s.cu.comp.TaskTracker().EndTask(taskID)
					state.PC += uint64(inst.ByteSize)
					s.cu.removeStaleInstBuffer(wf)
					madeProgress = true
					continue
				}
				next := InstructionState{ID: s.cu.comp.NewID(), PC: inst.PC,
					Raw: append([]byte(nil), buf[:inst.ByteSize]...)}
				s.cu.rememberInstruction(handle, next)
				wf.SetNextInstID(next.ID)
				madeProgress = true
				break
			}
		}
	}
	return madeProgress
}

// mustBeSupported stops the simulation when the decoder reports that the
// wavefront's next instruction is complete but not supported. Any other
// decode error means that the instruction's bytes are not all fetched yet,
// and the scheduler decodes again when more arrive; this one would leave the
// wavefront at its PC for ever.
func (s *SchedulerImpl) mustBeSupported(wf *Wavefront, err error) {
	var unsupported *insts.UnsupportedInstError
	if !errors.As(err, &unsupported) {
		return
	}

	start := wf.PC() - wf.execution().InstBufferStartPC
	log.Panicf("%s: failed to decode instruction at PC=0x%x: %v (bytes: %x)",
		s.cu.comp.Name(), wf.PC(), err,
		wf.execution().InstBuffer[start:start+uint64(unsupported.ByteSize)])
}

// DoFetch function of the scheduler will fetch instructions from the
// instruction memory. Without block fetch it requests the next line of the
// one wavefront that has waited longest.
func (s *SchedulerImpl) DoFetch() bool {
	if s.cu.comp.Spec.InstBlockByteSize > 0 {
		return s.doBlockFetch()
	}

	madeProgress := false
	wfs := s.fetchArbiter.Arbitrate(s.cu.WfPools)

	fetchLimit := min(4, len(wfs))
	for idx := 0; idx < fetchLimit; idx++ {
		wf := wfs[idx]

		if !s.cu.instMemPort().CanSend() {
			continue
		}

		unit := s.cu.fetchUnitByteSize()
		if len(wf.execution().InstBuffer) == 0 {
			wf.execution().InstBufferStartPC = wf.PC() &^ (unit - 1)
		}
		addr := s.cu.nextFetchPC(wf.execution())
		s.sendInstFetch(wf, addr, unit, false)
		if s.cu.FrontendStateTracker != nil {
			s.cu.FrontendStateTracker.RecordFetchRequest()
		}
		wf.execution().NextFetchPC = addr + unit
		madeProgress = true
	}

	return madeProgress
}

// sendInstFetch sends one instruction-memory read for the wavefront: a fetch
// into its instruction buffer, or a prefetch whose data is dropped.
func (s *SchedulerImpl) sendInstFetch(wf *Wavefront, addr uint64, byteSize uint64, prefetch bool) {
	s.sendInstFetchReq(wf, addr, addr, 0, byteSize, prefetch)
}

func (s *SchedulerImpl) sendBlockLineFetch(wf *Wavefront, blockAddr, lineBase, lineSize uint64) {
	s.sendInstFetchReq(wf, lineBase, blockAddr, lineBase, lineSize, false)
}

func (s *SchedulerImpl) sendInstFetchReq(
	wf *Wavefront, reqAddr, blockAddr, lineBase, byteSize uint64, prefetch bool,
) {
	port, dst := s.cu.instMemPort(), s.cu.comp.Spec.InstMem
	if prefetch {
		port, dst = s.cu.instPrefetchPort(), s.cu.comp.Spec.InstPrefetchMem
	}
	req := messaging.Msg{ID: s.cu.comp.NewID(),
		Src: port.AsRemote(),
		Dst: dst, Payload: memprotocol.ReadReq{Address: reqAddr,
			AccessByteSize: byteSize,
			PID:            wf.PID()}}

	info := new(InstFetchReqInfo)
	info.Req = req
	info.Address = blockAddr
	info.Line = lineBase
	info.PID = wf.PID()
	info.SIMD = wf.execution().SIMDID
	info.Epoch = wf.execution().FetchEpoch
	info.Prefetch = prefetch

	// A prefetch belongs to no wavefront: the wavefront may end, and its slot
	// be reused, before the reply arrives, which is then dropped.
	if !prefetch {
		info.Wavefront = wf
		wf.execution().IsFetching = true
	}

	// Give instruction fetch its own unit location instead of letting it fall
	// back to the bare CU name (singleKindLocation's default). That keeps "one
	// location, one kind": the bare CU name is no longer a task row, and fetch
	// can't collide with the sampled wavefront task (which also used to fall
	// back to the bare CU name). A prefetch is a task kind of its own, at its
	// own location: it stalls no wavefront, so consumers that account for
	// wavefront time, such as the CPI stack tracer, must not count it as a
	// fetch. Its parent is the wavefront whose fetch stream issued it, which
	// may end first, as a memory request may outlive its instruction.
	kind, location := "fetch", s.cu.names.fetcher
	if prefetch {
		kind, location = "prefetch", s.cu.names.prefetcher
	}
	info.FetchTaskID = s.cu.comp.TaskTracker().StartTask(s.cu.comp, tasks.StartInfo{
		ParentID: s.cu.comp.State.WFTasks[wf.UID],
		Kind:     kind,
		What:     kind,
		Location: location,
	})

	// The demand fetch is the one for the bytes right after the buffer; those
	// requested while it is in flight, and prefetches, wait for nothing.
	state := wf.execution()
	bufferEnd := state.InstBufferStartPC + uint64(len(state.InstBuffer))
	isDemandFetch := !prefetch && blockAddr == bufferEnd&^(byteSize-1)
	if isDemandFetch && state.InFlightInsts == 0 && !s.cu.hasInstructionReady(wf) {
		// Fetching while nothing is in flight: the wavefront is stalled with no
		// instruction available, waiting on the fetch path. (A fetch issued
		// while an instruction executes leaves InFlightInsts > 0 and is silent;
		// one with decoded/available bytes is also silent because the real
		// blocker is the execution unit that has not accepted the ready
		// instruction yet.)
		s.cu.markWfMilestone(wf, tasks.MilestoneKindHardwareResource, s.cu.names.fetcher)
	}
	s.cu.comp.State.InstFetch = append(s.cu.comp.State.InstFetch, s.cu.fetchState(info))
	s.cu.startRequest(req, info.FetchTaskID)
	port.Send(req)
}

// DoIssue function of the scheduler issues fetched instruction to the decoding
// units
//
//nolint:gocognit,funlen
func (s *SchedulerImpl) DoIssue() bool {
	madeProgress := false

	wfs := s.issueArbiter.Arbitrate(s.cu.WfPools)
	for _, wf := range wfs {
		inst := wf.NextInst()
		if inst.ExeUnit == insts.ExeUnitSpecial {
			madeProgress = s.issueToInternal(wf) || madeProgress

			continue
		}

		unit := s.getUnitToIssueTo(inst.ExeUnit, wf)
		if decoder, ok := unit.(*DecodeUnit); ok {
			if !decoder.CanAcceptWaveFor(wf) {
				continue
			}
		} else if !unit.CanAcceptWave() {
			continue
		}

		now := s.cu.comp.Spec.Freq.Cycle(s.cu.CurrentTime())
		execCycle, sbReadyCycle, delayReadyCycle, ok := s.reserveReadyCycle(wf, inst, now)
		if !ok {
			continue
		}

		wf.issueNext()
		if isLDSOrVMemWrite(inst) {
			if simd := s.cu.simdUnitOrNil(wf.execution().SIMDID); simd != nil {
				simd.noteVGPRPortAccess(now, false)
			}
		}

		s.recordWaveIssue(wf, wf.InstID(), delayReadyCycle)

		s.cu.beginInstruction(wf, wf.InstID())

		saluForwardRem := 0
		if s.scoreboardEnabled && wf.scoreboard() != nil {
			if s.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
				isSALUFIFOInst(inst) {
				saluForwardRem = wf.scoreboard().maxSALUForwardRem(inst)
			}
			latency := int(sbReadyCycle - now)
			if cycles := s.cu.matrixCoreCycles(inst); cycles > 0 {
				latency = cycles
				s.cu.occupyMatrixCore(wf, inst)
			}
			if latency > 0 {
				wf.scoreboard().MarkBusy(
					inst, latency)
			}
			if s.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
				inst.ExeUnit == insts.ExeUnitVALU {
				if isVCmpxInst(inst) {
					// v_cmpx_* writes EXEC: +5 cy to VALU/VMEM/LDS via
					// EXECVALUUntil, +18 cy to SALU EXEC readers /
					// s_cbranch_exec* (probe_isa_interlocks).
					wf.scoreboard().MarkEXECVALUHazard(int(sbReadyCycle - now))
					wf.scoreboard().SetEXECBusy(depCtrVaSdstCycles)
				} else if instWritesVCC(inst) {
					wf.scoreboard().SetVCCBusy(rdna35VCCBusyCycles)
				}
			}
			if s.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
				inst.ExeUnit == insts.ExeUnitScalar {
				execOffset := int(execCycle - now)
				wf.scoreboard().MarkSGPRVALUHazard(inst, execOffset+8)
				if isSALUFIFOInst(inst) {
					wf.scoreboard().MarkSALUSMEMHazard(inst, execOffset)
					wf.scoreboard().MarkSALUForward(
						inst, execOffset+rdna35SALUForwardWindow)
				}
			}
		}

		s.recordIssueBookkeeping(wf, inst, execCycle, now, saluForwardRem)

		s.cu.noteIssue(wf, inst)
		unit.AcceptWave(wf)
		wf.execution().State = wavefront.WfRunning

		madeProgress = true
	}
	return madeProgress
}

// RDNA 3.5 SALU SGPR forwarding window measured by bare-metal silicon sweeps
// (salu_sep/scc_probe2 on gfx1151): an SCC-writing scalar instruction reading
// an SGPR produced by an SALU instruction 1..5 cycles earlier bypasses the
// 2-cycle SGPR register-file read stage (operand ready at producer+4, 7-cycle
// execute-to-branch latency; >= 6 cycles reads the SGPR file for 9 cycles).
const (
	rdna35SALUForwardWindow  = 6
	rdna35SALUForwardReady   = 4
	rdna35SALURegFileReadGap = 2
)

func (s *SchedulerImpl) recordIssueBookkeeping(
	wf *Wavefront, inst *insts.Inst, execCycle, now uint64, saluForwardRem int,
) {
	isRDNA35 := s.cu.comp.Spec.ArchitectureType == arch.RDNA35
	if isRDNA35 {
		s.recordRDNA35IssueInterlocks(wf, inst, execCycle, now)
	}
	if s.sccToBranchCycles > 0 {
		s.recordSCCBranchDeadline(wf, inst, execCycle, now, saluForwardRem)
	}
	if isRDNA35 && (inst.InstName == "s_getreg_b32" || isScalarALU(inst)) {
		drain := getregDrainCycles
		if isScalarALU(inst) && writesSCC(inst) {
			drain += saluResultLatency
		}
		if ready := s.cu.comp.Spec.Freq.NCyclesLater(
			drain, s.cu.CurrentTime()); ready > wf.execution().GetregNotBefore {
			wf.execution().GetregNotBefore = ready
		}
	}
	if isRDNA35 && inst.ExeUnit == insts.ExeUnitVALU {
		s.recordRDNA35VALUToScalarDeadlines(wf, inst, execCycle, now)
	}
	if inst.ExeUnit == insts.ExeUnitVMem {
		wf.state().VectorIssuedAt = s.cu.CurrentTime()
	}
}

func (s *SchedulerImpl) recordRDNA35VALUToScalarDeadlines(
	wf *Wavefront, inst *insts.Inst, execCycle, now uint64,
) {
	if scalarSourceOperand(inst) {
		if ready := s.cu.comp.Spec.Freq.NCyclesLater(
			depCtrVaSsrcCycles, s.cu.CurrentTime()); ready > wf.execution().VALUToScalarNotBefore {
			wf.execution().VALUToScalarNotBefore = ready
		}
	}
	if instWritesNonVCCSDst(inst) {
		// Hardware ATT (depctr_va_sdst_s8 [32]->[33], attn-pipe-probe
		// Study 2 s2_m04 v_readlane->v_xor) and bare-metal gfx1151 sweeps
		// (probe_va_ssrc m7..m15, Study 4A op16/op17): any VALU writing a
		// non-VCC scalar destination - including VOP3b carry/64b ops whose
		// SDst is an SGPR or null - arms VA_SDST from its post-FIFO
		// execution cycle (execCycle) and holds subsequent SALUs of the
		// same wave for 18 cycles (depCtrVaSdstCycles). VALU writes to VCC
		// only stall SALU readers of VCC (via SetVCCBusy) or explicit
		// depctr_va_vcc(0), not unrelated SALUs.
		sdstCycles := depCtrVaSdstCycles
		if execCycle > now {
			sdstCycles += int(execCycle - now)
		}
		if ready := s.cu.comp.Spec.Freq.NCyclesLater(
			sdstCycles, s.cu.CurrentTime()); ready > wf.execution().VALUToScalarNotBefore {
			wf.execution().VALUToScalarNotBefore = ready
		}
	}
	if isVCmpxInst(inst) {
		// v_cmpx_* writes EXEC without stalling unrelated SALUs; EXEC
		// branches (s_cbranch_execz/nz) wait +18 cy (probe_isa_interlocks).
		if ready := s.cu.comp.Spec.Freq.NCyclesLater(
			depCtrVaSdstCycles, s.cu.CurrentTime()); ready > wf.execution().SCCBranchNotBefore {
			wf.execution().SCCBranchNotBefore = ready
		}
	}
}

func (s *SchedulerImpl) recordRDNA35IssueInterlocks(
	wf *Wavefront, inst *insts.Inst, execCycle, now uint64,
) {
	if inst.ExeUnit == insts.ExeUnitVALU && !isWMMAInst(inst) {
		// Queued VALU ops behind WMMAs drain VA_VDST after their actual
		// post-FIFO execution cycle (execCycle), not their issue cycle (now).
		if ready := execCycle + valuToDSIssueCycles; ready > wf.state().VA_VDSTNotBefore {
			wf.state().VA_VDSTNotBefore = ready
		}
	}
	if inst.ExeUnit == insts.ExeUnitLDS {
		access := inst.LDSAccess()
		sendCycles := uint64(1)
		if access.Write {
			sendCycles += uint64(max(1, access.Bytes/4) * access.Count)
		}
		if ready := now + dsToVALUBaseCycles + sendCycles; ready > wf.state().VM_VSRCNotBefore {
			wf.state().VM_VSRCNotBefore = ready
		}
	}
	if inst.ExeUnit == insts.ExeUnitVMem &&
		!(inst.FormatType == insts.FLAT && inst.Segment == 1 && wf.execution().ScratchBase == 0) {
		sendCycles := rdna35VMemBusSendCycles(inst)
		if ready := now + dsToVALUBaseCycles + sendCycles; ready > wf.state().VM_VSRCNotBefore {
			wf.state().VM_VSRCNotBefore = ready
		}
	}
}

func (s *SchedulerImpl) recordSCCBranchDeadline(
	wf *Wavefront, inst *insts.Inst, execCycle, now uint64, saluForwardRem int,
) {
	armsBranch := writesSCC(inst) || instWritesEXEC(inst)
	if s.cu.comp.Spec.ArchitectureType != arch.RDNA35 || !isScalarALU(inst) {
		if writesSCC(inst) {
			wf.execution().SCCBranchNotBefore = s.cu.comp.Spec.Freq.NCyclesLater(
				int(execCycle-now)+s.sccToBranchCycles, s.cu.CurrentTime())
		}
		return
	}
	if !armsBranch {
		if wf.execution().SCCBranchNotBefore > s.cu.CurrentTime() {
			// Non-SCC-writing SALU instructions (e.g. s_mov_b32) execute in
			// order behind the preceding SCC writer in the SALU pipeline,
			// pushing branch resolution later by one cycle each.
			wf.execution().SCCBranchNotBefore = s.cu.comp.Spec.Freq.NCyclesLater(
				1, wf.execution().SCCBranchNotBefore)
		}
		return
	}
	branchWait := int(execCycle-now) + s.sccToBranchCycles
	if saluForwardRem > 0 && saluForwardRem < rdna35SALUForwardWindow {
		age := rdna35SALUForwardWindow - saluForwardRem
		bypassExec := execCycle
		if wait := rdna35SALUForwardReady - age; wait > 0 && now+uint64(wait) > bypassExec {
			bypassExec = now + uint64(wait)
		}
		branchWait = int(bypassExec-now) +
			max(0, s.sccToBranchCycles-rdna35SALURegFileReadGap)
	}
	wf.execution().SCCBranchNotBefore = s.cu.comp.Spec.Freq.NCyclesLater(
		branchWait, s.cu.CurrentTime())
}

// reserveReadyCycle returns the scoreboard ready cycle and the s_delay_alu
// retirement cycle for an issuing instruction. Ordinary VALU instructions
// buffered in order behind WMMAs forward in-pipe after their normal scoreboard
// spacing, while s_delay_alu observes their actual post-FIFO retirement cycle.
func (s *SchedulerImpl) reserveReadyCycle(
	wf *Wavefront, inst *insts.Inst, now uint64,
) (execCycle uint64, sbReady uint64, delayReady uint64, ok bool) {
	execCycle = now
	sbReady = now + s.resultLatency(inst)
	delayReady = sbReady
	if !isWMMAInst(inst) {
		if s.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
			inst.ExeUnit == insts.ExeUnitVALU {
			simd := s.cu.simdUnit(wf.execution().SIMDID)
			exec, ready, delay, ok := simd.chargeVALUInstructionWithExec(wf, inst, now)
			if !ok {
				return 0, 0, 0, false
			}
			execCycle, sbReady, delayReady = exec, ready, delay
		} else if s.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
			isSALUFIFOInst(inst) {
			if scalar := s.cu.scalarUnit(wf.execution().SIMDID); scalar != nil {
				opReady := now
				if s.scoreboardEnabled && wf.scoreboard() != nil {
					opReady += uint64(wf.scoreboard().maxSALUSourceBusy(inst))
				}
				passes := uint64(1)
				if isHalfRateSALU(inst) {
					passes = saluMulPasses
				}
				exec, ready, ok := scalar.chargeSALU(
					wf, now, opReady, passes, s.resultLatency(inst))
				if !ok {
					return 0, 0, 0, false
				}
				execCycle, sbReady, delayReady = exec, ready, ready
			}
		}
		return execCycle, sbReady, delayReady, true
	}

	simd := s.cu.simdUnit(wf.execution().SIMDID)
	completion, delayReady, ok := simd.reserveWMMA(wf, inst, now)
	if !ok {
		return 0, 0, 0, false
	}
	if hold := completion + wmmaToDSCompletionHoldoffCycles; hold > wf.state().VA_VDSTNotBefore {
		wf.state().VA_VDSTNotBefore = hold
	}

	sbReady = completion + wmmaWritebackTailCycles

	return execCycle, sbReady, delayReady, true
}

func isLDSOrVMemWrite(inst *insts.Inst) bool {
	if inst == nil {
		return false
	}
	if inst.ExeUnit == insts.ExeUnitLDS {
		if inst.FormatType != insts.DS && inst.FormatType != insts.FLAT {
			return false
		}
		return inst.LDSAccess().Write
	}
	if inst.ExeUnit == insts.ExeUnitVMem {
		return isFLATStore(inst)
	}
	return false
}

// rdna35BarrierAdmissionCycles is the measured per-SIMD special/message pipe
// admission spacing for s_barrier on RDNA 3.5 (8 cycles in barrier_pc_mff ATT:
// +17135 -> +17143 with s=0; pc_m0f_cu ATT: +18896 -> +18900+3 = +18903).
const rdna35BarrierAdmissionCycles = 8

func (s *SchedulerImpl) recordRDNA35InternalIssue(wf *Wavefront) {
	inst := wf.NextInst()
	if s.cu.comp.Spec.ArchitectureType != arch.RDNA35 || inst == nil {
		return
	}
	nowCycle := s.cu.comp.Spec.Freq.Cycle(s.cu.CurrentTime())
	switch specialInstName(inst) {
	case "s_barrier":
		active := uint64(max(0, s.cu.comp.Spec.RDNA35LDSBarrierActiveCycles))
		wf.state().BarrierIssueCycle = nowCycle
		wf.state().BarrierEnterCycle = nowCycle + active
		wf.state().BarrierReleaseCycle = 0
		simd := wf.execution().SIMDID
		st := s.state()
		for len(st.BarrierFreeUntil) <= simd {
			st.BarrierFreeUntil = append(st.BarrierFreeUntil, 0)
		}
		for len(st.BarrierWindowCycle) <= simd {
			st.BarrierWindowCycle = append(st.BarrierWindowCycle, 0)
		}
		if st.BarrierWindowCycle[simd] != 0 && nowCycle == st.BarrierWindowCycle[simd] {
			st.BarrierWindowCycle[simd] = 0
		} else {
			st.BarrierWindowCycle[simd] = nowCycle + 1
		}
		st.BarrierFreeUntil[simd] = nowCycle + rdna35BarrierAdmissionCycles
	case "buffer_gl0_inv":
		// buffer_gl0_inv is an MUBUF/VMEM cache-control op (ATT lev_mwg_lds16
		// g20: +7 cy to v_add3_u32, +8 cy to ds_load_b128; 8x(gl0_inv+v_add)
		// = 190 cy = 7*(7+16)+7+22): arm VM_VSRC (+7) and VMem->LDS (+8).
		if ready := nowCycle + dsToVALUBaseCycles + 1; ready > wf.state().VM_VSRCNotBefore {
			wf.state().VM_VSRCNotBefore = ready
		}
		if ready := nowCycle + 2 + dsToVALUBaseCycles; ready > wf.state().VMemToLDSNotBefore {
			wf.state().VMemToLDSNotBefore = ready
		}
	}
}

func (s *SchedulerImpl) issueToInternal(wf *Wavefront) bool {
	s.recordRDNA35InternalIssue(wf)
	wf.issueNext()
	s.state().Internal = append(s.state().Internal, s.cu.useWave(wf))
	if inst := wf.Inst(); inst != nil && specialInstName(inst) == "s_sleep" {
		units := int(inst.SImm16.IntValue & 127)
		cycles := 0
		if s.cu.comp.Spec.ArchitectureType == arch.RDNA35 {
			if units > 0 {
				// RDNA 3.5 s_sleep N sleeps until N ticks of the
				// free-running 64-cycle counter after the issue cycle.
				nowCycle := s.cu.comp.Spec.Freq.Cycle(s.cu.CurrentTime())
				nextTick := (nowCycle/64 + uint64(units)) * 64
				cycles = int(nextTick - nowCycle)
			}
		} else if s.cu.comp.Spec.IsCDNA3 || s.cu.comp.Spec.IsCDNA4 {
			// CDNA3/4 S_SLEEP durations are approximate. Use the upper end
			// of the specified 64-clock interval, starting at issue.
			cycles = 64 * units
		}
		if cycles != 0 {
			wf.state().SleepUntil = s.cu.comp.Spec.Freq.NCyclesLater(cycles, s.cu.CurrentTime())
			s.cu.comp.TickAt(wf.state().SleepUntil)
		}
	}
	wf.execution().State = wavefront.WfRunning

	s.recordWaveIssue(wf, wf.InstID(), 0)

	s.cu.beginInstruction(wf, wf.InstID())

	return true
}

// resultLatency returns the cycle at which an instruction's result becomes
// available relative to its issue. WMMA normally overrides this with the SIMD
// pipe's assigned completion.
func (s *SchedulerImpl) resultLatency(inst *insts.Inst) uint64 {
	if inst == nil {
		return 0
	}

	if s.cu.comp.Spec.ArchitectureType == arch.RDNA35 {
		return uint64(rdna35ScoreboardLatency(inst))
	}

	return uint64(scoreboardLatency(inst, s.uniformVALUCycles))
}

func (s *SchedulerImpl) getUnitToIssueTo(
	u insts.ExeUnit, wf *Wavefront,
) SubComponent {
	switch u {
	case insts.ExeUnitBranch:
		return s.cu.branchUnitForWave(wf)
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
	if len(s.state().Internal) == 0 {
		return false
	}

	madeProgress := false

	// released holds the waves that left the list because their barrier
	// opened while another wave of their work-group was evaluated.
	released := make(map[waveHandle]bool)
	newExecuting := s.state().Internal[:0]
	for _, id := range s.state().Internal {
		if released[id] {
			continue
		}

		executing := s.cu.wave(id)
		instruction := executing.InstID()
		instProgress := false
		instCompleted := false
		opensBarrier := false

		switch specialInstName(executing.Inst()) {
		case "s_endpgm":
			instProgress, instCompleted, opensBarrier = s.evalSEndPgm(executing)
		case "s_sendmsg":
			instProgress, instCompleted = s.evalSSendMsg(executing)
		case "s_barrier":
			instProgress, instCompleted, opensBarrier = s.evalSBarrier(executing)
		case "s_waitcnt", "s_waitcnt_vmcnt", "s_waitcnt_lgkmcnt",
			"s_waitcnt_vscnt", "s_waitcnt_expcnt":
			instProgress, instCompleted = s.evalSWaitCnt(executing)
		case "s_sleep":
			if executing.state().SleepUntil <= s.cu.CurrentTime() {
				executing.state().SleepUntil = 0
				s.cu.UpdatePCAndSetReady(executing)
				instProgress, instCompleted = true, true
			}
		case "s_wakeup":
			s.evalSWakeup(executing)
			s.cu.UpdatePCAndSetReady(executing)
			instProgress, instCompleted = true, true
		case "s_waitcnt_depctr":
			instProgress, instCompleted = s.evalSWaitCntDepCtr(executing)
		case "s_clause":
			instProgress, instCompleted = s.evalSClause(executing)
		case "s_delay_alu":
			instProgress, instCompleted = s.evalSDelayALU(executing)
		case "s_setprio":
			instProgress, instCompleted = s.evalSSetPrio(executing)
		case "s_set_inst_prefetch_distance":
			instProgress, instCompleted = s.evalSPrefetchDistance(executing)
		case "buffer_gl0_inv":
			instProgress, instCompleted = s.evalBufferGL0Inv(executing)
		default:
			// The program has to make progress
			s.cu.UpdatePCAndSetReady(executing)
			instProgress = true
			instCompleted = true
		}
		madeProgress = instProgress || madeProgress

		if opensBarrier {
			s.openBarrier(executing, released)
		}

		if instCompleted {
			s.cu.completeInstruction(executing, instruction)
			if executionEnded(executing.execution().State) {
				s.cu.endWaveTask(executing)
			}
		} else {
			newExecuting = append(newExecuting, id)
		}
	}

	s.state().Internal = slices.DeleteFunc(newExecuting,
		func(id waveHandle) bool { return released[id] })

	return madeProgress
}

// rdna35MsgDeallocVGPRs is the RDNA 3.5 S_SENDMSG immediate ID (Table 15)
// that releases a wavefront's physical VGPR allocation early once its prior
// VGPR reads/writes have drained, without waiting for vscnt(0) global stores.
const rdna35MsgDeallocVGPRs = 0x03

func (s *SchedulerImpl) evalSSendMsg(
	wf *Wavefront,
) (madeProgress bool, instCompleted bool) {
	inst := wf.Inst()
	exec := wf.execution()
	isDealloc := s.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
		inst != nil && inst.SImm16 != nil &&
		(uint16(inst.SImm16.IntValue)&0xff) == rdna35MsgDeallocVGPRs &&
		!exec.VGPRDeallocated
	if !isDealloc {
		s.cu.UpdatePCAndSetReady(wf)
		return true, true
	}

	nowCycle := s.cu.comp.Spec.Freq.Cycle(s.cu.CurrentTime())
	if exec.OutstandingVectorMemAccess > exec.OutstandingVectorMemStore ||
		exec.OutstandingScalarMemAccess > 0 ||
		s.cu.matrixPending(wf) {
		return false, false
	}
	if vmem, ok := s.cu.VectorMemUnit.(*VectorMemoryUnit); ok &&
		vmem.waveHasPendingBus(wf.handle, exec.SIMDID) {
		return false, false
	}
	if simd := s.cu.simdUnitOrNil(exec.SIMDID); simd != nil &&
		simd.waveVALUFIFOReady(wf.handle, nowCycle) > nowCycle {
		return false, false
	}

	req := wf.group().state().Request
	if req.ID != 0 && req.Src != "" {
		port := s.cu.acePort()
		if !port.CanSend() {
			return false, false
		}
		port.Send(messaging.Msg{
			ID:  s.cu.comp.NewID(),
			Src: port.AsRemote(),
			Dst: req.Src,
			Payload: protocol.WaveVGPRDeallocMsg{
				MapWGReqID:  req.ID,
				WavefrontID: wf.UID,
			},
		})
	}

	s.resetVGPRValue(wf)
	exec.VGPRDeallocated = true
	s.cu.UpdatePCAndSetReady(wf)
	return true, true
}

// evalSEndPgm ends the wavefront once its memory accesses (including global
// stores tracked by vscnt) have drained and its MFMA, if any, has completed.
// It reports whether that opens the barrier its work-group waits at: the
// wavefront was the last one the others at the barrier waited for.
func (s *SchedulerImpl) evalSEndPgm(
	wf *Wavefront,
) (madeProgress bool, instCompleted bool, opensBarrier bool) {
	wf.state().StopFetch = true
	if wf.execution().OutstandingVectorMemAccess > 0 ||
		wf.execution().OutstandingVectorMemStore > 0 ||
		wf.execution().OutstandingScalarMemAccess > 0 ||
		s.cu.matrixPending(wf) || s.cu.hasActiveGL0Inv() {
		return false, false, false
	}

	// sampling
	now := s.cu.CurrentTime()
	if s.cu.comp.Resources.Sampler != nil && !s.cu.comp.Resources.Sampler.IfDisable() {
		issuetime, found := s.cu.comp.State.WFTimes[wf.UID]
		if found {
			finishtime := now
			wf.execution().SampleFinishTime = finishtime
			wf.execution().SampleIssueTime = issuetime
			delete(s.cu.comp.State.WFTimes, wf.UID)
		}
	}

	s.markMemDrained(wf, "s_endpgm")
	s.cu.markWfMilestone(wf, tasks.MilestoneKindWork, "execution")
	opensBarrier = s.areAllOtherWfsInWGAtBarrier(wf.group(), wf) &&
		!s.areAllOtherWfsExecutionEnded(wf.group(), wf)
	s.resetRegisterValue(wf)
	wf.execution().State = wavefront.WfCompleted
	if wf.execution().IsFetching {
		wf.execution().State = wavefront.WfDraining
	}

	return true, true, opensBarrier
}

func (s *SchedulerImpl) areAllOtherWfsExecutionEnded(
	wg *WorkGroup,
	currWf *Wavefront,
) bool {
	for _, wf := range wg.waves() {
		if wf.UID == currWf.UID {
			continue
		}

		if !executionEnded(wf.execution().State) {
			return false
		}
	}

	return true
}

func (s *SchedulerImpl) areAllOtherWfsInWGAtBarrier(
	wg *WorkGroup,
	currWf *Wavefront,
) bool {
	for _, wf := range wg.waves() {
		if wf.UID == currWf.UID {
			continue
		}

		if wf.execution().State != wavefront.WfAtBarrier &&
			!executionEnded(wf.execution().State) {
			return false
		}
	}

	return true
}

func (s *SchedulerImpl) resetVGPRValue(wf *Wavefront) {
	co := &wf.codeObject().Meta
	if co.WIVgprCount > 0 {
		vRegFile := s.cu.VRegFile[wf.execution().SIMDID].(*SimpleRegisterFile)
		vRegStorage := vRegFile.bytes()
		data := make([]byte, co.WIVgprCount*4)
		for i := 0; i < wf.LaneCount(); i++ {
			offset := uint64(wf.execution().VRegOffset + vRegFile.ByteSizePerLane*i)
			copy(vRegStorage[offset:], data)
		}
	}
}

func (s *SchedulerImpl) resetRegisterValue(wf *Wavefront) {
	if !wf.execution().VGPRDeallocated {
		s.resetVGPRValue(wf)
	}

	co := &wf.codeObject().Meta
	if co.WFSgprCount > 0 {
		sRegFile := s.cu.SRegFile.(*SimpleRegisterFile)
		sRegStorage := sRegFile.bytes()
		data := make([]byte, co.WFSgprCount*4)
		offset := uint64(wf.execution().SRegOffset)
		copy(sRegStorage[offset:], data)
	}
}

// evalSWakeup wakes every sleeping wave in the issuing wave's work-group.
func (s *SchedulerImpl) evalSWakeup(wf *Wavefront) {
	now := s.cu.CurrentTime()
	for _, w := range wf.group().waves() {
		if w.state().SleepUntil == 0 {
			continue
		}
		w.state().SleepUntil = 0
		s.cu.comp.TickAt(s.cu.comp.Spec.Freq.NCyclesLater(1, now))
	}
}

// evalSBarrier brings the wavefront to the barrier. On RDNA 3.5 a multi-wave
// s_barrier spends an active pipeline stage before arriving at the shared WGP
// barrier controller (1 arrival/cycle), which broadcasts release after
// RDNA35LDSBarrierReleaseCycles once the last live wave's arrival is logged.
// Single-wave work-groups treat s_barrier as a no-op (bypass).
func (s *SchedulerImpl) evalSBarrier(
	wf *Wavefront,
) (madeProgress bool, instCompleted bool, opensBarrier bool) {
	nowCycle := s.cu.comp.Spec.Freq.Cycle(s.cu.CurrentTime())
	isRDNA35 := s.cu.comp.Spec.ArchitectureType == arch.RDNA35
	if isRDNA35 && s.cu.comp.Spec.SingleWaveWGBypassBarrier &&
		len(wf.group().waves()) <= 1 {
		wf.state().BarrierIssueCycle = 0
		wf.state().BarrierEnterCycle = 0
		wf.state().BarrierReleaseCycle = 0
		wf.execution().State = wavefront.WfAtBarrier
		return true, true, true
	}
	if isRDNA35 && nowCycle < wf.state().BarrierEnterCycle {
		return true, false, false
	}
	if isRDNA35 && wf.execution().State != wavefront.WfAtBarrier {
		s.recordRDNA35BarrierArrival(wf, nowCycle)
	}

	wf.execution().State = wavefront.WfAtBarrier
	if s.areAllLiveWfInWGAtBarrier(wf.group()) {
		rel := s.ensureBarrierReleaseCycle(wf, nowCycle, isRDNA35)
		if nowCycle < rel {
			return true, false, false
		}
		return true, true, true
	}

	if len(s.state().Barrier) < s.barrierBufferSize {
		s.state().Barrier = append(s.state().Barrier, s.cu.useWave(wf))
		return true, true, false
	}

	return false, false, false
}

func (s *SchedulerImpl) recordRDNA35BarrierArrival(wf *Wavefront, nowCycle uint64) {
	st := s.state()
	ctrl := nowCycle + 1
	if st.BarrierCtrlFreeUntil >= nowCycle {
		ctrl = st.BarrierCtrlFreeUntil + 1
	}
	st.BarrierCtrlFreeUntil = ctrl
	simd := wf.execution().SIMDID
	for len(st.BarrierFreeUntil) <= simd {
		st.BarrierFreeUntil = append(st.BarrierFreeUntil, 0)
	}
	// Backpressure from the shared WGP barrier controller delays the SIMD's
	// message-pipe completion ack when multiple SIMDs arrive simultaneously.
	if ack := ctrl + 1; ack > st.BarrierFreeUntil[simd] {
		st.BarrierFreeUntil[simd] = ack
	}
}

func (s *SchedulerImpl) ensureBarrierReleaseCycle(
	wf *Wavefront, nowCycle uint64, isRDNA35 bool,
) uint64 {
	if rel := wf.state().BarrierReleaseCycle; rel != 0 {
		return rel
	}
	rel := nowCycle
	if isRDNA35 {
		release := uint64(max(0, s.cu.comp.Spec.RDNA35LDSBarrierReleaseCycles))
		arrivalDone := max(nowCycle, s.state().BarrierCtrlFreeUntil)
		rel = arrivalDone + release
	}
	for _, other := range wf.group().waves() {
		if !executionEnded(other.execution().State) &&
			other.execution().State == wavefront.WfAtBarrier {
			other.state().BarrierReleaseCycle = rel
		}
	}
	wf.state().BarrierReleaseCycle = rel
	if rel > nowCycle {
		s.cu.comp.TickAt(s.cu.comp.Spec.Freq.NCyclesLater(
			int(rel-nowCycle), s.cu.CurrentTime()))
	}
	return rel
}

// areAllLiveWfInWGAtBarrier reports whether every wavefront of the work-group
// whose execution has not ended is at the barrier. A wavefront that ran
// s_endpgm never reaches the barrier, and the others do not wait for it.
func (s *SchedulerImpl) areAllLiveWfInWGAtBarrier(wg *WorkGroup) bool {
	for _, wf := range wg.waves() {
		state := wf.execution().State
		if state != wavefront.WfAtBarrier && !executionEnded(state) {
			return false
		}
	}
	return true
}

// openBarrier releases the wavefronts of the opener's work-group that wait at
// the barrier: each continues after its s_barrier. The opener is the
// wavefront that reached the barrier last, or the one whose s_endpgm the
// others waited for; the caller completes its instruction. An s_barrier
// completes once: when its wavefront enters the barrier buffer or opens the
// barrier, or here, for a wavefront that found the buffer full and still
// holds its s_barrier in the scheduler. Those wavefronts are recorded as
// released, so that the caller drops them from the scheduler. The wavefronts
// whose execution has ended are left alone.
func (s *SchedulerImpl) openBarrier(opener *Wavefront, released map[waveHandle]bool) {
	wg := opener.group()
	wg.state().BarrierCount++
	for _, wf := range wg.waves() {
		wf.state().BarrierIssueCycle = 0
		wf.state().BarrierEnterCycle = 0
		wf.state().BarrierReleaseCycle = 0
		if wf.execution().State != wavefront.WfAtBarrier {
			continue
		}

		buffered := slices.Contains(s.state().Barrier, wf.handle)
		if !buffered && wf.handle != opener.handle {
			s.cu.completeInstruction(wf, wf.InstID())
			released[wf.handle] = true
		}

		s.cu.UpdatePCAndSetReady(wf)
	}

	s.removeAllWfFromBarrierBuffer(wg)
}

func (s *SchedulerImpl) removeAllWfFromBarrierBuffer(wg *WorkGroup) {
	newBarrierBuffer := make([]waveHandle, 0, s.barrierBufferSize)
	for _, id := range s.state().Barrier {
		wavefront := s.cu.wave(id)
		if wavefront.group().UID != wg.UID {
			newBarrierBuffer = append(newBarrierBuffer, id)
		}
	}
	s.state().Barrier = newBarrierBuffer
}

func (s *SchedulerImpl) evalSWaitCnt(
	wf *Wavefront,
) (madeProgress bool, instCompleted bool) {
	done := true
	inst := wf.Inst()

	switch inst.InstName {
	case "s_waitcnt_vmcnt":
		if wf.execution().OutstandingVectorMemAccess > inst.VMCNT {
			done = false
		}
	case "s_waitcnt_lgkmcnt":
		done = s.lgkmWaitReady(wf, inst.LKGMCNT)
	case "s_waitcnt_vscnt":
		if wf.execution().OutstandingVectorMemStore > inst.VSCNT {
			done = false
		}
	case "s_waitcnt_expcnt":
		// Exports do not return through this CU's memory pipelines. Keep
		// the counter explicit so a future export path cannot silently
		// become a no-op.
		if wf.execution().OutstandingExportAccess > inst.EXPCNT {
			done = false
		}
	default:
		if !s.lgkmWaitReady(wf, inst.LKGMCNT) {
			done = false
		}
		if wf.execution().OutstandingVectorMemAccess > inst.VMCNT {
			done = false
		}
	}

	if done && inst.VMCNT == 0 && wf.state().VectorReadVisibleAt > s.cu.CurrentTime() {
		s.cu.comp.TickAt(wf.state().VectorReadVisibleAt)
		return false, false
	}

	if done && s.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
		(inst.InstName == "s_waitcnt" || inst.InstName == "s_waitcnt_lgkmcnt") {
		nowCycle := s.cu.comp.Spec.Freq.Cycle(s.cu.CurrentTime())
		if wf.state().LDSReturnVisibleAt > nowCycle {
			s.cu.comp.TickAt(s.cu.comp.Spec.Freq.NCyclesLater(
				int(wf.state().LDSReturnVisibleAt-nowCycle), s.cu.CurrentTime()))
			return true, false
		}
	}

	if done {
		s.cu.resumeAfterWait(wf, inst)
		// The outstanding memory accesses the S_WAITCNT was waiting on have
		// drained to the requested counts: mark the end of that wait.
		s.markMemDrained(wf, "s_waitcnt")
		s.cu.UpdatePCAndSetReady(wf)
		return true, true
	}

	return false, false
}

// lgkmWaitReady reports whether scalar/LDS memory plus any pending real-time
// clock reads have drained to target. A real memory reply can satisfy a partial
// wait sooner than a clock deadline, so we leave the wait active and schedule a
// wake at the needed deadline.
func (s *SchedulerImpl) lgkmWaitReady(wf *Wavefront, target int) bool {
	issue := &wf.state().Issue
	issue.retireClocks(s.cu.CurrentTime())
	pending := wf.execution().OutstandingScalarMemAccess
	if need := pending + len(issue.RealtimeReady) - target; need > 0 {
		if need <= len(issue.RealtimeReady) {
			s.cu.comp.TickAt(issue.RealtimeReady[need-1])
		}
		return false
	}
	return true
}

// markMemDrained records a "data" milestone on a wavefront's instruction task,
// marking the moment the memory accesses it was waiting on have drained.
func (s *SchedulerImpl) markMemDrained(wf *Wavefront, what string) {
	s.cu.comp.TaskTracker().AddMilestone(tasks.Milestone{
		TaskID: s.cu.comp.State.InstTasks[wf.InstID()],
		Kind:   tasks.MilestoneKindData,
		What:   what,
	})
}

func workGroupTimings(wg *WorkGroup) []protocol.WavefrontTiming {
	times := make([]protocol.WavefrontTiming, 0, len(wg.waves()))
	for _, w := range wg.waves() {
		times = append(
			times,
			protocol.WavefrontTiming{WavefrontID: w.UID,
				IssueTime: w.execution().SampleIssueTime, FinishTime: w.execution().SampleFinishTime},
		)
	}
	return times
}

func (s *SchedulerImpl) state() *SchedulerState { return &s.cu.comp.State.Scheduler }

// specialInstName returns the semantic name of an instruction that executes in
// the scheduler. Descriptions decoded from RDNA3.5 ISA bytes always carry the
// name; opcode-only descriptions (GCN3 unit tests and legacy fixtures) fall
// back to the GCN3 special-instruction numbering.
func specialInstName(inst *insts.Inst) string {
	if inst == nil {
		return ""
	}
	if inst.InstName != "" {
		return inst.InstName
	}

	switch inst.Opcode {
	case 1:
		return "s_endpgm"
	case 10:
		return "s_barrier"
	case 12:
		return "s_waitcnt"
	case 14:
		return "s_sleep"
	default:
		return ""
	}
}

// instWritesVCC reports whether a VALU instruction updates VCC implicitly or
// through an explicit SDst/Dst VCC operand (VOPC v_cmp_*, VOP3b carry/borrow
// forms). RDNA 3.5 v_cmpx_* writes EXEC only, not VCC.
func instWritesVCC(inst *insts.Inst) bool {
	if inst == nil {
		return false
	}
	if inst.FormatType == insts.VOPC {
		return !strings.HasPrefix(inst.InstName, "v_cmpx_")
	}
	for _, op := range []*insts.Operand{inst.Dst, inst.SDst} {
		if op == nil || op.OperandType != insts.RegOperand || op.Register == nil {
			continue
		}
		switch op.Register.RegType {
		case insts.VCC, insts.VCCLO, insts.VCCHI:
			return true
		}
	}
	return false
}

// instWritesSGPR reports whether a VALU instruction writes an ordinary SGPR
// destination (Dst or VOP3b SDst, excluding NULL and VCC).
func instWritesSGPR(inst *insts.Inst) bool {
	if inst == nil {
		return false
	}
	for _, op := range []*insts.Operand{inst.Dst, inst.SDst} {
		if op == nil || op.OperandType != insts.RegOperand || op.Register == nil {
			continue
		}
		if op.Register.IsSReg() {
			return true
		}
	}
	return false
}
