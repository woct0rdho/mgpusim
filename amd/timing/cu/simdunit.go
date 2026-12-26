package cu

import (
	"strings"

	"github.com/sarchlab/akita/v5/sim/hooking"
	"github.com/sarchlab/akita/v5/sim/tasks"
	"github.com/sarchlab/akita/v5/sim/timing"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/emu"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

// A SIMDUnit performs branch operations
type SIMDUnit struct {
	hooking.HookableBase

	cu    *ComputeUnit
	index int

	name string

	alu emu.ALU

	// Pipeline mode fields (used when scoreboardEnabled)
	pipelineCapacity int

	scoreboardEnabled bool

	// issueOverlap releases the wavefront for its next issue during the last
	// execute cycle of an instruction (pipeline mode only).
	issueOverlap bool

	// uniformCycles gives f64 instructions the same execution time as others.
	uniformCycles bool

	NumSinglePrecisionUnit int
}

// NewSIMDUnit creates a new branch unit, injecting the dependency of
// the compute unit.
func NewSIMDUnit(
	cu *ComputeUnit,
	name string,
	alu emu.ALU,
) *SIMDUnit {
	u := new(SIMDUnit)
	u.name = name
	u.cu = cu
	u.alu = alu

	u.NumSinglePrecisionUnit = 16

	return u
}

// CanAcceptWave checks if the buffer of the read stage is occupied or not
func (u *SIMDUnit) CanAcceptWave() bool {
	if u.scoreboardEnabled {
		return len(u.state().Slots) < u.pipelineCapacity
	}
	return u.state().Exec == 0
}

// IsIdle checks if the buffer of the read stage is occupied or not
func (u *SIMDUnit) IsIdle() bool {
	if u.scoreboardEnabled {
		u.state().Idle = len(u.state().Slots) == 0
		return u.state().Idle
	}
	u.state().Idle = (u.state().Exec == 0)
	return u.state().Idle
}

// AcceptWave moves one wavefront into the read buffer of the branch unit
func (u *SIMDUnit) AcceptWave(wave *Wavefront) {
	cycleLeft := 64 / u.NumSinglePrecisionUnit
	if u.cu.comp.Spec.ArchitectureType == arch.RDNA35 {
		// RDNA3.5 issues one VALU instruction per SIMD per cycle, including a
		// wave32 VOPD. The four-cycle value is the dependency latency used by
		// the GCN3 model, not the independent-instruction throughput.
		cycleLeft = 1
	}
	if !u.uniformCycles && strings.Contains(wave.Inst().InstName, "f64") {
		cycleLeft = 64 / (u.NumSinglePrecisionUnit / 2)
	}
	if isWMMAInst(wave.Inst()) {
		cycleLeft = wmmaExecutionCycles
	}
	if isVOPDInst(wave.Inst()) {
		cycleLeft = vopdExecutionCycles
	}

	if u.scoreboardEnabled {
		slot := SIMDSlotState{
			WF:     u.cu.useWave(wave),
			Cycles: cycleLeft,
			Inst:   wave.InstID(),
		}
		u.state().Slots = append(u.state().Slots, slot)
		u.state().Slots[len(u.state().Slots)-1].Task = u.logPipelineTaskStart(wave.InstID())
		return
	}

	u.state().Exec = u.cu.useWave(wave)
	u.state().Cycles = cycleLeft
	u.state().Task = u.logPipelineTaskStart(u.cu.wave(u.state().Exec).InstID())
}

// canAcceptWMMA reports whether the SIMD's WMMA pipe and post-issue FIFO have
// room for another WMMA instruction at the given cycle.
func (u *SIMDUnit) canAcceptWMMA(now uint64) bool {
	u.pruneWMMACompletions(now)
	u.pruneVALUCredits(now)
	return len(u.state().WMMACompletions) < wmmaPipeDepth &&
		len(u.state().VALUCreditFree) < valuPostIssueDepth
}

// canAcceptVALU reports whether the SIMD's post-issue FIFO has a free credit
// for a non-WMMA VALU or VOPD instruction at the given cycle.
func (u *SIMDUnit) canAcceptVALU(now uint64) bool {
	u.pruneWMMACompletions(now)
	u.pruneVALUCredits(now)
	u.pruneVALUFIFO(now)
	if len(u.state().VALUCreditFree) >= valuPostIssueDepth {
		return false
	}
	if len(u.state().WMMACompletions) > 0 && u.state().WMMAPipeReady > now {
		// While the shared pipe is servicing a WMMA, VALU/VOPD instructions
		// share the 8-credit post-issue queue (VALUCreditFree) rather than
		// being double-gated by the 5-entry ordinary-VALU RAW backlog.
		return true
	}
	pending := 0
	for _, entry := range u.state().VALUFIFO {
		if entry.ExecCycle > now {
			pending++
		}
	}
	return pending < valuFIFODepth
}

// pruneVALUFIFO releases entries whose result is ready at or before now.
func (u *SIMDUnit) pruneVALUFIFO(now uint64) {
	fifo := u.state().VALUFIFO
	kept := fifo[:0]
	for _, entry := range fifo {
		if entry.ReadyCycle > now {
			kept = append(kept, entry)
		}
	}
	u.state().VALUFIFO = kept
}

// waveVALUFIFOReady returns the latest result-ready cycle among the in-flight
// VALU FIFO entries of one wave. It is the drain point used by s_getreg_b32.
func (u *SIMDUnit) waveVALUFIFOReady(wf waveHandle, now uint64) uint64 {
	ready := now
	for _, entry := range u.state().VALUFIFO {
		if entry.WF == wf && entry.ReadyCycle > ready {
			ready = entry.ReadyCycle
		}
	}
	return ready
}

// chargeVALUInstruction admits an ordinary VALU or VOPD instruction into the
// per-SIMD post-issue FIFO. Stage 1 may issue dependent VALU instructions
// ahead of their producer; Stage 2 enforces the in-order pipe, operand
// readiness, and 5-cycle result latency. Behind an active WMMA, the shared
// WMMA/VALU pipe (WMMAPipeReady / VALUCreditFree) governs execution order and
// completion while VALUFIFO records the wave's drain cycle for s_getreg_b32.
func (u *SIMDUnit) chargeVALUInstruction(
	wf *Wavefront, inst *insts.Inst, now uint64,
) (ready uint64, delayReady uint64, ok bool) {
	if !u.canAcceptVALU(now) {
		return 0, 0, false
	}
	wasQueued := len(u.state().WMMACompletions) > 0 && u.state().WMMAPipeReady > now
	legacyReady := u.chargeVALU(now)
	if isVOPDInst(inst) {
		readyAt := now + vopdLDSWritebackHoldoffCycles
		if readyAt > u.state().VOPDLDSNotBefore {
			u.state().VOPDLDSNotBefore = readyAt
		}
	}
	if wasQueued {
		u.state().VALUFIFO = append(u.state().VALUFIFO, VALUFIFOEntry{
			WF: wf.handle, Inst: wf.InstID(), ExecCycle: now, ReadyCycle: legacyReady,
		})
		return now + valuFIFOLatency, legacyReady, true
	}

	depReady := now
	if sb := wf.scoreboard(); sb != nil {
		depReady = sb.VALUDependencyCycle(inst, now)
	}
	passes := uint64(1)
	if isQuarterRateVALU(inst) {
		passes = 4
	}
	exec := now
	if fifo := u.state().VALUFIFO; len(fifo) > 0 && fifo[len(fifo)-1].ExecCycle+1 > exec {
		exec = fifo[len(fifo)-1].ExecCycle + 1
	}
	if depReady > exec {
		exec = depReady
	}
	execEnd := exec + passes - 1
	ready = execEnd + valuFIFOLatency
	delayReady = ready
	u.state().VALUFIFO = append(u.state().VALUFIFO, VALUFIFOEntry{
		WF: wf.handle, Inst: wf.InstID(), ExecCycle: execEnd, ReadyCycle: ready,
	})
	return ready, delayReady, true
}

// reserveWMMA admits a WMMA to the pipe and returns the cycle at which its
// result becomes available. The pipe is a FIFO with a 100/3-cycle phase: a
// 33-cycle service interval plus one extra cycle every third instruction,
// which is the integer representation of the measured 33.33-cycle average.
func (u *SIMDUnit) reserveWMMA(now uint64, distinctOperands bool) (uint64, bool) {
	if !u.canAcceptWMMA(now) {
		return 0, false
	}

	base := now
	if u.state().WMMAPipeReady > base {
		base = u.state().WMMAPipeReady
	}

	completions := u.state().WMMACompletions
	if len(completions) > 0 {
		last := completions[len(completions)-1]
		if last > base {
			base = last
		}
	}

	interval := uint64(wmmaPipeInterval)
	if u.state().WMMAPipeSequence%3 == 0 {
		interval++
	}
	if distinctOperands {
		interval += wmmaDistinctOperandCycles
	}
	u.state().WMMAPipeSequence++

	completion := base + interval
	u.state().WMMACompletions = append(completions, completion)
	u.state().WMMAPipeReady = completion
	u.state().VALUCreditFree = append(
		u.state().VALUCreditFree, completion+valuCreditTailCycles)

	return completion, true
}

// chargeVALU reserves a post-issue FIFO credit, adds one cycle of shared-pipe
// service for a non-WMMA VALU or VOPD instruction, and returns the cycle at
// which the instruction retires from the VALU writeback stage.
func (u *SIMDUnit) chargeVALU(now uint64) uint64 {
	u.pruneWMMACompletions(now)
	u.pruneVALUCredits(now)

	start := now
	queued := false
	if u.state().WMMAPipeReady > start {
		start = u.state().WMMAPipeReady
		queued = true
	}
	pipeEnd := start + 1
	u.state().WMMAPipeReady = pipeEnd

	u.state().VALUCreditFree = append(
		u.state().VALUCreditFree, pipeEnd+valuCreditTailCycles)

	if queued {
		return pipeEnd + valuQueuedResultTail
	}
	return now + valuDelayLatency
}

func (u *SIMDUnit) pruneWMMACompletions(now uint64) {
	completions := u.state().WMMACompletions
	n := 0
	for n < len(completions) && completions[n] <= now {
		n++
	}

	if n > 0 {
		u.state().WMMACompletions = completions[n:]
	}
}

func (u *SIMDUnit) pruneVALUCredits(now uint64) {
	credits := u.state().VALUCreditFree
	n := 0
	for n < len(credits) && credits[n] <= now {
		n++
	}

	if n > 0 {
		u.state().VALUCreditFree = credits[n:]
	}
}

func (u *SIMDUnit) currentCycle() uint64 {
	return u.cu.comp.Spec.Freq.Cycle(u.cu.CurrentTime())
}

// simdUnit returns the typed SIMD unit at an index. The compute unit stores
// its subcomponents as interfaces for checkpointable construction orders.
func (cu *ComputeUnit) simdUnit(index int) *SIMDUnit {
	u, ok := cu.SIMDUnit[index].(*SIMDUnit)
	if !ok {
		panic("cu: SIMD slot does not hold a SIMD unit")
	}

	return u
}

// Run executes three pipeline stages that are controlled by the SIMDUnit
func (u *SIMDUnit) Run() bool {
	if u.scoreboardEnabled {
		madeProgress := u.runPipelined()
		return u.cu.finishMatrixCore(u.index) || madeProgress
	}
	return u.runExecStage()
}

func (u *SIMDUnit) runPipelined() bool {
	if len(u.state().Slots) == 0 {
		return false
	}

	madeProgress := false
	remaining := make([]SIMDSlotState, 0, len(u.state().Slots))

	for _, slot := range u.state().Slots {
		slot.Cycles--
		madeProgress = true
		wave := u.cu.wave(slot.WF)

		lastCycle := u.issueOverlap && slot.Cycles == 1
		if !slot.Released && (slot.Cycles <= 0 || lastCycle) {
			// The result is usable from here on, so the wavefront can issue
			// its next instruction while this one finishes its last cycle.
			u.alu.Run(wave.emulation())
			u.cu.UpdatePCAndSetReady(wave)
			slot.Released = true
		}

		if slot.Cycles <= 0 {
			u.logPipelineTaskEnd(slot.Task)
			// An MFMA completes when the matrix core finishes it.
			if !u.cu.holdsMatrixInstruction(u.index, slot.Inst) {
				u.cu.completeInstruction(wave, slot.Inst)
			}
		} else {
			remaining = append(remaining, slot)
		}
	}

	u.state().Slots = remaining
	return madeProgress
}

func (u *SIMDUnit) runExecStage() bool {
	if u.state().Exec == 0 {
		return false
	}

	u.state().Cycles--
	if u.state().Cycles > 0 {
		return true
	}

	u.alu.Run(u.cu.wave(u.state().Exec).emulation())
	u.cu.UpdatePCAndSetReady(u.cu.wave(u.state().Exec))

	u.logPipelineTaskEnd(u.state().Task)
	u.cu.completeInstruction(u.cu.wave(u.state().Exec), u.cu.wave(u.state().Exec).InstID())

	u.state().Exec = 0
	return true
}

// logPipelineTaskStart starts the per-SIMD pipeline task for the given
// instruction and returns the task ID (v4 used the string ID
// inst+"_simd_exec").
//
// The task keeps the SIMD's owner name and What label for trace identity.
// SIMD views are not registered simulation entities. The sample reporter uses
// one simulation observer to route completed pipeline tasks by their SIMD name
// to per-SIMD BusyTimeTracers; it does not subscribe on the SIMD view itself.
// The parent instruction task belongs to the CU component.
func (u *SIMDUnit) logPipelineTaskStart(inst uint64) uint64 {
	taskID := u.cu.comp.TaskTracker().StartTask(u, tasks.StartInfo{
		ParentID: u.cu.comp.State.InstTasks[inst],
		Kind:     "pipeline",
		What:     u.Name() + "." + u.cu.execUnitToString(u.cu.instruction(inst).ExeUnit),
	})

	return taskID
}

func (u *SIMDUnit) logPipelineTaskEnd(taskID uint64) {
	u.cu.comp.TaskTracker().EndTask(taskID)
}

// Name names the unit
func (u *SIMDUnit) Name() string {
	return u.name
}

// CurrentTime returns the current time of the compute unit the SIMD unit
// belongs to. It makes the SIMD unit a tracing domain.
func (u *SIMDUnit) CurrentTime() timing.VTimeInPicoSec {
	return u.cu.comp.CurrentTime()
}

func (u *SIMDUnit) TaskTracker() *tasks.Tracker { return u.cu.comp.TaskTracker() }

func (u *SIMDUnit) state() *SIMDState { return &u.cu.comp.State.SIMDs[u.index] }

// ldsIssueBlocked reports whether an LDS instruction on this SIMD must wait
// for a preceding VOPD result writeback burst.
func (u *SIMDUnit) ldsIssueBlocked(now uint64) bool {
	return now < u.state().VOPDLDSNotBefore
}

// ldsIssueReadyCycle returns the earliest cycle at which an LDS instruction
// may issue on this SIMD due to the VOPD writeback holdoff.
func (u *SIMDUnit) ldsIssueReadyCycle(now uint64) uint64 {
	if st := u.state(); st.VOPDLDSNotBefore > now {
		return st.VOPDLDSNotBefore
	}
	return now
}
