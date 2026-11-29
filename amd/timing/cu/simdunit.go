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
		// RDNA3.5 issues one VALU instruction per SIMD per cycle, with fast
		// VALU taking one cycle and VOPD or slow VALU taking two. The
		// four-cycle value is the dependency latency used by the GCN3 model,
		// not the independent-instruction throughput.
		cycleLeft = 1
		if wave.Inst().ExeUnit == insts.ExeUnitVALU {
			cycleLeft = valuIssueCycles(wave.Inst())
		}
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

	if u.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
		wave.Inst().ExeUnit == insts.ExeUnitVALU && !isWMMAInst(wave.Inst()) {
		u.chargeVALU(u.currentCycle())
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

// canAcceptWMMA reports whether the SIMD's WMMA pipe has room for another
// instruction at the given cycle.
func (u *SIMDUnit) canAcceptWMMA(now uint64) bool {
	u.pruneWMMACompletions(now)
	return len(u.state().WMMACompletions) < wmmaPipeDepth
}

// reserveWMMA admits a WMMA from a wave to the pipe and returns the cycle at
// which its result becomes available. The pipe is a FIFO. One wave's stream
// sees the pipe latency; interleaving several waves reaches the initiation
// interval, one cycle shorter on average. That models both the single-wave
// latency measured by ATT and the four-wave throughput.
func (u *SIMDUnit) reserveWMMA(now uint64, wave waveHandle) (uint64, bool) {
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

	multiWave := false
	for _, owner := range u.state().WMMAWaves {
		if owner != wave {
			multiWave = true
			break
		}
	}

	interval := uint64(wmmaPipeInterval)
	if multiWave {
		if u.state().WMMAPipeSequence%3 == 0 {
			interval++
		}
	} else {
		interval = wmmaSingleWaveInterval
	}
	u.state().WMMAPipeSequence++

	completion := base + interval
	u.state().WMMACompletions = append(completions, completion)
	u.state().WMMAWaves = append(u.state().WMMAWaves, wave)
	u.state().WMMAPipeReady = completion

	return completion, true
}

// chargeVALU adds the issue cost of a non-WMMA VALU instruction to the shared
// SIMD pipe. Every VALU instruction charges one and a half cycles, kept in
// quarter-cycle units. Every WMMA in flight slips by the whole-cycle part of
// the charge, so interleaved VALU work extends the WMMA stream by the observed
// marginal cost. When the pipe is idle the charge is absorbed by the idle
// interval.
func (u *SIMDUnit) chargeVALU(now uint64) {
	u.pruneWMMACompletions(now)

	completions := u.state().WMMACompletions
	if len(completions) == 0 && u.state().WMMAPipeReady <= now {
		u.state().WMMAPipeDebt = 0
		return
	}

	units := 6

	debt := u.state().WMMAPipeDebt + units
	cycles := uint64(debt / 4)
	debt %= 4

	if cycles > 0 {
		for i := range completions {
			completions[i] += cycles
		}
		if u.state().WMMAPipeReady > now {
			u.state().WMMAPipeReady += cycles
		}
	}

	u.state().WMMAPipeDebt = debt
}

func (u *SIMDUnit) pruneWMMACompletions(now uint64) {
	completions := u.state().WMMACompletions
	n := 0
	for n < len(completions) && completions[n] <= now {
		n++
	}

	if n > 0 {
		u.state().WMMACompletions = completions[n:]
		u.state().WMMAWaves = u.state().WMMAWaves[n:]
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
