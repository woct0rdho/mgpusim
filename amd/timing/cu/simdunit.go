package cu

import (
	"github.com/sarchlab/akita/v5/hooking"
	"github.com/sarchlab/akita/v5/timing"
	"github.com/sarchlab/akita/v5/tracing"
	"github.com/sarchlab/mgpusim/v5/amd/emu"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

// simdPipelineSlot represents one in-flight wavefront in the SIMD pipeline.
type simdPipelineSlot struct {
	wf        *wavefront.Wavefront
	cycleLeft int
	taskID    uint64
}

// A SIMDUnit performs branch operations
type SIMDUnit struct {
	hooking.HookableBase

	cu *ComputeUnit

	name string

	alu emu.ALU

	pipelineSlots    []*simdPipelineSlot
	pipelineCapacity int

	isIdle bool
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
	u.pipelineCapacity = cu.comp.Spec().Timing.VALU.PipelineCapacity
	u.pipelineSlots = make([]*simdPipelineSlot, 0, u.pipelineCapacity)

	return u
}

// CanAcceptWave checks if the buffer of the read stage is occupied or not
func (u *SIMDUnit) CanAcceptWave() bool {
	return len(u.pipelineSlots) < u.pipelineCapacity
}

// IsIdle checks if the buffer of the read stage is occupied or not
func (u *SIMDUnit) IsIdle() bool {
	u.isIdle = len(u.pipelineSlots) == 0
	return u.isIdle
}

// AcceptWave moves one wavefront into the read buffer of the branch unit
func (u *SIMDUnit) AcceptWave(wave *wavefront.Wavefront) {
	spec := u.cu.comp.Spec()
	cycleLeft := valuExecLatency(spec.Timing.VALU, spec.WavefrontSize, wave.Inst())
	cycleLeft += u.additionalSameSIMDWMMAExecLatency(wave)
	cycleLeft += additionalPostDepCtrLoadConsumerExecAdjustment(wave, wave.Inst())
	if cycleLeft < 1 {
		cycleLeft = 1
	}

	slot := &simdPipelineSlot{
		wf:        wave,
		cycleLeft: cycleLeft,
	}
	u.pipelineSlots = append(u.pipelineSlots, slot)
	slot.taskID = u.logPipelineTaskStart(wave.DynamicInst())
}

func (u *SIMDUnit) additionalSameSIMDWMMAExecLatency(wf *wavefront.Wavefront) int {
	if wf == nil || !isWMMAInst(wf.Inst()) || u.cu == nil {
		return 0
	}

	peerLatency := u.cu.comp.Spec().Timing.VALU.WMMAPeerLoadLatency
	if peerLatency <= 0 {
		return 0
	}

	if wf.SIMDID < 0 || wf.SIMDID >= len(u.cu.WfPools) {
		return 0
	}

	for _, other := range u.cu.WfPools[wf.SIMDID].wfs {
		if other == wf || other.State == wavefront.WfCompleted {
			continue
		}

		if isGlobalLoadB128Inst(other.Inst()) ||
			(other.InstToIssue != nil && isGlobalLoadB128Inst(other.InstToIssue.Inst)) ||
			(other.OutstandingVectorMemAccess > 0 && isGlobalLoadB128Inst(other.Inst())) {
			return peerLatency
		}
	}

	return 0
}

func divideRoundUp(n, d int) int {
	if d <= 0 {
		return 0
	}

	return (n + d - 1) / d
}

// Run executes three pipeline stages that are controlled by the SIMDUnit
func (u *SIMDUnit) Run() bool {
	return u.runPipelined()
}

func (u *SIMDUnit) runPipelined() bool {
	if len(u.pipelineSlots) == 0 {
		return false
	}

	madeProgress := false
	remaining := make([]*simdPipelineSlot, 0, len(u.pipelineSlots))

	for _, slot := range u.pipelineSlots {
		slot.cycleLeft--
		madeProgress = true

		if slot.cycleLeft <= 0 {
			u.alu.Run(slot.wf)
			u.cu.UpdatePCAndSetReady(slot.wf)

			u.logPipelineTaskEnd(slot.taskID)
			u.cu.logInstTask(slot.wf, slot.wf.DynamicInst(), true)
		} else {
			remaining = append(remaining, slot)
		}
	}

	u.pipelineSlots = remaining
	return madeProgress
}

// Flush flushes
func (u *SIMDUnit) Flush() {
	// End the per-SIMD "pipeline" tasks of the instructions dropped from the
	// pipeline, so they do not leak as started-never-ended. (The instructions'
	// parent "inst" tasks are ended by ComputeUnit.endInflightTracingTasks.)
	for _, slot := range u.pipelineSlots {
		tracing.EndTaskOnReset(u, slot.taskID)
	}

	u.pipelineSlots = u.pipelineSlots[:0]
}

// logPipelineTaskStart starts the per-SIMD pipeline task for the given
// instruction and returns the task ID (v4 used the string ID
// inst.ID+"_simd_exec").
//
// The task is emitted on the SIMD unit itself (domain u), not on cu.comp, on
// purpose: report.go attaches a per-SIMD BusyTimeTracer to each SIMD unit
// filtered to Kind=="pipeline" to measure per-SIMD busy time, which requires
// the task to live on that unit's own tracing domain. Its parent ("inst")
// lives on cu.comp; that cross-domain parent link still resolves because the
// vis DBTracer is the same instance on both domains. Do not move this to
// cu.comp — it would collapse the per-SIMD busy-time metric.
func (u *SIMDUnit) logPipelineTaskStart(inst *wavefront.Inst) uint64 {
	taskID := timing.GetIDGenerator().Generate()

	tracing.StartTask(u, tracing.TaskStart{
		ID:       taskID,
		ParentID: inst.ID,
		Kind:     "pipeline",
		What:     u.Name() + "." + u.cu.execUnitToString(inst.ExeUnit),
	})

	return taskID
}

func (u *SIMDUnit) logPipelineTaskEnd(taskID uint64) {
	tracing.EndTask(u, tracing.TaskEnd{ID: taskID})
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
