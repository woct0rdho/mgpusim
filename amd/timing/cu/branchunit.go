package cu

import (
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/emu"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

// branchPipelineCycles is the number of cycles from issuing a branch to its
// write stage on GCN3/CDNA.
const branchPipelineCycles = 3

// rdna35BranchRedirectCycles is the pre-issue bubble after a taken branch
// executes its 1-cycle issue/eval stage on RDNA 3.5 (1 active cycle + 9
// redirect cycles = 10 cycles from branch issue to target issue, matching ATT
// dur=1 and 11-cycle branch-to-target spacing).
const rdna35BranchRedirectCycles = 9

// rdna35BranchResolveCycles is the Stage-1 branch target resolution stage on
// RDNA 3.5 before fetch wait begins (2 cycles: ticks t+2 and t+3 after branch
// issue at t and execution at t+1).
const rdna35BranchResolveCycles = 3

// rdna35BranchFetchWaitCycles is the end of the 5-cycle fetch-wait portion of
// a buffered taken-branch redirect on RDNA 3.5 (ticks t+4..t+8 after the
// 2-cycle Stage-1 resolution stage).
const rdna35BranchFetchWaitCycles = 8

// rdna35NotTakenBranchResolveCycles is the Stage-1 resolution bubble after a
// 1-cycle not-taken branch on RDNA 3.5 (1 active + 2 wait = 3 cycles total,
// matching branch_nottaken=45 and ATT dur=1).
const rdna35NotTakenBranchResolveCycles = 2

// rdna35BranchRedirectPortCycles is the measured shared per-SIMD front-buffer
// redirect port occupancy. Concurrent taken branches serialize at this port:
// four co-resident waves in barrier_mffff raise SQ_WAIT_IFETCH from 5.0 to
// 7.80 cycles/wave, while one wave/SIMD stays at 5.0.
const rdna35BranchRedirectPortCycles = 3

func (u *BranchUnit) reserveRedirectPort(wave *Wavefront) int {
	if u.cu.comp.Spec.ArchitectureType != arch.RDNA35 {
		return 0
	}
	simd := wave.execution().SIMDID
	st := &u.cu.comp.State.Scheduler
	for len(st.RedirectFreeUntil) <= simd {
		st.RedirectFreeUntil = append(st.RedirectFreeUntil, 0)
	}
	now := u.cu.comp.Spec.Freq.Cycle(u.cu.CurrentTime())
	start := now
	if st.RedirectFreeUntil[simd] > start {
		start = st.RedirectFreeUntil[simd]
	}
	st.RedirectFreeUntil[simd] = start + rdna35BranchRedirectPortCycles
	return int(start - now)
}

// A BranchUnit performs branch operations
type BranchUnit struct {
	cu *ComputeUnit

	index int

	alu emu.ALU
}

// NewBranchUnit creates a new branch unit, injecting the dependency of
// the compute unit.
func NewBranchUnit(
	cu *ComputeUnit,
	alu emu.ALU,
) *BranchUnit {
	u := new(BranchUnit)
	u.cu = cu
	u.alu = alu
	return u
}

// CanAcceptWave checks if the buffer of the read stage is occupied or not
func (u *BranchUnit) CanAcceptWave() bool {
	return u.state().Read == 0
}

// IsIdle checks idleness
func (u *BranchUnit) IsIdle() bool {
	u.state().Idle = (u.state().Read == 0) && (u.state().Write == 0) && (u.state().Exec == 0)
	return u.state().Idle
}

// AcceptWave moves one wavefront into the read buffer of the branch unit
func (u *BranchUnit) AcceptWave(
	wave *Wavefront,
) {
	u.state().Read = u.cu.useWave(wave)
}

// Run executes branch stages. On RDNA 3.5 a branch executes in 1 active cycle
// (matching ATT dur=1) followed by its Stage-1 resolution or redirect bubble;
// GCN3/CDNA use the 3-stage Read/Exec/Write pipeline.
func (u *BranchUnit) Run() bool {
	if u.cu.comp.Spec.ArchitectureType == arch.RDNA35 {
		return u.runFastRDNA35()
	}
	madeProgress := false
	madeProgress = u.runWriteStage() || madeProgress
	madeProgress = u.runExecStage() || madeProgress
	madeProgress = u.runReadStage() || madeProgress
	return madeProgress
}

func (u *BranchUnit) runFastRDNA35() bool {
	if u.state().Read == 0 {
		return false
	}
	wave := u.cu.wave(u.state().Read)
	u.state().Read = 0
	u.executeBranch(wave)
	u.completeBranch(wave)
	u.state().Idle = false
	return true
}

func (u *BranchUnit) executeBranch(wf *Wavefront) {
	operation := wf.emulation()
	if inst := operation.Inst(); inst != nil && inst.InstName == "s_swappc_b64" {
		operation.SetPC(operation.PC() + uint64(operation.Inst().ByteSize))
	}
	u.alu.Run(operation)
	u.state().BranchTaken = operation.pcWritten
	u.cu.comp.State.BranchTaken = operation.pcWritten
}

func (u *BranchUnit) runReadStage() bool {
	if u.state().Read == 0 {
		return false
	}

	if u.state().Exec == 0 {
		u.state().Exec = u.state().Read
		u.state().Read = 0

		return true
	}
	return false
}

func (u *BranchUnit) runExecStage() bool {
	if u.state().Exec == 0 {
		return false
	}

	if u.state().Write == 0 {
		u.executeBranch(u.cu.wave(u.state().Exec))
		u.state().Write = u.state().Exec
		u.state().Exec = 0
		return true
	}
	return false
}

func (u *BranchUnit) runWriteStage() bool {
	if u.state().Write == 0 {
		return false
	}

	wave := u.cu.wave(u.state().Write)
	u.completeBranch(wave)
	u.state().Write = 0
	u.state().Idle = false
	return true
}

func (u *BranchUnit) completeBranch(wave *Wavefront) {
	u.cu.completeInstruction(wave, wave.InstID())

	taken := u.state().BranchTaken
	u.state().BranchTaken = false
	if !taken {
		// RDNA 3.5 falls through without dropping the fetch window. The
		// line-fetch path keeps the same behavior as block fetch.
		if u.cu.comp.Spec.ArchitectureType == arch.RDNA35 {
			u.setReadyAtNextPC(wave)
			wave.state().BranchResolveNotBefore = 0
			wave.execution().FetchWaitNotBefore = 0
			wave.execution().BranchRedirectNotBefore = u.cu.comp.Spec.Freq.NCyclesLater(
				rdna35NotTakenBranchResolveCycles, u.cu.CurrentTime())
			u.cu.comp.TickAt(wave.execution().BranchRedirectNotBefore)
		} else if u.cu.comp.Spec.InstBlockByteSize > 0 {
			u.setReadyAtNextPC(wave)
		} else {
			wave.execution().InstBuffer = nil
			u.setReadyAtNextPC(wave)
			u.cu.redirectFetch(wave)
		}
	} else if u.keepBufferedBranchTarget(wave) {
		// The target is already in the wave's instruction buffer. Keep the
		// buffer and charge only the redirect bubble; do not request the line
		// again from the instruction cache.
	} else {
		// The buffered lines are not on the taken path; drop them before the
		// PC update walks the buffer.
		wave.execution().InstBuffer = nil
		u.setReadyAtNextPC(wave)
		u.cu.redirectFetch(wave)
		if u.cu.comp.Spec.ArchitectureType == arch.RDNA35 {
			extra := u.reserveRedirectPort(wave)
			wave.state().BranchResolveNotBefore = u.cu.comp.Spec.Freq.NCyclesLater(
				rdna35BranchResolveCycles, u.cu.CurrentTime())
			wave.execution().BranchRedirectNotBefore = u.cu.comp.Spec.Freq.NCyclesLater(
				rdna35BranchRedirectCycles+extra, u.cu.CurrentTime())
			wave.execution().FetchWaitNotBefore = u.cu.comp.Spec.Freq.NCyclesLater(
				rdna35BranchFetchWaitCycles+extra, u.cu.CurrentTime())
			if !u.cu.frontBufferHasAddr(wave, wave.PC()) {
				// Serial L0 front-buffer tag lookup precedes the L1I fetch
				// after branch target resolution (2 cycles) on a redirect miss.
				wave.execution().BlockFetchNotBefore = u.cu.comp.Spec.Freq.NCyclesLater(
					rdna35NotTakenBranchResolveCycles+frontBufferHitCycles,
					u.cu.CurrentTime())
				u.cu.comp.TickAt(wave.execution().BlockFetchNotBefore)
			}
			u.cu.comp.TickAt(wave.execution().BranchRedirectNotBefore)
		}
		u.delayIndirectTarget(wave)
	}
}

// delayIndirectTarget holds the first block request of the fetch stream that
// an indirect jump starts for Spec.IndirectJumpFetchCycles.
func (u *BranchUnit) delayIndirectTarget(wave *Wavefront) {
	n := u.cu.comp.Spec.IndirectJumpFetchCycles
	if n == 0 || !isIndirectJump(wave.Inst()) {
		return
	}
	at := u.cu.comp.Spec.Freq.NCyclesLater(n, u.cu.CurrentTime())
	wave.execution().BlockFetchNotBefore = at
	u.cu.comp.TickAt(at)
}

// keepBufferedBranchTarget handles a taken branch whose target is already in
// the wavefront's instruction buffer. It advances the PC to the target, keeps
// the buffered lines, and charges the RDNA3.5 branch-redirect bubble. It
// reports whether the target was retained.
func (u *BranchUnit) keepBufferedBranchTarget(wave *Wavefront) bool {
	if u.cu.comp.Spec.ArchitectureType != arch.RDNA35 {
		return false
	}

	inst := wave.Inst()
	if inst == nil {
		return false
	}

	target := wave.PC()
	if !inst.AssignsPC() {
		target += uint64(inst.ByteSize)
	}

	state := wave.execution()
	if !instTargetInBuffer(state, target) {
		if !restorePrevInstBuffer(state, target) {
			return false
		}
	}

	wave.SetPC(target)
	wave.execution().State = wavefront.WfReady
	extra := u.reserveRedirectPort(wave)
	wave.state().BranchResolveNotBefore = u.cu.comp.Spec.Freq.NCyclesLater(
		rdna35BranchResolveCycles, u.cu.CurrentTime())
	wave.execution().BranchRedirectNotBefore = u.cu.comp.Spec.Freq.NCyclesLater(
		rdna35BranchRedirectCycles+extra, u.cu.CurrentTime())
	wave.execution().FetchWaitNotBefore = u.cu.comp.Spec.Freq.NCyclesLater(
		rdna35BranchFetchWaitCycles+extra, u.cu.CurrentTime())
	u.cu.comp.TickAt(wave.execution().BranchRedirectNotBefore)
	u.cu.removeStaleInstBuffer(wave)

	return true
}

func instTargetInBuffer(state *wavefront.ExecutionState, target uint64) bool {
	start := state.InstBufferStartPC
	end := start + uint64(len(state.InstBuffer))

	return target >= start && target+4 <= end
}

// restorePrevInstBuffer puts the most recently dropped line back in front of
// the current buffer when the branch target is there. The two lines are
// contiguous by construction, so the restored buffer is a valid fetch window.
func restorePrevInstBuffer(state *wavefront.ExecutionState, target uint64) bool {
	if len(state.PrevInstBuffer) == 0 {
		return false
	}

	start := state.PrevInstBufferStartPC
	end := start + uint64(len(state.PrevInstBuffer))
	if target < start || target+4 > end {
		return false
	}

	restored := make([]byte, 0, len(state.PrevInstBuffer)+len(state.InstBuffer))
	restored = append(restored, state.PrevInstBuffer...)
	restored = append(restored, state.InstBuffer...)
	state.InstBuffer = restored
	state.InstBufferStartPC = start
	state.PrevInstBuffer = nil
	state.PrevInstBufferStartPC = 0

	return true
}

// setReadyAtNextPC readies the wavefront at the address it continues from.
func (u *BranchUnit) setReadyAtNextPC(wave *Wavefront) {
	if wave.Inst().AssignsPC() {
		// The PC already holds the address to continue at. A PC-relative
		// branch leaves it one instruction short of that address.
		wave.execution().State = wavefront.WfReady
		return
	}

	u.cu.UpdatePCAndSetReady(wave)
}

func (u *BranchUnit) state() *StageState {
	if u.index == 0 {
		return &u.cu.comp.State.Branch
	}
	for len(u.cu.comp.State.BranchUnits) <= u.index {
		u.cu.comp.State.BranchUnits = append(u.cu.comp.State.BranchUnits, StageState{})
	}
	return &u.cu.comp.State.BranchUnits[u.index]
}
