package cu

import (
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/emu"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

// branchPipelineCycles is the number of cycles from issuing a branch to its
// write stage.
const branchPipelineCycles = 3

// rdna35BranchRedirectCycles is the pre-issue bubble after a taken branch
// whose target is already buffered. WavefrontStateTracker samples at the start
// of each tick before BranchUnit writes, so 6 cycles from the branch write edge
// yields 5 fetch_wait cycles, matching hardware's ~5.0 SQ_WAIT_IFETCH cycles
// per steady-state loop iteration.
const rdna35BranchRedirectCycles = 7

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

// Run executes three pipeline stages that are controlled by the BranchUnit.
func (u *BranchUnit) Run() bool {
	madeProgress := false
	madeProgress = u.runWriteStage() || madeProgress
	madeProgress = u.runExecStage() || madeProgress
	madeProgress = u.runReadStage() || madeProgress
	return madeProgress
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
		if u.cu.comp.Spec.ArchitectureType == arch.RDNA35 ||
			u.cu.comp.Spec.InstBlockByteSize > 0 {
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
			wave.execution().BranchRedirectNotBefore = u.cu.comp.Spec.Freq.NCyclesLater(
				rdna35BranchRedirectCycles, u.cu.CurrentTime())
			wave.execution().FetchWaitNotBefore = u.cu.comp.Spec.Freq.NCyclesLater(
				rdna35BranchRedirectCycles-1, u.cu.CurrentTime())
			if !u.cu.frontBufferHasAddr(wave, wave.PC()) {
				// Serial L0 front-buffer tag lookup precedes the L1I fetch
				// after a taken-branch redirect miss.
				wave.execution().BlockFetchNotBefore = u.cu.comp.Spec.Freq.NCyclesLater(
					frontBufferHitCycles, u.cu.CurrentTime())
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
	wave.execution().BranchRedirectNotBefore = u.cu.comp.Spec.Freq.NCyclesLater(
		rdna35BranchRedirectCycles, u.cu.CurrentTime())
	wave.execution().FetchWaitNotBefore = u.cu.comp.Spec.Freq.NCyclesLater(
		rdna35BranchRedirectCycles-1, u.cu.CurrentTime())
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
