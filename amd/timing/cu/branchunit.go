package cu

import (
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/emu"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

// A BranchUnit performs branch operations
type BranchUnit struct {
	cu *ComputeUnit

	alu emu.ALU

	toRead  *wavefront.Wavefront
	toExec  *wavefront.Wavefront
	toWrite *wavefront.Wavefront

	isIdle bool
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
	return u.toRead == nil
}

// IsIdle checks idleness
func (u *BranchUnit) IsIdle() bool {
	u.isIdle = (u.toRead == nil) && (u.toWrite == nil) && (u.toExec == nil)
	return u.isIdle
}

// AcceptWave moves one wavefront into the read buffer of the branch unit
func (u *BranchUnit) AcceptWave(
	wave *wavefront.Wavefront,
) {
	u.toRead = wave
}

// Run executes three pipeline stages that are controlled by the BranchUnit
func (u *BranchUnit) Run() bool {
	madeProgress := false
	madeProgress = u.runWriteStage() || madeProgress
	madeProgress = u.runExecStage() || madeProgress
	madeProgress = u.runReadStage() || madeProgress
	return madeProgress
}

func (u *BranchUnit) runReadStage() bool {
	if u.toRead == nil {
		return false
	}

	if u.toExec == nil {
		u.toExec = u.toRead
		u.toRead = nil

		return true
	}
	return false
}

func (u *BranchUnit) runExecStage() bool {
	if u.toExec == nil {
		return false
	}

	if u.toWrite == nil {
		u.alu.Run(u.toExec)
		if u.hasRDNA35FastWriteback() {
			u.completeWrite(u.toExec)
			u.toExec = nil
			return true
		}

		u.toWrite = u.toExec
		u.toExec = nil
		return true
	}
	return false
}

func (u *BranchUnit) runWriteStage() bool {
	if u.toWrite == nil {
		return false
	}

	u.completeWrite(u.toWrite)
	u.toWrite = nil
	u.isIdle = false
	return true
}

func (u *BranchUnit) hasRDNA35FastWriteback() bool {
	return u.cu != nil && u.cu.comp.Spec().ArchitectureType == arch.RDNA35
}

func (u *BranchUnit) completeWrite(wf *wavefront.Wavefront) {
	if wf == nil {
		return
	}

	u.cu.logInstTask(wf, wf.DynamicInst(), true)

	wf.State = wavefront.WfReady
	wf.SetPC(wf.PC() + uint64(wf.Inst().ByteSize))
	if len(wf.InstBuffer) > 0 {
		bufferEnd := wf.InstBufferStartPC + uint64(len(wf.InstBuffer))
		if wf.PC() < wf.InstBufferStartPC || wf.PC() >= bufferEnd {
			wf.InstBuffer = nil
			wf.InstBufferStartPC = wf.PC() & 0xffffffffffffffc0
		} else {
			u.cu.removeStaleInstBuffer(wf)
		}
	}
}

// Flush clear the unit
func (u *BranchUnit) Flush() {
	u.toRead = nil
	u.toWrite = nil
	u.toExec = nil
}
