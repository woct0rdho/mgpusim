package cu

import (
	"testing"

	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

func TestRDNA35BranchTargetRetainedInBuffer(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.InstBlockByteSize = 64

	wave := newTestWave()
	registerTestWave(cu, wave)
	wave.execution().InstBuffer = make([]byte, 256)
	wave.execution().InstBufferStartPC = 0x100
	wave.SetPC(0x13c)

	inst := testInst(testIDs.NewID(), insts.NewInst())
	inst.Inst.FormatType = insts.SOPP
	inst.Inst.ByteSize = 4
	wave.setTestInst(inst)

	bu := NewBranchUnit(cu, nil)
	if !bu.keepBufferedBranchTarget(wave) {
		t.Fatal("the branch target was not retained")
	}
	if wave.PC() != 0x140 {
		t.Fatalf("PC = %#x, want the target 0x140", wave.PC())
	}
	state := wave.execution()
	end := state.InstBufferStartPC + uint64(len(state.InstBuffer))
	if wave.PC() < state.InstBufferStartPC || wave.PC()+4 > end {
		t.Fatalf("target %#x is outside the retained buffer [%#x,%#x)",
			wave.PC(), state.InstBufferStartPC, end)
	}
	if wave.execution().BranchRedirectNotBefore == 0 {
		t.Fatal("no branch redirect bubble was charged")
	}
}
