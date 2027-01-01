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

func TestRDNA35BranchTargetRestoresPreviousLine(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.InstBlockByteSize = 0
	cu.comp.Spec.InstFetchByteSize = 128

	wave := newTestWave()
	registerTestWave(cu, wave)
	state := wave.execution()
	state.InstBufferStartPC = 0x180
	state.InstBuffer = make([]byte, 128)
	state.PrevInstBufferStartPC = 0x100
	state.PrevInstBuffer = make([]byte, 128)
	wave.SetPC(0x10c)

	inst := testInst(testIDs.NewID(), insts.NewInst())
	inst.Inst.FormatType = insts.SOPP
	inst.Inst.ByteSize = 4
	wave.setTestInst(inst)

	bu := NewBranchUnit(cu, nil)
	if !bu.keepBufferedBranchTarget(wave) {
		t.Fatal("the branch target in the previous line was not retained")
	}
	if wave.PC() != 0x110 {
		t.Fatalf("PC = %#x, want the target 0x110", wave.PC())
	}
	if state.InstBufferStartPC != 0x100 || len(state.InstBuffer) != 256 {
		t.Fatalf("restored buffer = [%#x,%#x), want [0x100,0x200)",
			state.InstBufferStartPC,
			state.InstBufferStartPC+uint64(len(state.InstBuffer)))
	}
	if len(state.PrevInstBuffer) != 0 {
		t.Fatal("the previous-line copy was not consumed")
	}
}

func TestRDNA35BranchTargetRestoresThreeLineLoop(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.InstBlockByteSize = 0
	cu.comp.Spec.InstFetchByteSize = 128

	wave := newTestWave()
	registerTestWave(cu, wave)
	state := wave.execution()
	state.InstBufferStartPC = 0x100
	state.InstBuffer = make([]byte, 512)

	wave.SetPC(0x290)
	cu.removeStaleInstBuffer(wave)
	if state.PrevInstBufferStartPC != 0x100 || len(state.PrevInstBuffer) != 384 {
		t.Fatalf("PrevInstBuffer = [%#x,%#x), want [0x100,0x280)",
			state.PrevInstBufferStartPC,
			state.PrevInstBufferStartPC+uint64(len(state.PrevInstBuffer)))
	}

	wave.SetPC(0x11c)
	inst := testInst(testIDs.NewID(), insts.NewInst())
	inst.Inst.FormatType = insts.SOPP
	inst.Inst.ByteSize = 4
	wave.setTestInst(inst)

	bu := NewBranchUnit(cu, nil)
	if !bu.keepBufferedBranchTarget(wave) {
		t.Fatal("three-line backward branch target was not retained")
	}
	if state.InstBufferStartPC != 0x100 || len(state.InstBuffer) != 512 {
		t.Fatalf("restored buffer = [%#x,%#x), want [0x100,0x300)",
			state.InstBufferStartPC,
			state.InstBufferStartPC+uint64(len(state.InstBuffer)))
	}
}

func TestRDNA35BranchRedirectPortSerializes(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.Freq = 1
	wave := newTestWave()
	registerTestWave(cu, wave)
	wave.execution().SIMDID = 0
	bu := NewBranchUnit(cu, nil)
	if extra := bu.reserveRedirectPort(wave); extra != 0 {
		t.Fatalf("first redirect delay = %d, want 0", extra)
	}
	if extra := bu.reserveRedirectPort(wave); extra != rdna35BranchRedirectPortCycles {
		t.Fatalf("second redirect delay = %d, want %d", extra,
			rdna35BranchRedirectPortCycles)
	}
}
