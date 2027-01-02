package cu

import (
	"encoding/binary"
	"testing"

	"github.com/sarchlab/akita/v5/mem/memprotocol"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

func TestRDNA35AttnWMMAAndBankConflicts(t *testing.T) {
	d := insts.NewDisassembler()
	d.SetArchitecture(arch.RDNA35)

	// v_wmma_f32_16x16x16_bf16 v[152:159], v[128:135], v[64:71], 0
	buf := make([]byte, 8)
	binary.LittleEndian.PutUint32(buf[0:4], 0xCC414098)
	binary.LittleEndian.PutUint32(buf[4:8], 0x1A028180)
	inst, err := d.Decode(buf)
	if err != nil {
		t.Fatalf("decode failed: %v", err)
	}
	if !isWMMAInst(inst) {
		t.Fatalf("isWMMAInst(%s) = false, want true", inst.InstName)
	}
	// A=v128 (bank 0), B=v64 (bank 0, B!=A), C=0 (inline constant) => 1 bank conflict.
	if got := wmmaOperandBankConflicts(inst); got != 1 {
		t.Fatalf("wmmaOperandBankConflicts(v128, v64, 0) = %d, want 1", got)
	}
	// A=v128 (bank 0), B=v65 (bank 1), C=0 => 0 conflicts.
	inst.Src1 = insts.NewVRegOperand(65, 65, 8)
	if got := wmmaOperandBankConflicts(inst); got != 0 {
		t.Fatalf("wmmaOperandBankConflicts(v128, v65, 0) = %d, want 0", got)
	}
	// A=v128, B=v128 (A==B broadcast), C=0 => 0 conflicts.
	inst.Src1 = insts.NewVRegOperand(128, 128, 8)
	if got := wmmaOperandBankConflicts(inst); got != 0 {
		t.Fatalf("wmmaOperandBankConflicts(v128, v128, 0) = %d, want 0", got)
	}
}

func TestRDNA35AttnReadlaneAndGlobalStoreD16HiB16(t *testing.T) {
	d := insts.NewDisassembler()
	d.SetArchitecture(arch.RDNA35)

	// v_readlane_b32 s35, v218, 7 => writes SGPR, arms VA_SDST.
	rlBuf := make([]byte, 8)
	binary.LittleEndian.PutUint32(rlBuf[0:4], 0xD7600023)
	binary.LittleEndian.PutUint32(rlBuf[4:8], 0x02010FDA)
	rl, err := d.Decode(rlBuf)
	if err != nil {
		t.Fatalf("decode v_readlane_b32 failed: %v", err)
	}
	if !instWritesNonVCCSDst(rl) {
		t.Fatal("v_readlane_b32 should arm VA_SDST (instWritesNonVCCSDst == true)")
	}

	// global_store_d16_hi_b16 v[65:66], v48, off
	stBuf := make([]byte, 8)
	binary.LittleEndian.PutUint32(stBuf[0:4], 0xDC960000)
	binary.LittleEndian.PutUint32(stBuf[4:8], 0x007C3041)
	st, err := d.Decode(stBuf)
	if err != nil {
		t.Fatalf("decode global_store_d16_hi_b16 failed: %v", err)
	}
	if !isFLATStore(st) || isFLATLoad(st) {
		t.Fatalf("store classification wrong: isStore=%v isLoad=%v", isFLATStore(st), isFLATLoad(st))
	}
	if got := rdna35VMemStoreByteSize(st); got != 2 {
		t.Fatalf("rdna35VMemStoreByteSize = %d, want 2", got)
	}

	// Verify defaultCoalescer extracts high 16 bits into a 2-byte dirty write.
	wf := newTestWave()
	regAccessor := newMockRegFileAccessor()
	setTestAccessor(wf, regAccessor)
	wf.setTestInst(testInst(testIDs.NewID(), st))
	wf.SetEXEC(0x1)
	regAccessor.setRegValue(insts.VReg(65), 2, 0, wf.execution().VRegOffset,
		insts.Uint64ToBytes(0x2000)[:8])
	regAccessor.setRegValue(insts.VReg(48), 1, 0, wf.execution().VRegOffset,
		insts.Uint32ToBytes(0xBEEF1234))

	coal := defaultCoalescer{ids: &testIDs, log2CacheLineSize: 7}
	txs, _ := coal.generateMemTransactions(wf)
	if len(txs) != 1 {
		t.Fatalf("expected 1 write transaction, got %d", len(txs))
	}
	req := txs[0].Write.Payload.(memprotocol.WriteReq)
	if req.Address != 0x2000 || !req.DirtyMask[0] || !req.DirtyMask[1] || req.DirtyMask[2] {
		t.Fatalf("dirty mask mismatch: addr=0x%x mask=%v", req.Address, req.DirtyMask[:4])
	}
	if got := binary.LittleEndian.Uint16(req.Data[0:2]); got != 0xBEEF {
		t.Fatalf("written halfword = 0x%04x, want 0xBEEF", got)
	}
}

func makeTestBF16WMMA(dst, a, b, c int) *insts.Inst {
	inst := insts.NewInst()
	inst.ExeUnit = insts.ExeUnitVALU
	inst.FormatType = insts.VOP3P
	inst.Opcode = 65
	inst.InstName = "v_wmma_f32_16x16x16_bf16"
	inst.Dst = insts.NewVRegOperand(dst, dst, 8)
	inst.Src0 = insts.NewVRegOperand(a, a, 8)
	inst.Src1 = insts.NewVRegOperand(b, b, 8)
	inst.Src2 = insts.NewVRegOperand(c, c, 8)
	return inst
}

func makeTestTrans32(dst, src int) *insts.Inst {
	inst := insts.NewInst()
	inst.ExeUnit = insts.ExeUnitVALU
	inst.FormatType = insts.VOP1
	inst.InstName = "v_exp_f32_e32"
	inst.Dst = insts.NewVRegOperand(dst, dst, 1)
	inst.Src0 = insts.NewVRegOperand(src, src, 1)
	return inst
}

func makeTestVALU(dst, src0, src1 int) *insts.Inst {
	inst := insts.NewInst()
	inst.ExeUnit = insts.ExeUnitVALU
	inst.FormatType = insts.VOP3a
	inst.InstName = "v_fma_f32"
	inst.Dst = insts.NewVRegOperand(dst, dst, 1)
	inst.Src0 = insts.NewVRegOperand(src0, src0, 1)
	inst.Src1 = insts.NewVRegOperand(src1, src1, 1)
	return inst
}

func newTestRDNA35SIMD(t *testing.T) (*SIMDUnit, *Wavefront) {
	t.Helper()
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	simd := NewSIMDUnit(cu, "SIMD0", nil)
	cu.SIMDUnit = []SubComponent{simd}
	cu.comp.State.SIMDs = make([]SIMDState, 1)
	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.execution().SIMDID = 0
	return simd, wf
}

func TestRDNA35Trans32WMMASerializationAndVALUOverlap(t *testing.T) {
	simd, wf := newTestRDNA35SIMD(t)

	// Pattern s1_m18: WMMA (32 cy conflict-free) + 2 v_exp + 2 v_fma.
	// Ordinary VALU overlaps 100% with TRANS32, while WMMA serializes with
	// TRANS32: next WMMA starts at 32 + 1 (switch) + 2*4 = 41.
	wmma1, wmma2 := makeTestBF16WMMA(38, 16, 25, 38), makeTestBF16WMMA(46, 16, 25, 46)
	exp1, exp2 := makeTestTrans32(56, 16), makeTestTrans32(60, 17)
	fma1, fma2 := makeTestVALU(57, 58, 59), makeTestVALU(61, 62, 63)

	c1, _, ok := simd.reserveWMMA(wf, wmma1, 0)
	if !ok || c1 != 32 {
		t.Fatalf("wmma1 reserve = (%d, %v), want (32, true)", c1, ok)
	}
	exec1, ready1, _, ok := simd.chargeVALUInstructionWithExec(wf, exp1, 1)
	if !ok || exec1 != 36 || ready1 != 43 {
		t.Fatalf("exp1 = (exec=%d, ready=%d, ok=%v), want (36, 43, true)", exec1, ready1, ok)
	}
	if simd.canAcceptWMMA(2) || simd.canAcceptVALUFor(exp2, 2) || !simd.canAcceptVALUFor(fma1, 2) {
		t.Fatal("4-cy TRANS32 Stage-1 port must block WMMA/TRANS32 while allowing ordinary VALU")
	}
	if _, _, _, ok := simd.chargeVALUInstructionWithExec(wf, fma1, 2); !ok {
		t.Fatal("fma1 charge failed")
	}
	if _, _, _, ok := simd.chargeVALUInstructionWithExec(wf, exp2, 5); !ok {
		t.Fatal("exp2 charge at cycle 5 failed")
	}
	if _, _, _, ok := simd.chargeVALUInstructionWithExec(wf, fma2, 6); !ok {
		t.Fatal("fma2 charge at cycle 6 failed")
	}
	if got := simd.state().TransPipeReady; got != 41 {
		t.Fatalf("TransPipeReady = %d, want 41", got)
	}
	if c2, _, ok := simd.reserveWMMA(wf, wmma2, 9); !ok || c2 != 73 {
		t.Fatalf("wmma2 reserve = (%d, %v), want (73, true)", c2, ok)
	}

	oldTransReady, oldPipeEnd := simd.state().TransPipeReady, simd.state().VALUFIFO[0].PipeEnd
	simd.slipWMMAPipeFrom(0, c1)
	if simd.state().TransPipeReady != oldTransReady+1 || simd.state().VALUFIFO[0].PipeEnd != oldPipeEnd+1 {
		t.Fatalf("slip did not shift TransPipeReady/PipeEnd: got (%d, %d), want (%d, %d)",
			simd.state().TransPipeReady, simd.state().VALUFIFO[0].PipeEnd, oldTransReady+1, oldPipeEnd+1)
	}
}

func TestRDNA35ScoreboardWMMADepVsVALUDep(t *testing.T) {
	sb := NewScoreboard()

	// WMMA VGPR write raises allReady without raising nonWMMAReady, whereas
	// ordinary VALU VGPR write raises both.
	sb.MarkBusy(makeTestBF16WMMA(38, 16, 25, 38), 39)
	allR, nonWMMAR := sb.VALUDependencyCycles(makeTestVALU(60, 38, 20), 10)
	if allR != 49 || nonWMMAR != 10 {
		t.Fatalf("WMMA dep = (all=%d, nonWMMA=%d), want (49, 10)", allR, nonWMMAR)
	}

	sb.MarkBusy(makeTestVALU(56, 16, 17), 5)
	allR, nonWMMAR = sb.VALUDependencyCycles(makeTestVALU(57, 56, 18), 10)
	if allR != 15 || nonWMMAR != 15 {
		t.Fatalf("VALU dep = (all=%d, nonWMMA=%d), want (15, 15)", allR, nonWMMAR)
	}
}

func TestRDNA35ScoreboardReadlaneAndCarryBypass(t *testing.T) {
	sb := NewScoreboard()

	// v_readlane_b32 writes SGPR via VALU -> v_xor_b32 sees 5-cycle RAW.
	rl := insts.NewInst()
	rl.ExeUnit, rl.FormatType, rl.InstName = insts.ExeUnitVALU, insts.VOP3a, "v_readlane_b32"
	rl.Dst = insts.NewSRegOperand(22, 22, 1)
	sb.MarkBusy(rl, 5)

	vxor := insts.NewInst()
	vxor.ExeUnit, vxor.FormatType, vxor.InstName = insts.ExeUnitVALU, insts.VOP2, "v_xor_b32_e32"
	vxor.Dst = insts.NewVRegOperand(56, 56, 1)
	vxor.Src0 = insts.NewSRegOperand(22, 22, 1)
	vxor.Src1 = insts.NewVRegOperand(56, 56, 1)
	allR, nonWMMAR := sb.VALUDependencyCycles(vxor, 10)
	if allR != 15 || nonWMMAR != 15 {
		t.Fatalf("v_readlane->v_xor dep = (all=%d, nonWMMA=%d), want (15, 15)", allR, nonWMMAR)
	}

	// VOP3b carry-out -> carry-in Src2 uses 0-cycle in-VALU carry bypass.
	addCo := insts.NewInst()
	addCo.ExeUnit, addCo.FormatType, addCo.InstName = insts.ExeUnitVALU, insts.VOP3b, "v_add_co_u32"
	addCo.Dst = insts.NewVRegOperand(16, 16, 1)
	addCo.SDst = insts.NewSRegOperand(20, 20, 1)
	sb.MarkBusy(addCo, 5)

	addCi := insts.NewInst()
	addCi.ExeUnit, addCi.FormatType, addCi.InstName = insts.ExeUnitVALU, insts.VOP3b, "v_add_co_ci_u32_e64"
	addCi.Dst = insts.NewVRegOperand(17, 17, 1)
	addCi.Src0 = insts.NewVRegOperand(17, 17, 1)
	addCi.Src2 = insts.NewSRegOperand(20, 20, 1)
	allR, nonWMMAR = sb.VALUDependencyCycles(addCi, 10)
	if allR != 10 || nonWMMAR != 10 {
		t.Fatalf("VOP3b carry-in dep = (all=%d, nonWMMA=%d), want (10, 10)", allR, nonWMMAR)
	}
}

func TestRDNA35OperationWaveLaneCount(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.WavefrontSize = 32
	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.raw().WavefrontSize = 32

	opWave := wf.emulation()
	if got := opWave.LaneCount(); got != 32 {
		t.Fatalf("operationWave.LaneCount() = %d, want 32", got)
	}
}
