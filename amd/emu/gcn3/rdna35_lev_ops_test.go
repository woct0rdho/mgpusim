package gcn3

import (
	"math"
	"testing"

	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

func setLaneVReg(state *mockInstState, lane, reg int, val uint32) {
	off := lane*256*4 + reg*4
	copy(state.vRegFile[off:], insts.Uint32ToBytes(val))
}

func TestRDNA35LEVCvtF32F16AndPkRtz(t *testing.T) {
	alu := NewALU(nil)
	state := newMockInstState()
	state.exec = 0x1
	lo := uint32(float32ToFloat16(1.5))
	hi := uint32(float32ToFloat16(-2.25))
	setLaneVReg(state, 0, 0, lo|(hi<<16))

	inst := insts.NewInst()
	inst.InstType = &insts.InstType{InstName: "v_cvt_f32_f16", Opcode: 11}
	inst.FormatType = insts.VOP1
	inst.Src0 = insts.NewVRegOperand(0, 0, 1)
	inst.Dst = insts.NewVRegOperand(1, 1, 1)
	state.inst = inst
	alu.Run(state)
	if got := math.Float32frombits(uint32(state.ReadOperand(inst.Dst, 0))); got != 1.5 {
		t.Fatalf("v_cvt_f32_f16 lo = %v, want 1.5", got)
	}

	inst.InstType = &insts.InstType{InstName: "v_cvt_f32_f16_e64", Opcode: 395}
	inst.FormatType = insts.VOP3a
	inst.OpSel = 1
	alu.Run(state)
	if got := math.Float32frombits(uint32(state.ReadOperand(inst.Dst, 0))); got != -2.25 {
		t.Fatalf("v_cvt_f32_f16_e64 hi = %v, want -2.25", got)
	}

	setLaneVReg(state, 0, 0, math.Float32bits(3.5))
	setLaneVReg(state, 0, 1, math.Float32bits(-0.5))
	want := uint64(uint32(float32ToFloat16(3.5)) | (uint32(float32ToFloat16(-0.5)) << 16))
	for _, tc := range []struct {
		name string
		fmt  insts.FormatType
		op   insts.Opcode
	}{
		{"v_cvt_pk_rtz_f16_f32_e32", insts.VOP2, 47},
		{"v_cvt_pk_rtz_f16_f32_e64", insts.VOP3a, 303},
	} {
		inst := insts.NewInst()
		inst.InstType = &insts.InstType{InstName: tc.name, Opcode: tc.op}
		inst.FormatType = tc.fmt
		inst.Src0 = insts.NewVRegOperand(0, 0, 1)
		inst.Src1 = insts.NewVRegOperand(1, 1, 1)
		inst.Dst = insts.NewVRegOperand(2, 2, 1)
		state.inst = inst
		alu.Run(state)
		if got := state.ReadOperand(inst.Dst, 0); got != want {
			t.Fatalf("%s = 0x%x, want 0x%x", tc.name, got, want)
		}
	}
}

func TestRDNA35LEVFmaOps(t *testing.T) {
	alu := NewALU(nil)
	state := newMockInstState()
	state.exec = 0x1
	setLaneVReg(state, 0, 0, math.Float32bits(2.0))
	setLaneVReg(state, 0, 1, math.Float32bits(3.0))
	setLaneVReg(state, 0, 2, math.Float32bits(4.0))

	inst := insts.NewInst()
	inst.InstType = &insts.InstType{InstName: "v_fmaak_f32", Opcode: 45}
	inst.FormatType = insts.VOP2
	inst.Src0 = insts.NewVRegOperand(0, 0, 1)
	inst.Src1 = insts.NewVRegOperand(1, 1, 1)
	inst.Src2 = &insts.Operand{OperandType: insts.LiteralConstant, LiteralConstant: math.Float32bits(5.0)}
	inst.Dst = insts.NewVRegOperand(3, 3, 1)
	state.inst = inst
	alu.Run(state)
	if got := math.Float32frombits(uint32(state.ReadOperand(inst.Dst, 0))); got != 11.0 {
		t.Fatalf("v_fmaak_f32 = %v, want 11.0", got)
	}

	inst.InstType = &insts.InstType{InstName: "v_fmamk_f32", Opcode: 44}
	alu.Run(state)
	if got := math.Float32frombits(uint32(state.ReadOperand(inst.Dst, 0))); got != 13.0 {
		t.Fatalf("v_fmamk_f32 = %v, want 13.0", got)
	}

	inst = insts.NewInst()
	inst.InstType = &insts.InstType{InstName: "v_fma_f32", Opcode: 531}
	inst.FormatType = insts.VOP3a
	inst.Src0 = insts.NewVRegOperand(0, 0, 1)
	inst.Src1 = insts.NewVRegOperand(1, 1, 1)
	inst.Src2 = insts.NewVRegOperand(2, 2, 1)
	inst.Dst = insts.NewVRegOperand(3, 3, 1)
	state.inst = inst
	alu.Run(state)
	if got := math.Float32frombits(uint32(state.ReadOperand(inst.Dst, 0))); got != 10.0 {
		t.Fatalf("v_fma_f32 = %v, want 10.0", got)
	}
}

func TestRDNA35LEVXor3AndAddCoCi(t *testing.T) {
	alu := NewALU(nil)
	state := newMockInstState()
	state.exec = 0x1
	setLaneVReg(state, 0, 0, 0x0f0f)
	setLaneVReg(state, 0, 1, 0x00ff)
	setLaneVReg(state, 0, 2, 0x1234)

	inst := insts.NewInst()
	inst.InstType = &insts.InstType{InstName: "v_xor3_b32", Opcode: 576}
	inst.FormatType = insts.VOP3a
	inst.Src0 = insts.NewVRegOperand(0, 0, 1)
	inst.Src1 = insts.NewVRegOperand(1, 1, 1)
	inst.Src2 = insts.NewVRegOperand(2, 2, 1)
	inst.Dst = insts.NewVRegOperand(3, 3, 1)
	state.inst = inst
	alu.Run(state)
	wantXor := uint64(0x0f0f ^ 0x00ff ^ 0x1234)
	if got := state.ReadOperand(inst.Dst, 0); got != wantXor {
		t.Fatalf("v_xor3_b32 = 0x%x, want 0x%x", got, wantXor)
	}

	setLaneVReg(state, 0, 0, 0xffffffff)
	setLaneVReg(state, 0, 1, 5)
	state.vcc = 0x1
	inst = insts.NewInst()
	inst.InstType = &insts.InstType{InstName: "v_add_co_ci_u32_e32", Opcode: 32}
	inst.FormatType = insts.VOP2
	inst.Src0 = insts.NewVRegOperand(0, 0, 1)
	inst.Src1 = insts.NewVRegOperand(1, 1, 1)
	inst.Dst = insts.NewVRegOperand(3, 3, 1)
	state.inst = inst
	alu.Run(state)
	if got := state.ReadOperand(inst.Dst, 0); got != 5 || state.vcc&1 == 0 {
		t.Fatalf("v_add_co_ci_u32_e32 dst=%d vcc=0x%x, want 5 / carry=1", got, state.vcc)
	}
}

func TestRDNA35LEVDualFmaakAndFmamk(t *testing.T) {
	alu := NewALU(nil)
	state := newMockInstState()
	state.exec = 0x1
	setLaneVReg(state, 0, 0, math.Float32bits(2.0))
	setLaneVReg(state, 0, 1, math.Float32bits(3.0))
	setLaneVReg(state, 0, 2, math.Float32bits(4.0))
	setLaneVReg(state, 0, 3, math.Float32bits(6.0))

	inst := insts.NewInst()
	inst.FormatType = insts.VOPD
	inst.VOPDXInstName = "v_dual_fmaak_f32"
	inst.VOPDYInstName = "v_dual_fmamk_f32"
	inst.VOPDSrc0X = insts.NewVRegOperand(0, 0, 1)
	inst.VOPDSrc1X = insts.NewVRegOperand(1, 1, 1)
	inst.VOPDDstX = insts.NewVRegOperand(4, 4, 1)
	inst.VOPDSrc0Y = insts.NewVRegOperand(2, 2, 1)
	inst.VOPDSrc1Y = insts.NewVRegOperand(3, 3, 1)
	inst.VOPDDstY = insts.NewVRegOperand(5, 5, 1)
	inst.Src2 = &insts.Operand{OperandType: insts.LiteralConstant, LiteralConstant: math.Float32bits(5.0)}
	state.inst = inst
	alu.Run(state)
	if got := math.Float32frombits(uint32(state.ReadOperand(inst.VOPDDstX, 0))); got != 11.0 {
		t.Fatalf("v_dual_fmaak_f32 = %v, want 11.0", got)
	}
	if got := math.Float32frombits(uint32(state.ReadOperand(inst.VOPDDstY, 0))); got != 26.0 {
		t.Fatalf("v_dual_fmamk_f32 = %v, want 26.0", got)
	}
}
