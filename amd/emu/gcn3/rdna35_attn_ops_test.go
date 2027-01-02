package gcn3

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/sarchlab/akita/v5/mem/vm"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

type mapStorageAccessor struct {
	mem map[uint64]byte
}

func (m *mapStorageAccessor) Read(_ vm.PID, vAddr uint64, byteSize uint64) []byte {
	out := make([]byte, byteSize)
	for i := uint64(0); i < byteSize; i++ {
		out[i] = m.mem[vAddr+i]
	}
	return out
}

func (m *mapStorageAccessor) Write(_ vm.PID, vAddr uint64, data []byte) {
	for i, b := range data {
		m.mem[vAddr+uint64(i)] = b
	}
}

func float32ToBFloat16(f float32) uint16 {
	return uint16(math.Float32bits(f) >> 16)
}

func TestRDNA35AttnWMMABF16AndLiteralZeroC(t *testing.T) {
	alu := NewALU(nil)
	state := newMockInstState()
	state.exec = 0xffffffff

	// Fill A[row][k] = 1.5 (bf16), B[col][k] = 2.0 (bf16) => each dot = 16 * 3.0 = 48.0.
	bfA := uint32(float32ToBFloat16(1.5))
	bfB := uint32(float32ToBFloat16(2.0))
	packedA := bfA | (bfA << 16)
	packedB := bfB | (bfB << 16)
	for lane := 0; lane < 32; lane++ {
		for r := 0; r < 8; r++ {
			setLaneVReg(state, lane, r, packedA)
			setLaneVReg(state, lane, 8+r, packedB)
			setLaneVReg(state, lane, 16+r, math.Float32bits(5.0))
		}
	}

	inst := insts.NewInst()
	inst.InstType = &insts.InstType{InstName: "v_wmma_f32_16x16x16_bf16", Opcode: 65}
	inst.FormatType = insts.VOP3P
	inst.Dst = insts.NewVRegOperand(24, 24, 8)
	inst.Src0 = insts.NewVRegOperand(0, 0, 8)
	inst.Src1 = insts.NewVRegOperand(8, 8, 8)
	inst.Src2 = insts.NewIntOperand(0, 0)
	state.inst = inst
	alu.Run(state)

	for lane := 0; lane < 32; lane++ {
		out := state.ReadOperandBytes(inst.Dst, lane, 32)
		for i := 0; i < 8; i++ {
			got := math.Float32frombits(binary.LittleEndian.Uint32(out[i*4:]))
			if got != 48.0 {
				t.Fatalf("literal-0 C lane %d elem %d = %v, want 48.0", lane, i, got)
			}
		}
	}

	// Register C = 5.0 => 53.0.
	inst.Src2 = insts.NewVRegOperand(16, 16, 8)
	alu.Run(state)
	out := state.ReadOperandBytes(inst.Dst, 0, 32)
	if got := math.Float32frombits(binary.LittleEndian.Uint32(out[0:4])); got != 53.0 {
		t.Fatalf("reg C = %v, want 53.0", got)
	}
}

func TestRDNA35AttnGlobalStoreD16HiB16(t *testing.T) {
	store := &mapStorageAccessor{mem: make(map[uint64]byte)}
	alu := NewALU(store)
	state := newMockInstState()
	state.exec = 0x3

	// Lane 0 writes 0xBEEF to 0x1000, lane 1 writes 0xCAFE to 0x1002.
	setLaneVReg(state, 0, 0, 0x1000)
	setLaneVReg(state, 0, 1, 0)
	setLaneVReg(state, 0, 2, 0xBEEF1234)
	setLaneVReg(state, 1, 0, 0x1002)
	setLaneVReg(state, 1, 1, 0)
	setLaneVReg(state, 1, 2, 0xCAFE5678)

	inst := insts.NewInst()
	inst.InstType = &insts.InstType{InstName: "flat_store_d16_hi_b16", Opcode: 37}
	inst.FormatType = insts.FLAT
	inst.Segment = 2
	inst.Addr = insts.NewVRegOperand(0, 0, 2)
	inst.Data = insts.NewVRegOperand(2, 2, 1)
	inst.SAddr = insts.NewIntOperand(124, 124)
	state.inst = inst
	alu.Run(state)

	got0 := binary.LittleEndian.Uint16(store.Read(1, 0x1000, 2))
	got1 := binary.LittleEndian.Uint16(store.Read(1, 0x1002, 2))
	if got0 != 0xBEEF || got1 != 0xCAFE {
		t.Fatalf("got (0x%04x, 0x%04x), want (0xBEEF, 0xCAFE)", got0, got1)
	}
}

func TestRDNA35AttnPermlaneX16AndReadlane(t *testing.T) {
	alu := NewALU(nil)
	state := newMockInstState()
	// Wave32 with lane 17 inactive so we verify FI and BOUND_CTRL.
	state.exec = 0xffffffff &^ (1 << 17)
	for lane := 0; lane < 32; lane++ {
		setLaneVReg(state, lane, 0, uint32(100+lane))
		setLaneVReg(state, lane, 1, 0xDEADBEEF)
	}

	// Select lane 15-i from opposite row: 0x76543210 (lo), 0xfedcba98 (hi) => identity across rows (0<->16, 1<->17).
	inst := insts.NewInst()
	inst.InstType = &insts.InstType{InstName: "v_permlanex16_b32", Opcode: 604}
	inst.FormatType = insts.VOP3a
	inst.Dst = insts.NewVRegOperand(1, 1, 1)
	inst.Src0 = insts.NewVRegOperand(0, 0, 1)
	inst.Src1 = &insts.Operand{OperandType: insts.LiteralConstant, LiteralConstant: 0x76543210}
	inst.Src2 = &insts.Operand{OperandType: insts.LiteralConstant, LiteralConstant: 0xFEDCBA98}

	// FI=0, BC=1 (op_sel=2): lane 0 reads lane 16 (active -> 116), lane 1 reads lane 17 (inactive -> 0).
	inst.OpSel = 2
	state.inst = inst
	alu.Run(state)
	if got := uint32(state.ReadOperand(inst.Dst, 0)); got != 116 {
		t.Fatalf("BC=1 lane0 = %d, want 116", got)
	}
	if got := uint32(state.ReadOperand(inst.Dst, 1)); got != 0 {
		t.Fatalf("BC=1 lane1 (src inactive) = %d, want 0", got)
	}

	// FI=1, BC=0 (op_sel=1): lane 1 fetches inactive lane 17 -> 117.
	inst.OpSel = 1
	alu.Run(state)
	if got := uint32(state.ReadOperand(inst.Dst, 1)); got != 117 {
		t.Fatalf("FI=1 lane1 = %d, want 117", got)
	}

	// FI=0, BC=0 (op_sel=0): lane 1 write disabled -> preserves 117.
	setLaneVReg(state, 1, 1, 0x12345678)
	inst.OpSel = 0
	alu.Run(state)
	if got := uint32(state.ReadOperand(inst.Dst, 1)); got != 0x12345678 {
		t.Fatalf("FI=0 BC=0 lane1 = 0x%x, want 0x12345678", got)
	}

	// v_readlane_b32 ignores EXEC: reading inactive lane 17 returns 117 into s5.
	rl := insts.NewInst()
	rl.InstType = &insts.InstType{InstName: "v_readlane_b32", Opcode: 864}
	rl.FormatType = insts.VOP3a
	rl.Dst = insts.NewSRegOperand(5, 5, 1)
	rl.Src0 = insts.NewVRegOperand(0, 0, 1)
	rl.Src1 = insts.NewIntOperand(17, 17)
	state.inst = rl
	alu.Run(state)
	if got := uint32(state.ReadOperand(rl.Dst, 0)); got != 117 {
		t.Fatalf("v_readlane_b32 inactive lane 17 = %d, want 117", got)
	}
}

func TestRDNA35AttnExpOps(t *testing.T) {
	alu := NewALU(nil)
	state := newMockInstState()
	state.exec = 0x1

	// v_exp_f32_e64 with Neg: 2^(-2.0) = 0.25.
	setLaneVReg(state, 0, 0, math.Float32bits(2.0))
	exp32 := insts.NewInst()
	exp32.InstType = &insts.InstType{InstName: "v_exp_f32_e64", Opcode: 421}
	exp32.FormatType = insts.VOP3a
	exp32.Dst = insts.NewVRegOperand(1, 1, 1)
	exp32.Src0 = insts.NewVRegOperand(0, 0, 1)
	exp32.Neg = 1
	state.inst = exp32
	alu.Run(state)
	if got := math.Float32frombits(uint32(state.ReadOperand(exp32.Dst, 0))); got != 0.25 {
		t.Fatalf("v_exp_f32_e64(-2) = %v, want 0.25", got)
	}

	// v_exp_f16_e64 from hi half (-1.0) into hi half, preserving lo half 0x55AA.
	setLaneVReg(state, 0, 0, uint32(float32ToFloat16(1.0))<<16)
	setLaneVReg(state, 0, 1, 0x000055AA)
	exp16 := insts.NewInst()
	exp16.InstType = &insts.InstType{InstName: "v_exp_f16_e64", Opcode: 472}
	exp16.FormatType = insts.VOP3a
	exp16.Dst = insts.NewVRegOperand(1, 1, 1)
	exp16.Src0 = insts.NewVRegOperand(0, 0, 1)
	exp16.OpSel = 1
	exp16.OpSelHi = 1
	exp16.Neg = 1
	state.inst = exp16
	alu.Run(state)
	got16 := uint32(state.ReadOperand(exp16.Dst, 0))
	if got16&0xffff != 0x55AA || float16ToFloat32(uint16(got16>>16)) != 0.5 {
		t.Fatalf("v_exp_f16_e64 = 0x%08x (hi=%v), want lo=0x55AA hi=0.5",
			got16, float16ToFloat32(uint16(got16>>16)))
	}
}

func TestRDNA35AttnMaxXadSubAndIcacheInv(t *testing.T) {
	alu := NewALU(nil)
	state := newMockInstState()
	state.exec = 0x1

	// v_max3_f32 with qNaN returns non-NaN maximum.
	setLaneVReg(state, 0, 0, 0x7fc00000) // qNaN
	setLaneVReg(state, 0, 1, math.Float32bits(-1.5))
	setLaneVReg(state, 0, 2, math.Float32bits(3.25))
	max3 := insts.NewInst()
	max3.InstType = &insts.InstType{InstName: "v_max3_f32", Opcode: 540}
	max3.FormatType = insts.VOP3a
	max3.Dst = insts.NewVRegOperand(3, 3, 1)
	max3.Src0 = insts.NewVRegOperand(0, 0, 1)
	max3.Src1 = insts.NewVRegOperand(1, 1, 1)
	max3.Src2 = insts.NewVRegOperand(2, 2, 1)
	state.inst = max3
	alu.Run(state)
	if got := math.Float32frombits(uint32(state.ReadOperand(max3.Dst, 0))); got != 3.25 {
		t.Fatalf("v_max3_f32(qNaN, -1.5, 3.25) = %v, want 3.25", got)
	}

	// v_xad_u32: (0x55 ^ 0x0f) + 10 = 0x5a + 10 = 100.
	setLaneVReg(state, 0, 0, 0x55)
	setLaneVReg(state, 0, 1, 0x0f)
	setLaneVReg(state, 0, 2, 10)
	xad := insts.NewInst()
	xad.InstType = &insts.InstType{InstName: "v_xad_u32", Opcode: 581}
	xad.FormatType = insts.VOP3a
	xad.Dst = insts.NewVRegOperand(3, 3, 1)
	xad.Src0 = insts.NewVRegOperand(0, 0, 1)
	xad.Src1 = insts.NewVRegOperand(1, 1, 1)
	xad.Src2 = insts.NewVRegOperand(2, 2, 1)
	state.inst = xad
	alu.Run(state)
	if got := uint32(state.ReadOperand(xad.Dst, 0)); got != 100 {
		t.Fatalf("v_xad_u32 = %d, want 100", got)
	}
}

func TestRDNA35AttnSubAndIcacheInv(t *testing.T) {
	alu := NewALU(nil)
	state := newMockInstState()
	state.exec = 0x1

	// v_sub_nc_u32_e32: 10 - 25 wraps unsigned.
	setLaneVReg(state, 0, 0, 10)
	setLaneVReg(state, 0, 1, 25)
	sub := insts.NewInst()
	sub.InstType = &insts.InstType{InstName: "v_sub_nc_u32_e32", Opcode: 38}
	sub.FormatType = insts.VOP2
	sub.Dst = insts.NewVRegOperand(3, 3, 1)
	sub.Src0 = insts.NewVRegOperand(0, 0, 1)
	sub.Src1 = insts.NewVRegOperand(1, 1, 1)
	state.inst = sub
	alu.Run(state)
	a, b := uint32(10), uint32(25)
	if got := uint32(state.ReadOperand(sub.Dst, 0)); got != a-b {
		t.Fatalf("v_sub_nc_u32_e32 = 0x%x, want 0x%x", got, a-b)
	}

	// s_icache_inv completes as a functional no-op.
	inv := insts.NewInst()
	inv.InstType = &insts.InstType{InstName: "s_icache_inv", Opcode: 60}
	inv.FormatType = insts.SOPP
	state.inst = inv
	alu.Run(state)
}
