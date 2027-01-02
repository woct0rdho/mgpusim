package gcn3

import (
	"log"
	"math"

	"github.com/sarchlab/mgpusim/v5/amd/bitops"
	"github.com/sarchlab/mgpusim/v5/amd/emu"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

//nolint:gocyclo,funlen
func (u *ALU) runSOP2(state emu.InstEmuState) {
	switch sop2InstName(state.Inst()) {
	case "s_add_u32":
		u.runSADDU32(state)
	case "s_sub_u32":
		u.runSSUBU32(state)
	case "s_add_i32":
		u.runSADDI32(state)
	case "s_sub_i32":
		u.runSSUBI32(state)
	case "s_addc_u32":
		u.runSADDCU32(state)
	case "s_subb_u32":
		u.runSSUBBU32(state)
	case "s_lshl1_add_u32":
		u.runSLSHLAddU32(state, 1)
	case "s_lshl2_add_u32":
		u.runSLSHLAddU32(state, 2)
	case "s_lshl3_add_u32":
		u.runSLSHLAddU32(state, 3)
	case "s_lshl4_add_u32":
		u.runSLSHLAddU32(state, 4)
	case "s_add_f32":
		u.runSAddF32(state)
	case "s_sub_f32":
		u.runSSubF32(state)
	case "s_min_f32":
		u.runSMinF32(state)
	case "s_max_f32":
		u.runSMaxF32(state)
	case "s_mul_f32":
		u.runSMulF32(state)
	case "s_min_i32":
		u.runSMINI32(state)
	case "s_min_u32":
		u.runSMINU32(state)
	case "s_max_i32":
		u.runSMAXI32(state)
	case "s_max_u32":
		u.runSMAXU32(state)
	case "s_cselect_b32":
		u.runSCSELECTB32(state)
	case "s_and_b32":
		u.runSANDB32(state)
	case "s_and_b64":
		u.runSANDB64(state)
	case "s_or_not1_b32", "s_orn2_b32":
		u.runSORN2B32(state)
	case "s_or_b32":
		u.runSORB32(state)
	case "s_or_b64":
		u.runSORB64(state)
	case "s_xor_b32":
		u.runSXORB32(state)
	case "s_xor_b64":
		u.runSXORB64(state)
	case "s_andn2_b64":
		u.runSANDN2B64(state)
	case "s_lshl_b32":
		u.runSLSHLB32(state)
	case "s_lshl_b64":
		u.runSLSHLB64(state)
	case "s_lshr_b32":
		u.runSLSHRB32(state)
	case "s_lshr_b64":
		u.runSLSHRB64(state)
	case "s_ashr_i32":
		u.runSASHRI32(state)
	case "s_ashr_i64":
		u.runSASHRI64(state)
	case "s_bfm_b32":
		u.runSBFMB32(state)
	case "s_mul_i32":
		u.runSMULI32(state)
	case "s_mul_hi_u32":
		u.runSMULHIU32(state)
	case "s_bfe_i32", "s_and_not1_b32":
		if sop2InstName(state.Inst()) == "s_and_not1_b32" {
			u.runSANDNOT1B32(state)
			break
		}
		u.runSBFEI32(state)
	default:
		inst := state.Inst()
		log.Panicf("Opcode %d for SOP2 format is not implemented", inst.Opcode)
	}
}

var sop2SemanticNames = map[insts.Opcode]string{
	0:  "s_add_u32",
	1:  "s_sub_u32",
	2:  "s_add_i32",
	3:  "s_sub_i32",
	4:  "s_addc_u32",
	5:  "s_subb_u32",
	6:  "s_min_i32",
	7:  "s_min_u32",
	8:  "s_max_i32",
	9:  "s_max_u32",
	10: "s_cselect_b32",
	12: "s_and_b32",
	13: "s_and_b64",
	14: "s_or_b32",
	15: "s_or_b64",
	16: "s_xor_b32",
	17: "s_xor_b64",
	19: "s_andn2_b64",
	22: "s_and_b32",
	26: "s_xor_b32",
	28: "s_lshl_b32",
	29: "s_lshl_b64",
	30: "s_lshr_b32",
	31: "s_lshr_b64",
	32: "s_ashr_i32",
	34: "s_bfm_b32",
	36: "s_mul_i32",
	38: "s_bfe_i32",
	44: "s_mul_hi_u32",
}

func sop2InstName(inst *insts.Inst) string {
	if inst.InstName != "" {
		return inst.InstName
	}

	return sop2SemanticNames[inst.Opcode]
}

func (u *ALU) runSADDU32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := uint32(state.ReadOperand(inst.Src0, 0))
	src1 := uint32(state.ReadOperand(inst.Src1, 0))

	dst := src0 + src1
	var scc byte
	if src0 > math.MaxUint32-src1 {
		scc = 1
	} else {
		scc = 0
	}

	state.WriteOperand(inst.Dst, 0, uint64(dst))
	state.SetSCC(scc)
}

func (u *ALU) runSSUBU32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := uint32(state.ReadOperand(inst.Src0, 0))
	src1 := uint32(state.ReadOperand(inst.Src1, 0))

	if src0 < src1 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}

	dst := src0 - src1
	state.WriteOperand(inst.Dst, 0, uint64(dst))
}

func (u *ALU) runSADDI32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := uint32(state.ReadOperand(inst.Src0, 0))
	src1 := uint32(state.ReadOperand(inst.Src1, 0))

	dst := src0 + src1
	var scc byte
	if src0 > math.MaxUint32-src1 {
		scc = 1
	} else {
		scc = 0
	}

	state.WriteOperand(inst.Dst, 0, uint64(dst))
	state.SetSCC(scc)
}

func (u *ALU) runSSUBI32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := asInt32(uint32(state.ReadOperand(inst.Src0, 0)))
	src1 := asInt32(uint32(state.ReadOperand(inst.Src1, 0)))
	dst := src0 - src1

	if src1 > 0 && dst > src0 {
		state.SetSCC(1)
	} else if src1 < 0 && dst < src0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}

	state.WriteOperand(inst.Dst, 0, uint64(int32ToBits(dst)))
}

func (u *ALU) runSADDCU32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := uint64(uint32(state.ReadOperand(inst.Src0, 0)))
	src1 := uint64(uint32(state.ReadOperand(inst.Src1, 0)))
	scc := uint64(state.SCC())

	sum := src0 + src1 + scc
	if sum > 0xffffffff {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}

	state.WriteOperand(inst.Dst, 0, sum&0xffffffff)
}

func (u *ALU) runSSUBBU32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := uint64(uint32(state.ReadOperand(inst.Src0, 0)))
	src1 := uint64(uint32(state.ReadOperand(inst.Src1, 0)))
	scc := uint64(state.SCC())

	dst := (src0 - src1 - scc) & 0xffffffff
	state.WriteOperand(inst.Dst, 0, dst)

	if src0 < src1+scc {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSMINI32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	src1 := state.ReadOperand(inst.Src1, 0)
	src0i := asInt32(uint32(src0))
	src1i := asInt32(uint32(src1))

	if src0i < src1i {
		state.WriteOperand(inst.Dst, 0, src0)
		state.SetSCC(1)
	} else {
		state.WriteOperand(inst.Dst, 0, src1)
		state.SetSCC(0)
	}
}

func (u *ALU) runSMINU32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	src1 := state.ReadOperand(inst.Src1, 0)

	if src0 < src1 {
		state.WriteOperand(inst.Dst, 0, src0)
		state.SetSCC(1)
	} else {
		state.WriteOperand(inst.Dst, 0, src1)
		state.SetSCC(0)
	}
}

func (u *ALU) runSMAXI32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	src1 := state.ReadOperand(inst.Src1, 0)
	src0i := asInt32(uint32(src0))
	src1i := asInt32(uint32(src1))

	if src0i > src1i {
		state.WriteOperand(inst.Dst, 0, src0)
		state.SetSCC(1)
	} else {
		state.WriteOperand(inst.Dst, 0, src1)
		state.SetSCC(0)
	}
}

func (u *ALU) runSMAXU32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	src1 := state.ReadOperand(inst.Src1, 0)

	if src0 > src1 {
		state.WriteOperand(inst.Dst, 0, src0)
		state.SetSCC(1)
	} else {
		state.WriteOperand(inst.Dst, 0, src1)
		state.SetSCC(0)
	}
}

func (u *ALU) runSCSELECTB32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	src1 := state.ReadOperand(inst.Src1, 0)
	scc := state.SCC()

	if scc == 1 {
		state.WriteOperand(inst.Dst, 0, src0)
	} else {
		state.WriteOperand(inst.Dst, 0, src1)
	}
}

func (u *ALU) runSANDB32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	src1 := state.ReadOperand(inst.Src1, 0)

	dst := src0 & src1
	state.WriteOperand(inst.Dst, 0, dst)
	if dst != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSANDNOT1B32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := uint32(state.ReadOperand(inst.Src0, 0))
	src1 := uint32(state.ReadOperand(inst.Src1, 0))

	dst := uint64(src0 &^ src1)
	state.WriteOperand(inst.Dst, 0, dst)
	if dst != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSORN2B32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	src1 := state.ReadOperand(inst.Src1, 0)

	dst := uint64(uint32(src0) | ^uint32(src1))
	state.WriteOperand(inst.Dst, 0, dst)
	if dst != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSANDB64(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	src1 := state.ReadOperand(inst.Src1, 0)

	dst := src0 & src1
	state.WriteOperand(inst.Dst, 0, dst)
	if dst != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSORB32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	src1 := state.ReadOperand(inst.Src1, 0)

	dst := src0 | src1
	state.WriteOperand(inst.Dst, 0, dst)
	if dst != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSORB64(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	src1 := state.ReadOperand(inst.Src1, 0)

	dst := src0 | src1
	state.WriteOperand(inst.Dst, 0, dst)
	if dst != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSXORB32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	src1 := state.ReadOperand(inst.Src1, 0)

	dst := uint64(uint32(src0) ^ uint32(src1))
	state.WriteOperand(inst.Dst, 0, dst)
	if dst != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSXORB64(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	src1 := state.ReadOperand(inst.Src1, 0)

	dst := src0 ^ src1
	state.WriteOperand(inst.Dst, 0, dst)
	if dst != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSANDN2B64(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	src1 := state.ReadOperand(inst.Src1, 0)

	dst := src0 &^ src1
	state.WriteOperand(inst.Dst, 0, dst)
	if dst != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSLSHLB32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := uint32(state.ReadOperand(inst.Src0, 0))
	src1 := uint8(state.ReadOperand(inst.Src1, 0))

	dst := uint64(src0 << (src1 & 0x1f))
	state.WriteOperand(inst.Dst, 0, dst)

	if dst != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSLSHLB64(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	src1 := uint8(state.ReadOperand(inst.Src1, 0))

	dst := src0 << (src1 & 0x3f)
	state.WriteOperand(inst.Dst, 0, dst)

	if dst != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSLSHRB32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	src1 := state.ReadOperand(inst.Src1, 0)

	dst := src0 >> (src1 & 0x1f)
	state.WriteOperand(inst.Dst, 0, dst)

	if dst != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSLSHRB64(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	src1 := state.ReadOperand(inst.Src1, 0)

	dst := src0 >> (src1 & 0x3f)
	state.WriteOperand(inst.Dst, 0, dst)

	if dst != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSASHRI32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := asInt32(uint32(state.ReadOperand(inst.Src0, 0)))
	src1 := uint8(state.ReadOperand(inst.Src1, 0))

	dst := src0 >> src1
	state.WriteOperand(inst.Dst, 0, uint64(int32ToBits(dst)))

	if dst != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSBFMB32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	src1 := state.ReadOperand(inst.Src1, 0)

	dst := ((uint64(1) << (src0 & 0x1f)) - 1) << (src1 & 0x1f)
	state.WriteOperand(inst.Dst, 0, dst)
}

func (u *ALU) runSMULI32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := asInt32(uint32(state.ReadOperand(inst.Src0, 0)))
	src1 := asInt32(uint32(state.ReadOperand(inst.Src1, 0)))

	dst := src0 * src1
	state.WriteOperand(inst.Dst, 0, uint64(int32ToBits(dst)))
}

func (u *ALU) runSMULHIU32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	src1 := state.ReadOperand(inst.Src1, 0)
	result := src0 * src1
	state.WriteOperand(inst.Dst, 0, result>>32)
}

func (u *ALU) runSBFEI32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := asInt32(uint32(state.ReadOperand(inst.Src0, 0)))
	src1 := uint32(state.ReadOperand(inst.Src1, 0))

	offset := bitops.ExtractBitsFromU32(src1, 0, 4)
	width := bitops.ExtractBitsFromU32(src1, 16, 22)
	dst := (src0 >> offset) & ((1 << width) - 1)

	state.WriteOperand(inst.Dst, 0, uint64(int32ToBits(dst)))

	if dst != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSLSHLAddU32(state emu.InstEmuState, shift uint32) {
	inst := state.Inst()
	src0 := uint32(state.ReadOperand(inst.Src0, 0))
	src1 := uint32(state.ReadOperand(inst.Src1, 0))
	state.WriteOperand(inst.Dst, 0, uint64(src0<<shift+src1))
}

func (u *ALU) runSAddF32(state emu.InstEmuState) {
	inst := state.Inst()
	lhs := math.Float32frombits(uint32(state.ReadOperand(inst.Src0, 0)))
	rhs := math.Float32frombits(uint32(state.ReadOperand(inst.Src1, 0)))
	state.WriteOperand(inst.Dst, 0, uint64(math.Float32bits(lhs+rhs)))
}

func (u *ALU) runSSubF32(state emu.InstEmuState) {
	inst := state.Inst()
	lhs := math.Float32frombits(uint32(state.ReadOperand(inst.Src0, 0)))
	rhs := math.Float32frombits(uint32(state.ReadOperand(inst.Src1, 0)))
	state.WriteOperand(inst.Dst, 0, uint64(math.Float32bits(lhs-rhs)))
}

func (u *ALU) runSMinF32(state emu.InstEmuState) {
	inst := state.Inst()
	lhs := math.Float32frombits(uint32(state.ReadOperand(inst.Src0, 0)))
	rhs := math.Float32frombits(uint32(state.ReadOperand(inst.Src1, 0)))
	state.WriteOperand(inst.Dst, 0, uint64(math.Float32bits(min(lhs, rhs))))
}

func (u *ALU) runSMaxF32(state emu.InstEmuState) {
	inst := state.Inst()
	lhs := math.Float32frombits(uint32(state.ReadOperand(inst.Src0, 0)))
	rhs := math.Float32frombits(uint32(state.ReadOperand(inst.Src1, 0)))
	state.WriteOperand(inst.Dst, 0, uint64(math.Float32bits(max(lhs, rhs))))
}

func (u *ALU) runSMulF32(state emu.InstEmuState) {
	inst := state.Inst()
	lhs := math.Float32frombits(uint32(state.ReadOperand(inst.Src0, 0)))
	rhs := math.Float32frombits(uint32(state.ReadOperand(inst.Src1, 0)))
	state.WriteOperand(inst.Dst, 0, uint64(math.Float32bits(lhs*rhs)))
}

// RDNA3.5 encodes S_ASHR_I64 at opcode 13; the name is always set by the
// RDNA3.5 decode table, while the legacy GCN table keeps 13 for S_AND_B64.
func (u *ALU) runSASHRI64(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	shift := uint32(state.ReadOperand(inst.Src1, 0)) & 0x3f
	state.WriteOperand(inst.Dst, 0, uint64(int64(src0)>>shift))
}
