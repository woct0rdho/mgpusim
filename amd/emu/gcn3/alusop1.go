package gcn3

import (
	"log"
	"math"
	"math/bits"

	"github.com/sarchlab/mgpusim/v5/amd/emu"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

//nolint:gocyclo,funlen
func (u *ALU) runSOP1(state emu.InstEmuState) {
	inst := state.Inst()
	if inst.InstName == "s_and_not1_saveexec_b32" {
		u.runSANDN2SAVEEXECB64(state)
		return
	}

	switch sop1InstName(inst) {
	case "s_mov_b32":
		u.runSMOVB32(state)
	case "s_mov_b64":
		u.runSMOVB64(state)
	case "s_bitset0_b32":
		u.runSBITSET0B32(state)
	case "s_bitset0_b64":
		u.runSBITSET0B64(state)
	case "s_bitset1_b32":
		u.runSBITSET1B32(state)
	case "s_bitset1_b64":
		u.runSBITSET1B64(state)
	case "s_bcnt0_i32_b32":
		u.runSBCNT0I32B32(state)
	case "s_bcnt0_i32_b64":
		u.runSBCNT0I32B64(state)
	case "s_bcnt1_i32_b32":
		u.runSBCNT1I32B32(state)
	case "s_bcnt1_i32_b64":
		u.runSBCNT1I32B64(state)
	case "s_not_b32":
		u.runSNOTU32(state)
	case "s_brev_b32":
		u.runSBREVB32(state)
	case "s_getpc_b64":
		u.runSGETPCB64(state)
	case "s_and_saveexec_b32", "s_and_saveexec_b64":
		u.runSANDSAVEEXECB64(state)
	case "s_or_saveexec_b32", "s_or_saveexec_b64":
		u.runSORSAVEEXECB64(state)
	case "s_xor_saveexec_b32", "s_xor_saveexec_b64":
		u.runSXORSAVEEXECB64(state)
	case "s_andn2_saveexec_b32", "s_andn2_saveexec_b64":
		u.runSANDN2SAVEEXECB64(state)
	case "s_orn2_saveexec_b32", "s_orn2_saveexec_b64":
		u.runSORN2SAVEEXECB64(state)
	case "s_nand_saveexec_b32", "s_nand_saveexec_b64":
		u.runSNANDSAVEEXECB64(state)
	case "s_nor_saveexec_b32", "s_nor_saveexec_b64":
		u.runSNORSAVEEXECB64(state)
	case "s_xnor_saveexec_b32", "s_xnor_saveexec_b64":
		u.runSNXORSAVEEXECB64(state)
	case "s_abs_i32":
		u.runSABSI32(state)
	case "s_cvt_f32_i32":
		u.runSCvtF32I32(state)
	case "s_cvt_f32_u32":
		u.runSCvtF32U32(state)
	case "s_cvt_i32_f32":
		u.runSCvtI32F32(state)
	case "s_cvt_u32_f32":
		u.runSCvtU32F32(state)
	default:
		log.Panicf("Opcode %d for SOP1 format is not implemented", inst.Opcode)
	}
}

// sop1InstName resolves the semantic name, falling back to the legacy GCN opcode
// numbering for opcode-only fixtures.
func sop1InstName(inst *insts.Inst) string {
	if inst.InstName != "" {
		return inst.InstName
	}

	return sop1SemanticNames[inst.Opcode]
}

var sop1SemanticNames = map[insts.Opcode]string{
	0:   "s_mov_b32",
	1:   "s_mov_b64",
	4:   "s_not_b32",
	8:   "s_brev_b32",
	10:  "s_bcnt0_i32_b32",
	11:  "s_bcnt0_i32_b64",
	12:  "s_bcnt1_i32_b32",
	13:  "s_bcnt1_i32_b64",
	21:  "s_abs_i32",
	22:  "s_bcnt0_i32_b32",
	23:  "s_bcnt0_i32_b64",
	24:  "s_bcnt1_i32_b32",
	25:  "s_bcnt1_i32_b64",
	28:  "s_getpc_b64",
	32:  "s_and_saveexec_b32",
	33:  "s_or_saveexec_b32",
	34:  "s_xor_saveexec_b32",
	35:  "s_andn2_saveexec_b32",
	36:  "s_orn2_saveexec_b32",
	37:  "s_nand_saveexec_b32",
	38:  "s_nor_saveexec_b32",
	39:  "s_xnor_saveexec_b32",
	48:  "s_abs_i32",
	100: "s_cvt_f32_i32",
	101: "s_cvt_f32_u32",
	102: "s_cvt_i32_f32",
	103: "s_cvt_u32_f32",
}

func (u *ALU) runSMOVB32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	state.WriteOperand(inst.Dst, 0, src0)
}

func (u *ALU) runSMOVB64(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	state.WriteOperand(inst.Dst, 0, src0)
}

func (u *ALU) runSBITSET0B32(state emu.InstEmuState) {
	inst := state.Inst()
	bit := uint32(state.ReadOperand(inst.Src0, 0)) & 31
	dst := uint32(state.ReadOperand(inst.Dst, 0)) &^ (uint32(1) << bit)
	state.WriteOperand(inst.Dst, 0, uint64(dst))
}

func (u *ALU) runSBITSET0B64(state emu.InstEmuState) {
	inst := state.Inst()
	bit := state.ReadOperand(inst.Src0, 0) & 63
	dst := state.ReadOperand(inst.Dst, 0) &^ (uint64(1) << bit)
	state.WriteOperand(inst.Dst, 0, dst)
}

func (u *ALU) runSBITSET1B32(state emu.InstEmuState) {
	inst := state.Inst()
	bit := uint32(state.ReadOperand(inst.Src0, 0)) & 31
	dst := uint32(state.ReadOperand(inst.Dst, 0)) | (uint32(1) << bit)
	state.WriteOperand(inst.Dst, 0, uint64(dst))
}

func (u *ALU) runSBITSET1B64(state emu.InstEmuState) {
	inst := state.Inst()
	bit := state.ReadOperand(inst.Src0, 0) & 63
	dst := state.ReadOperand(inst.Dst, 0) | (uint64(1) << bit)
	state.WriteOperand(inst.Dst, 0, dst)
}

func (u *ALU) runSNOTU32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	dst := ^src0
	state.WriteOperand(inst.Dst, 0, dst)
	if dst != 0 {
		state.SetSCC(1)
	}
}

func (u *ALU) runSBREVB32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	dst := uint32(0)
	for i := 0; i < 32; i++ {
		bit := uint32(1 << (31 - i))
		bit = uint32(src0) & bit
		bit = bit >> (31 - i)
		bit = bit << i
		dst = dst | bit
	}
	state.WriteOperand(inst.Dst, 0, uint64(dst))
}

func (u *ALU) runSGETPCB64(state emu.InstEmuState) {
	inst := state.Inst()
	pc := state.PC()
	state.WriteOperand(inst.Dst, 0, pc+4)
}

func (u *ALU) runSBCNT0I32B32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := uint32(state.ReadOperand(inst.Src0, 0))
	result := uint32(bits.OnesCount32(^src0))
	state.WriteOperand(inst.Dst, 0, uint64(result))
	if result != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSBCNT0I32B64(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	result := uint32(bits.OnesCount64(^src0))
	state.WriteOperand(inst.Dst, 0, uint64(result))
	if result != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSBCNT1I32B32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := uint32(state.ReadOperand(inst.Src0, 0))
	result := uint32(bits.OnesCount32(src0))
	state.WriteOperand(inst.Dst, 0, uint64(result))
	if result != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSBCNT1I32B64(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	result := uint32(bits.OnesCount64(src0))
	state.WriteOperand(inst.Dst, 0, uint64(result))
	if result != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSANDSAVEEXECB64(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	exec := state.EXEC()
	state.WriteOperand(inst.Dst, 0, exec)
	exec = src0 & exec
	state.SetEXEC(exec)
	if exec != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSORSAVEEXECB64(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	exec := state.EXEC()
	state.WriteOperand(inst.Dst, 0, exec)
	exec = src0 | exec
	state.SetEXEC(exec)
	if exec != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSXORSAVEEXECB64(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	exec := state.EXEC()
	state.WriteOperand(inst.Dst, 0, exec)
	exec = src0 ^ exec
	state.SetEXEC(exec)
	if exec != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSANDN2SAVEEXECB64(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	exec := state.EXEC()
	state.WriteOperand(inst.Dst, 0, exec)
	exec = src0 & (^exec)
	state.SetEXEC(exec)
	if exec != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSORN2SAVEEXECB64(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	exec := state.EXEC()
	state.WriteOperand(inst.Dst, 0, exec)
	exec = src0 | (^exec)
	state.SetEXEC(exec)
	if exec != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSNANDSAVEEXECB64(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	exec := state.EXEC()
	state.WriteOperand(inst.Dst, 0, exec)
	exec = ^(src0 & exec)
	state.SetEXEC(exec)
	if exec != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSNORSAVEEXECB64(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	exec := state.EXEC()
	state.WriteOperand(inst.Dst, 0, exec)
	exec = ^(src0 | exec)
	state.SetEXEC(exec)
	if exec != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSNXORSAVEEXECB64(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	exec := state.EXEC()
	state.WriteOperand(inst.Dst, 0, exec)
	exec = ^(src0 ^ exec)
	state.SetEXEC(exec)
	if exec != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSABSI32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := asInt32(uint32(state.ReadOperand(inst.Src0, 0)))
	var result int32
	if src0 < 0 {
		result = -src0
	} else {
		result = src0
	}
	state.WriteOperand(inst.Dst, 0, uint64(uint32(result)))
	if result != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSCvtF32I32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	dst := math.Float32bits(float32(int32(uint32(src0))))
	state.WriteOperand(inst.Dst, 0, uint64(dst))
}

func (u *ALU) runSCvtF32U32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	dst := math.Float32bits(float32(uint32(src0)))
	state.WriteOperand(inst.Dst, 0, uint64(dst))
}

func (u *ALU) runSCvtI32F32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	dst := uint32(int32(math.Float32frombits(uint32(src0))))
	state.WriteOperand(inst.Dst, 0, uint64(dst))
}

func (u *ALU) runSCvtU32F32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	dst := uint32(math.Float32frombits(uint32(src0)))
	state.WriteOperand(inst.Dst, 0, uint64(dst))
}
