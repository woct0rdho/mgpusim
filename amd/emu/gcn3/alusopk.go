package gcn3

import (
	"log"

	"github.com/sarchlab/mgpusim/v5/amd/emu"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

func (u *ALU) runSOPK(state emu.InstEmuState) {
	switch sopkInstName(state.Inst()) {
	case "s_movk_i32":
		u.runSMOVKI32(state)
	case "s_getreg_b32":
		u.runSGETREGB32(state)
	case "s_cmovk_i32":
		u.runSCMOVKI32(state)
	case "s_cmpk_eq_i32":
		u.runSCMPKI32(state, func(a, b int32) bool { return a == b })
	case "s_cmpk_lg_i32":
		u.runSCMPKI32(state, func(a, b int32) bool { return a != b })
	case "s_cmpk_gt_i32":
		u.runSCMPKI32(state, func(a, b int32) bool { return a > b })
	case "s_cmpk_ge_i32":
		u.runSCMPKI32(state, func(a, b int32) bool { return a >= b })
	case "s_cmpk_lt_i32":
		u.runSCMPKI32(state, func(a, b int32) bool { return a < b })
	case "s_cmpk_le_i32":
		u.runSCMPKI32(state, func(a, b int32) bool { return a <= b })
	case "s_cmpk_eq_u32":
		u.runSCMPKU32(state, func(a, b uint32) bool { return a == b })
	case "s_cmpk_lg_u32":
		u.runSCMPKU32(state, func(a, b uint32) bool { return a != b })
	case "s_cmpk_gt_u32":
		u.runSCMPKU32(state, func(a, b uint32) bool { return a > b })
	case "s_cmpk_ge_u32":
		u.runSCMPKU32(state, func(a, b uint32) bool { return a >= b })
	case "s_cmpk_lt_u32":
		u.runSCMPKU32(state, func(a, b uint32) bool { return a < b })
	case "s_cmpk_le_u32":
		u.runSCMPKU32(state, func(a, b uint32) bool { return a <= b })
	case "s_addk_i32":
		u.runSADDKI32(state)
	case "s_mulk_i32":
		u.runSMULKI32(state)
	case "s_waitcnt_vscnt", "s_waitcnt_vmcnt", "s_waitcnt_expcnt", "s_waitcnt_lgkmcnt":
		return
	default:
		inst := state.Inst()
		log.Panicf("Opcode %d for SOPK format is not implemented", inst.Opcode)
	}
}

var sopkSemanticNames = map[insts.Opcode]string{
	0:  "s_movk_i32",
	1:  "s_cmovk_i32",
	2:  "s_cmpk_eq_i32",
	3:  "s_cmpk_lg_i32",
	14: "s_addk_i32",
	15: "s_mulk_i32",
	17: "s_getreg_b32",
}

func sopkInstName(inst *insts.Inst) string {
	if inst.InstName != "" {
		return inst.InstName
	}

	return sopkSemanticNames[inst.Opcode]
}

func (u *ALU) runSMOVKI32(state emu.InstEmuState) {
	inst := state.Inst()
	imm := asInt16(uint16(state.ReadOperand(inst.SImm16, 0) & 0xffff))
	state.WriteOperand(inst.Dst, 0, uint64(imm))
}

func (u *ALU) runSGETREGB32(state emu.InstEmuState) {
	inst := state.Inst()
	raw := uint32(state.ReadOperand(inst.SImm16, 0))
	regID := raw & 0x3f
	offset := (raw >> 6) & 0x1f
	size := ((raw >> 11) & 0x1f) + 1

	var value uint32
	if hw, ok := state.(emu.HWIDState); ok {
		switch regID {
		case 23:
			value = hw.HardwareID1()
		case 24:
			value = hw.HardwareID2()
		}
	}
	if regID == 29 {
		if sc, ok := state.(emu.ShaderCycleState); ok {
			value = sc.ShaderCycles()
		}
	}

	value >>= offset
	if size < 32 {
		value &= (1 << size) - 1
	}

	state.WriteOperand(inst.Dst, 0, uint64(value))
}

func (u *ALU) runSCMOVKI32(state emu.InstEmuState) {
	inst := state.Inst()
	if state.SCC() == 1 {
		imm := asInt16(uint16(state.ReadOperand(inst.SImm16, 0) & 0xffff))
		state.WriteOperand(inst.Dst, 0, uint64(imm))
	}
}

func (u *ALU) runSCMPKI32(state emu.InstEmuState, cmp func(int32, int32) bool) {
	inst := state.Inst()
	imm := int32(asInt16(uint16(state.ReadOperand(inst.SImm16, 0) & 0xffff)))
	dst := asInt32(uint32(state.ReadOperand(inst.Dst, 0)))
	if cmp(dst, imm) {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSCMPKU32(state emu.InstEmuState, cmp func(uint32, uint32) bool) {
	inst := state.Inst()
	imm := uint32(state.ReadOperand(inst.SImm16, 0) & 0xffff)
	dst := uint32(state.ReadOperand(inst.Dst, 0))
	if cmp(dst, imm) {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSADDKI32(state emu.InstEmuState) {
	inst := state.Inst()
	imm := asInt16(uint16(state.ReadOperand(inst.SImm16, 0) & 0xffff))
	dst := asInt32(uint32(state.ReadOperand(inst.Dst, 0)))
	res := dst + int32(imm)
	state.WriteOperand(inst.Dst, 0, int64ToBits(int64(res)))

	if dst >= 0 == (imm >= 0) && (res >= 0) != (dst >= 0) {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSMULKI32(state emu.InstEmuState) {
	inst := state.Inst()
	imm := asInt16(uint16(state.ReadOperand(inst.SImm16, 0) & 0xffff))
	dst := asInt32(uint32(state.ReadOperand(inst.Dst, 0)))

	state.WriteOperand(inst.Dst, 0, int64ToBits(int64(int32(imm)*dst)))
}
