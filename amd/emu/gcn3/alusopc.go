package gcn3

import (
	"log"

	"github.com/sarchlab/mgpusim/v5/amd/emu"
)

//nolint:gocyclo,funlen
func (u *ALU) runSOPC(state emu.InstEmuState) {
	inst := state.Inst()
	if inst.InstName == "s_cmp_lg_u64" {
		u.runSCMPLGU64(state)
		return
	}

	switch inst.Opcode {
	case 0:
		u.runSCMPEQU32(state)
	case 1:
		u.runSCMPLGU32(state)
	case 2:
		u.runSCMPGTI32(state)
	case 3:
		u.runSCMPGEI32(state)
	case 4:
		u.runSCMPLTI32(state)
	case 5:
		u.runSCMPLEI32(state)
	case 6:
		u.runSCMPEQU32(state)
	case 7:
		u.runSCMPLGU32(state)
	case 8:
		u.runSCMPGTU32(state)
	case 9:
		u.runSCMPGEU32(state)
	case 10:
		u.runSCMPLTU32(state)
	case 11:
		u.runSCMPLEU32(state)
	case 12:
		u.runSBITCMP0B32(state)
	case 13:
		u.runSBITCMP1B32(state)
	case 14:
		u.runSBITCMP0B64(state)
	case 15:
		u.runSBITCMP1B64(state)
	case 16:
		u.runSCMPEQU64(state)
	case 17:
		u.runSCMPLGU64(state)
	default:
		log.Panicf("Opcode %d for SOPC format is not implemented", inst.Opcode)
	}
}

func (u *ALU) runSCMPGTI32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := asInt32(uint32(state.ReadOperand(inst.Src0, 0)))
	src1 := asInt32(uint32(state.ReadOperand(inst.Src1, 0)))
	if src0 > src1 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSCMPLTI32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := asInt32(uint32(state.ReadOperand(inst.Src0, 0)))
	src1 := asInt32(uint32(state.ReadOperand(inst.Src1, 0)))
	if src0 < src1 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSCMPLEI32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := asInt32(uint32(state.ReadOperand(inst.Src0, 0)))
	src1 := asInt32(uint32(state.ReadOperand(inst.Src1, 0)))
	if src0 <= src1 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSCMPGEI32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := asInt32(uint32(state.ReadOperand(inst.Src0, 0)))
	src1 := asInt32(uint32(state.ReadOperand(inst.Src1, 0)))
	if src0 >= src1 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSCMPEQU32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := uint32(state.ReadOperand(inst.Src0, 0))
	src1 := uint32(state.ReadOperand(inst.Src1, 0))
	if src0 == src1 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSCMPEQU64(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	src1 := state.ReadOperand(inst.Src1, 0)
	if src0 == src1 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSCMPLGU64(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	src1 := state.ReadOperand(inst.Src1, 0)
	if src0 != src1 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSCMPLGU32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := uint32(state.ReadOperand(inst.Src0, 0))
	src1 := uint32(state.ReadOperand(inst.Src1, 0))
	if src0 != src1 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSCMPGTU32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := uint32(state.ReadOperand(inst.Src0, 0))
	src1 := uint32(state.ReadOperand(inst.Src1, 0))
	if src0 > src1 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSCMPLTU32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := uint32(state.ReadOperand(inst.Src0, 0))
	src1 := uint32(state.ReadOperand(inst.Src1, 0))
	if src0 < src1 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSCMPGEU32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := uint32(state.ReadOperand(inst.Src0, 0))
	src1 := uint32(state.ReadOperand(inst.Src1, 0))
	if src0 >= src1 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSCMPLEU32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := uint32(state.ReadOperand(inst.Src0, 0))
	src1 := uint32(state.ReadOperand(inst.Src1, 0))
	if src0 <= src1 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSBITCMP0B32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := uint32(state.ReadOperand(inst.Src0, 0))
	bit := uint32(state.ReadOperand(inst.Src1, 0)) & 31
	if (src0 & (uint32(1) << bit)) == 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSBITCMP1B32(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := uint32(state.ReadOperand(inst.Src0, 0))
	bit := uint32(state.ReadOperand(inst.Src1, 0)) & 31
	if (src0 & (uint32(1) << bit)) != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSBITCMP0B64(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	bit := state.ReadOperand(inst.Src1, 0) & 63
	if (src0 & (uint64(1) << bit)) == 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}

func (u *ALU) runSBITCMP1B64(state emu.InstEmuState) {
	inst := state.Inst()
	src0 := state.ReadOperand(inst.Src0, 0)
	bit := state.ReadOperand(inst.Src1, 0) & 63
	if (src0 & (uint64(1) << bit)) != 0 {
		state.SetSCC(1)
	} else {
		state.SetSCC(0)
	}
}
