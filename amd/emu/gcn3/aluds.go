package gcn3

import (
	"log"

	"github.com/sarchlab/mgpusim/v5/amd/emu"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

func dsSingleAddrOffset(inst *insts.Inst) uint32 {
	// decodeDS already folds single-address {offset1, offset0} into Offset0.
	return inst.Offset0
}

func (u *ALU) runDS(state emu.InstEmuState) {
	switch dsInstName(state.Inst()) {
	case "ds_write_b32":
		u.runDSWRITEB32(state)
	case "ds_write2_b32":
		u.runDSWRITE2B32(state)
	case "ds_write_b8":
		u.runDSWRITEB8(state)
	case "ds_store_b16":
		u.runDSWRITEB16(state)
	case "ds_store_b16_d16_hi":
		u.runDSWRITEB16D16HI(state)
	case "ds_read_b32":
		u.runDSREADB32(state)
	case "ds_read2_b32":
		u.runDSREAD2B32(state)
	case "ds_write2_b64":
		u.runDSWRITE2B64(state)
	case "ds_read_b64":
		u.runDSREADB64(state)
	case "ds_read2_b64":
		u.runDSREAD2B64(state)
	case "ds_store_b128", "ds_write_b128":
		u.runDSWRITEB128(state)
	case "ds_load_b128", "ds_read_b128":
		u.runDSREADB128(state)
	default:
		inst := state.Inst()
		log.Panicf("Opcode %d for DS format is not implemented", inst.Opcode)
	}
}

var dsSemanticNames = map[insts.Opcode]string{
	13:  "ds_write_b32",
	14:  "ds_write2_b32",
	30:  "ds_write_b8",
	54:  "ds_read_b32",
	55:  "ds_read2_b32",
	78:  "ds_write2_b64",
	118: "ds_read_b64",
	119: "ds_read2_b64",
	223: "ds_store_b128",
	255: "ds_load_b128",
}

func dsInstName(inst *insts.Inst) string {
	if inst.InstName != "" {
		return inst.InstName
	}

	return dsSemanticNames[inst.Opcode]
}

func (u *ALU) runDSWRITEB32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	lds := u.LDS()

	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr0 := uint32(state.ReadOperand(inst.Addr, i)) + dsSingleAddrOffset(inst)
		data := state.ReadOperandBytes(inst.Data, i, 4)
		copy(lds[addr0:addr0+4], data)
	}
}

func (u *ALU) runDSWRITE2B32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	lds := u.LDS()

	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr0 := uint32(state.ReadOperand(inst.Addr, i)) + inst.Offset0*4
		data0 := state.ReadOperandBytes(inst.Data, i, 4)
		copy(lds[addr0:addr0+4], data0)

		addr1 := uint32(state.ReadOperand(inst.Addr, i)) + inst.Offset1*4
		data1 := state.ReadOperandBytes(inst.Data1, i, 4)
		copy(lds[addr1:addr1+4], data1)
	}
}

func (u *ALU) runDSWRITEB8(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	lds := u.LDS()

	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr0 := uint32(state.ReadOperand(inst.Addr, i)) + dsSingleAddrOffset(inst)
		data := state.ReadOperandBytes(inst.Data, i, 1)
		lds[addr0] = data[0]
	}
}

func (u *ALU) runDSWRITEB16(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	lds := u.LDS()

	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr := uint32(state.ReadOperand(inst.Addr, i)) + dsSingleAddrOffset(inst)
		data := state.ReadOperandBytes(inst.Data, i, 2)
		copy(lds[addr:addr+2], data)
	}
}

func (u *ALU) runDSWRITEB16D16HI(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	lds := u.LDS()

	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr := uint32(state.ReadOperand(inst.Addr, i)) + dsSingleAddrOffset(inst)
		data := state.ReadOperandBytes(inst.Data, i, 4)
		copy(lds[addr:addr+2], data[2:4])
	}
}

func (u *ALU) runDSREADB32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	lds := u.LDS()

	var buf [4]byte
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr0 := uint32(state.ReadOperand(inst.Addr, i)) + dsSingleAddrOffset(inst)
		copy(buf[:], lds[addr0:addr0+4])
		state.WriteOperandBytes(inst.Dst, i, buf[:])
	}
}

func (u *ALU) runDSREAD2B32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	lds := u.LDS()

	var buf [8]byte
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr0 := uint32(state.ReadOperand(inst.Addr, i)) + inst.Offset0*4
		addr1 := uint32(state.ReadOperand(inst.Addr, i)) + inst.Offset1*4

		copy(buf[0:4], lds[addr0:addr0+4])
		copy(buf[4:8], lds[addr1:addr1+4])
		state.WriteOperandBytes(inst.Dst, i, buf[:])
	}
}

func (u *ALU) runDSWRITE2B64(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	lds := u.LDS()

	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr0 := uint32(state.ReadOperand(inst.Addr, i)) + inst.Offset0*8
		data0 := state.ReadOperandBytes(inst.Data, i, 8)
		copy(lds[addr0:addr0+8], data0)

		addr1 := uint32(state.ReadOperand(inst.Addr, i)) + inst.Offset1*8
		data1 := state.ReadOperandBytes(inst.Data1, i, 8)
		copy(lds[addr1:addr1+8], data1)
	}
}

func (u *ALU) runDSREADB64(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	lds := u.LDS()

	var buf [8]byte
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr := uint32(state.ReadOperand(inst.Addr, i)) + dsSingleAddrOffset(inst)
		copy(buf[:], lds[addr:addr+8])
		state.WriteOperandBytes(inst.Dst, i, buf[:])
	}
}

func (u *ALU) runDSWRITEB128(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	lds := u.LDS()

	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr := uint32(state.ReadOperand(inst.Addr, i)) + dsSingleAddrOffset(inst)
		data := state.ReadOperandBytes(inst.Data, i, 16)
		copy(lds[addr:addr+16], data)
	}
}

func (u *ALU) runDSREADB128(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	lds := u.LDS()

	var buf [16]byte
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr := uint32(state.ReadOperand(inst.Addr, i)) + dsSingleAddrOffset(inst)
		copy(buf[:], lds[addr:addr+16])
		state.WriteOperandBytes(inst.Dst, i, buf[:])
	}
}

func (u *ALU) runDSREAD2B64(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	lds := u.LDS()

	var buf [16]byte
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr0 := uint32(state.ReadOperand(inst.Addr, i)) + inst.Offset0*8
		addr1 := uint32(state.ReadOperand(inst.Addr, i)) + inst.Offset1*8

		copy(buf[0:8], lds[addr0:addr0+8])
		copy(buf[8:16], lds[addr1:addr1+8])
		state.WriteOperandBytes(inst.Dst, i, buf[:])
	}
}
