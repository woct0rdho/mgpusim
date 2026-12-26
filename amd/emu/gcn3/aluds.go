package gcn3

import (
	"log"

	"github.com/sarchlab/mgpusim/v5/amd/emu"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

type dsOpKind int

const (
	dsSingle dsOpKind = iota
	dsTwoAddr
	dsTwoAddrStride64
)

//nolint:funlen // DS decode and LDS address setup stay together for all widths.
func (u *ALU) runDS(state emu.InstEmuState) {
	switch dsInstName(state.Inst()) {
	case "ds_store_b32", "ds_write_b32":
		u.runDSStore(state, 4, dsSingle)
	case "ds_store_b64", "ds_write_b64":
		u.runDSStore(state, 8, dsSingle)
	case "ds_store_b96", "ds_write_b96":
		u.runDSStore(state, 12, dsSingle)
	case "ds_store_b128", "ds_write_b128":
		u.runDSStore(state, 16, dsSingle)
	case "ds_store_b8", "ds_write_b8":
		u.runDSStore(state, 1, dsSingle)
	case "ds_store_b16", "ds_write_b16":
		u.runDSStore(state, 2, dsSingle)
	case "ds_store_b8_d16_hi":
		u.runDSStoreHi(state, 1)
	case "ds_store_b16_d16_hi":
		u.runDSStoreHi(state, 2)
	case "ds_store_2addr_b32", "ds_write2_b32":
		u.runDSStore(state, 4, dsTwoAddr)
	case "ds_store_2addr_stride64_b32", "ds_write2st64_b32":
		u.runDSStore(state, 4, dsTwoAddrStride64)
	case "ds_store_2addr_b64", "ds_write2_b64":
		u.runDSStore(state, 8, dsTwoAddr)
	case "ds_store_2addr_stride64_b64", "ds_write2st64_b64":
		u.runDSStore(state, 8, dsTwoAddrStride64)
	case "ds_load_b32", "ds_read_b32":
		u.runDSLoad(state, 4, dsSingle)
	case "ds_load_b64", "ds_read_b64":
		u.runDSLoad(state, 8, dsSingle)
	case "ds_load_b96", "ds_read_b96":
		u.runDSLoad(state, 12, dsSingle)
	case "ds_load_b128", "ds_read_b128":
		u.runDSLoad(state, 16, dsSingle)
	case "ds_load_2addr_b32", "ds_read2_b32":
		u.runDSLoad(state, 4, dsTwoAddr)
	case "ds_load_2addr_stride64_b32", "ds_read2st64_b32":
		u.runDSLoad(state, 4, dsTwoAddrStride64)
	case "ds_load_2addr_b64", "ds_read2_b64":
		u.runDSLoad(state, 8, dsTwoAddr)
	case "ds_load_2addr_stride64_b64", "ds_read2st64_b64":
		u.runDSLoad(state, 8, dsTwoAddrStride64)
	case "ds_load_u8", "ds_load_u8_d16", "ds_load_u8_d16_hi":
		u.runDSLoadSmall(state, 1, false, dsInstName(state.Inst()) == "ds_load_u8_d16_hi")
	case "ds_load_i8", "ds_load_i8_d16", "ds_load_i8_d16_hi":
		u.runDSLoadSmall(state, 1, true, dsInstName(state.Inst()) == "ds_load_i8_d16_hi")
	case "ds_load_u16", "ds_load_u16_d16", "ds_load_u16_d16_hi":
		u.runDSLoadSmall(state, 2, false, dsInstName(state.Inst()) == "ds_load_u16_d16_hi")
	case "ds_load_i16", "ds_load_i16_d16", "ds_load_i16_d16_hi":
		u.runDSLoadSmall(state, 2, true, dsInstName(state.Inst()) == "ds_load_i16_d16_hi")
	default:
		inst := state.Inst()
		log.Panicf("Opcode %d (%s) for DS format is not implemented",
			inst.Opcode, dsInstName(inst))
	}
}

var dsSemanticNames = map[insts.Opcode]string{
	13:  "ds_store_b32",
	14:  "ds_store_2addr_b32",
	15:  "ds_store_2addr_stride64_b32",
	30:  "ds_store_b8",
	31:  "ds_store_b16",
	54:  "ds_load_b32",
	55:  "ds_load_2addr_b32",
	56:  "ds_load_2addr_stride64_b32",
	57:  "ds_load_i8",
	58:  "ds_load_u8",
	59:  "ds_load_i16",
	60:  "ds_load_u16",
	77:  "ds_store_b64",
	78:  "ds_store_2addr_b64",
	79:  "ds_store_2addr_stride64_b64",
	118: "ds_load_b64",
	119: "ds_load_2addr_b64",
	120: "ds_load_2addr_stride64_b64",
	160: "ds_store_b8_d16_hi",
	161: "ds_store_b16_d16_hi",
	162: "ds_load_u8_d16",
	163: "ds_load_u8_d16_hi",
	164: "ds_load_i8_d16",
	165: "ds_load_i8_d16_hi",
	166: "ds_load_u16_d16",
	167: "ds_load_u16_d16_hi",
	222: "ds_store_b96",
	223: "ds_store_b128",
	254: "ds_load_b96",
	255: "ds_load_b128",
}

func dsInstName(inst *insts.Inst) string {
	if inst.InstName != "" {
		return inst.InstName
	}
	return dsSemanticNames[inst.Opcode]
}

func dsAddrOffset(inst *insts.Inst, width int, kind dsOpKind) uint32 {
	switch kind {
	case dsTwoAddr:
		return inst.Offset0 * uint32(width)
	case dsTwoAddrStride64:
		return inst.Offset0 * uint32(width*64)
	default:
		return inst.Offset0
	}
}

func dsSecondOffset(inst *insts.Inst, width int, kind dsOpKind) uint32 {
	if kind == dsTwoAddrStride64 {
		return inst.Offset1 * uint32(width*64)
	}
	return inst.Offset1 * uint32(width)
}

func (u *ALU) runDSStore(state emu.InstEmuState, width int, kind dsOpKind) {
	inst := state.Inst()
	lds := u.LDS()
	forEachExecLane(state, func(lane int) {
		base := uint32(state.ReadOperand(inst.Addr, lane))
		addr0 := base + dsAddrOffset(inst, width, kind)
		data0 := state.ReadOperandBytes(inst.Data, lane, width)
		copy(lds[addr0:addr0+uint32(width)], data0)
		if kind != dsSingle {
			addr1 := base + dsSecondOffset(inst, width, kind)
			data1 := state.ReadOperandBytes(inst.Data1, lane, width)
			copy(lds[addr1:addr1+uint32(width)], data1)
		}
	})
}

func (u *ALU) runDSStoreHi(state emu.InstEmuState, width int) {
	inst := state.Inst()
	lds := u.LDS()
	forEachExecLane(state, func(lane int) {
		base := uint32(state.ReadOperand(inst.Addr, lane))
		addr := base + inst.Offset0
		data := state.ReadOperandBytes(inst.Data, lane, 4)
		if width == 1 {
			lds[addr] = data[2]
			return
		}
		copy(lds[addr:addr+2], data[2:4])
	})
}

func (u *ALU) runDSLoad(state emu.InstEmuState, width int, kind dsOpKind) {
	inst := state.Inst()
	lds := u.LDS()
	forEachExecLane(state, func(lane int) {
		base := uint32(state.ReadOperand(inst.Addr, lane))
		if kind == dsSingle {
			addr := base + inst.Offset0
			buf := make([]byte, width)
			copy(buf, lds[addr:addr+uint32(width)])
			state.WriteOperandBytes(inst.Dst, lane, buf)
			return
		}
		buf := make([]byte, width*2)
		addr0 := base + dsAddrOffset(inst, width, kind)
		copy(buf[0:width], lds[addr0:addr0+uint32(width)])
		addr1 := base + dsSecondOffset(inst, width, kind)
		copy(buf[width:2*width], lds[addr1:addr1+uint32(width)])
		state.WriteOperandBytes(inst.Dst, lane, buf)
	})
}

func (u *ALU) runDSLoadSmall(state emu.InstEmuState, width int, signed, hi bool) {
	inst := state.Inst()
	lds := u.LDS()
	forEachExecLane(state, func(lane int) {
		addr := uint32(state.ReadOperand(inst.Addr, lane)) + inst.Offset0
		var value uint32
		if width == 1 {
			value = uint32(lds[addr])
			if signed {
				value = uint32(int32(int8(value)))
			}
		} else {
			value = uint32(lds[addr]) | uint32(lds[addr+1])<<8
			if signed {
				value = uint32(int32(int16(value)))
			}
		}
		if !hi {
			state.WriteOperand(inst.Dst, lane, uint64(value))
			return
		}
		old := uint32(state.ReadOperand(inst.Dst, lane))
		if width == 1 {
			value = old&0x00ff00ff | (value&0xff)<<8
		} else {
			value = old&0x0000ffff | value<<16
		}
		state.WriteOperand(inst.Dst, lane, uint64(value))
	})
}
