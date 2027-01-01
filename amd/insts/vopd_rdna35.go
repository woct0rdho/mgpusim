package insts

import (
	"encoding/binary"
	"errors"
	"fmt"
)

var rdna35VOPDXInstNames = map[int]string{
	0:  "v_dual_fmac_f32",
	1:  "v_dual_fmaak_f32",
	2:  "v_dual_fmamk_f32",
	3:  "v_dual_mul_f32",
	4:  "v_dual_add_f32",
	5:  "v_dual_sub_f32",
	6:  "v_dual_subrev_f32",
	7:  "v_dual_mul_dx9_zero_f32",
	8:  "v_dual_mov_b32",
	9:  "v_dual_cndmask_b32",
	10: "v_dual_max_f32",
	11: "v_dual_min_f32",
}

var rdna35VOPDYInstNames = map[int]string{
	0:  "v_dual_fmac_f32",
	1:  "v_dual_fmaak_f32",
	2:  "v_dual_fmamk_f32",
	3:  "v_dual_mul_f32",
	4:  "v_dual_add_f32",
	5:  "v_dual_sub_f32",
	6:  "v_dual_subrev_f32",
	7:  "v_dual_mul_dx9_zero_f32",
	8:  "v_dual_mov_b32",
	9:  "v_dual_cndmask_b32",
	10: "v_dual_max_f32",
	11: "v_dual_min_f32",
	16: "v_dual_add_nc_u32",
	17: "v_dual_lshlrev_b32",
	18: "v_dual_and_b32",
}

//nolint:funlen
func (d *Disassembler) decodeVOPD(inst *Inst, buf []byte) error {
	if len(buf) < 8 {
		return errors.New("no enough bytes")
	}

	bytesLo := binary.LittleEndian.Uint32(buf)
	bytesHi := binary.LittleEndian.Uint32(buf[4:8])

	inst.VOPDXOpcode = int(extractBits(bytesLo, 22, 25))
	inst.VOPDYOpcode = int(extractBits(bytesLo, 17, 21))

	var ok bool
	inst.VOPDXInstName, ok = rdna35VOPDXInstNames[inst.VOPDXOpcode]
	if !ok {
		return fmt.Errorf("unsupported RDNA35 VOPD X opcode %d", inst.VOPDXOpcode)
	}

	inst.VOPDYInstName, ok = rdna35VOPDYInstNames[inst.VOPDYOpcode]
	if !ok {
		return fmt.Errorf("unsupported RDNA35 VOPD Y opcode %d", inst.VOPDYOpcode)
	}

	var err error
	inst.VOPDSrc0X, err = d.getOperand(uint16(extractBits(bytesLo, 0, 8)))
	if err != nil {
		return err
	}
	inst.VOPDSrc1X = NewVRegOperand(
		int(extractBits(bytesLo, 9, 16)),
		int(extractBits(bytesLo, 9, 16)),
		1,
	)
	dstXIndex := int(extractBits(bytesHi, 24, 31))
	inst.VOPDDstX = NewVRegOperand(dstXIndex, dstXIndex, 1)

	inst.VOPDSrc0Y, err = d.getOperand(uint16(extractBits(bytesHi, 0, 8)))
	if err != nil {
		return err
	}
	inst.VOPDSrc1Y = NewVRegOperand(
		int(extractBits(bytesHi, 9, 16)),
		int(extractBits(bytesHi, 9, 16)),
		1,
	)
	dstYHighBits := int(extractBits(bytesHi, 17, 23))
	dstYIndex := dstYHighBits<<1 | ((dstXIndex ^ 1) & 1)
	inst.VOPDDstY = NewVRegOperand(dstYIndex, dstYIndex, 1)

	needsLiteral := inst.VOPDSrc0X.OperandType == LiteralConstant ||
		inst.VOPDSrc0Y.OperandType == LiteralConstant ||
		inst.VOPDXOpcode == 1 || inst.VOPDXOpcode == 2 ||
		inst.VOPDYOpcode == 1 || inst.VOPDYOpcode == 2
	if needsLiteral {
		if len(buf) < 12 {
			return errors.New("no enough bytes")
		}

		inst.ByteSize += 4
		literal := binary.LittleEndian.Uint32(buf[8:12])
		if inst.VOPDSrc0X.OperandType == LiteralConstant {
			inst.VOPDSrc0X.LiteralConstant = literal
		}
		if inst.VOPDSrc0Y.OperandType == LiteralConstant {
			inst.VOPDSrc0Y.LiteralConstant = literal
		}
		if inst.VOPDXOpcode == 1 || inst.VOPDXOpcode == 2 ||
			inst.VOPDYOpcode == 1 || inst.VOPDYOpcode == 2 {
			inst.Src2 = &Operand{OperandType: LiteralConstant, LiteralConstant: literal}
		}
	}

	return nil
}
