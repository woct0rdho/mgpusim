package gcn3

import (
	"log"
	"math"

	"github.com/sarchlab/mgpusim/v5/amd/bitops"
	"github.com/sarchlab/mgpusim/v5/amd/emu"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

//nolint:gocyclo,funlen
func (u *ALU) runVOP2(state emu.InstEmuState) {
	switch vop2InstName(state.Inst()) {
	case "v_cndmask_b32_e32":
		u.runVCNDMASKB32(state)
	case "v_add_f32_e32":
		u.runVADDF32(state)
	case "v_sub_f32_e32":
		u.runVSUBF32(state)
	case "v_subrev_f32_e32":
		u.runVSUBREVF32(state)
	case "v_mul_legacy_f32", "v_mul_f32_e32":
		u.runVMULF32(state)
	case "v_mul_i32_i24_e32":
		u.runVMULI32I24(state)
	case "v_mul_u32_u24_e32":
		u.runVMULU32U24(state)
	case "v_mul_hi_u32_u24":
		u.runVMULHIU32U24(state)
	case "v_min_f32_e32":
		u.runVMINF32(state)
	case "v_max_f32_e32":
		u.runVMAXF32(state)
	case "v_min_i32_e32":
		u.runVMINI32(state)
	case "v_max_i32_e32":
		u.runVMAXI32(state)
	case "v_min_u32_e32":
		u.runVMINU32(state)
	case "v_max_u32_e32":
		u.runVMAXU32(state)
	case "v_lshrrev_b32_e32":
		u.runVLSHRREVB32(state)
	case "v_ashrrev_i32_e32":
		u.runVASHRREVI32(state)
	case "v_lshlrev_b32_e32":
		u.runVLSHLREVB32(state)
	case "v_and_b32_e32":
		u.runVANDB32(state)
	case "v_or_b32_e32":
		u.runVORB32(state)
	case "v_xor_b32_e32":
		u.runVXORB32(state)
	case "v_mac_f32_e32":
		u.runVMACF32(state)
	case "v_madak_f32", "v_fmaak_f32":
		u.runVMADAKF32(state)
	case "v_madmk_f32", "v_fmamk_f32":
		u.runVMADMKF32(state)
	case "v_add_u32_e32":
		u.runVADDI32(state)
	case "v_sub_u32_e32":
		u.runVSUBI32(state)
	case "v_subrev_u32_e32":
		u.runVSUBREVI32(state)
	case "v_addc_u32_e32", "v_add_co_ci_u32_e32":
		u.runVADDCU32(state)
	case "v_subb_u32_e32":
		u.runVSUBBU32(state)
	case "v_subbrev_u32":
		u.runVSUBBREVU32(state)
	case "v_lshlrev_b16_e32":
		u.runVLSHLREVB16(state)
	case "v_add_nc_u32_e32":
		u.runVADDNCU32(state)
	case "v_sub_nc_u32_e32":
		u.runVSUBNCU32(state)
	case "v_subrev_nc_u32_e32":
		u.runVSUBREVNCU32(state)
	case "v_cvt_pk_rtz_f16_f32_e32":
		u.runVCVTPKRTZF16F32(state)
	default:
		inst := state.Inst()
		log.Panicf("Opcode %d for VOP2 format (%s) is not implemented",
			inst.Opcode, insts.NewInstPrinter(nil).Print(inst))
	}
}

var vop2SemanticNames = map[insts.Opcode]string{
	0:  "v_cndmask_b32_e32",
	1:  "v_add_f32_e32",
	2:  "v_sub_f32_e32",
	3:  "v_subrev_f32_e32",
	4:  "v_mul_legacy_f32",
	5:  "v_mul_f32_e32",
	6:  "v_mul_i32_i24_e32",
	8:  "v_mul_u32_u24_e32",
	9:  "v_mul_hi_u32_u24",
	10: "v_min_f32_e32",
	11: "v_max_f32_e32",
	12: "v_min_i32_e32",
	13: "v_max_i32_e32",
	14: "v_min_u32_e32",
	15: "v_max_u32_e32",
	16: "v_lshrrev_b32_e32",
	17: "v_ashrrev_i32_e32",
	18: "v_lshlrev_b32_e32",
	19: "v_and_b32_e32",
	20: "v_or_b32_e32",
	21: "v_xor_b32_e32",
	22: "v_mac_f32_e32",
	24: "v_madak_f32",
	25: "v_add_u32_e32",
	26: "v_sub_u32_e32",
	27: "v_subrev_u32_e32",
	28: "v_addc_u32_e32",
	29: "v_subb_u32_e32",
	30: "v_subbrev_u32",
	42: "v_lshlrev_b16_e32",
	52: "v_add_u32_e32",
	53: "v_sub_u32_e32",
	54: "v_subrev_u32_e32",
}

func vop2InstName(inst *insts.Inst) string {
	if inst.InstName != "" {
		return inst.InstName
	}

	return vop2SemanticNames[inst.Opcode]
}

func (u *ALU) runVCNDMASKB32(state emu.InstEmuState) {
	inst := state.Inst()
	if !inst.IsSdwa {
		exec := state.EXEC()
		vcc := state.VCC()
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}

			if vcc&(1<<uint(i)) != 0 {
				state.WriteOperand(inst.Dst, i, state.ReadOperand(inst.Src1, i))
			} else {
				state.WriteOperand(inst.Dst, i, state.ReadOperand(inst.Src0, i))
			}
		}
	} else {
		log.Panicf("SDWA for VOP2 instruction opcode %d not implemented \n", inst.Opcode)
	}
}

func (u *ALU) runVADDF32(state emu.InstEmuState) {
	inst := state.Inst()
	if !inst.IsSdwa {
		exec := state.EXEC()
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}

			src0 := math.Float32frombits(uint32(state.ReadOperand(inst.Src0, i)))
			src1 := math.Float32frombits(uint32(state.ReadOperand(inst.Src1, i)))
			dst := src0 + src1
			state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(dst)))
		}
	} else {
		log.Panicf("SDWA for VOP2 instruction opcode  %d not implemented \n", inst.Opcode)
	}
}

func (u *ALU) runVSUBF32(state emu.InstEmuState) {
	inst := state.Inst()
	if !inst.IsSdwa {
		exec := state.EXEC()
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}

			src0 := math.Float32frombits(uint32(state.ReadOperand(inst.Src0, i)))
			src1 := math.Float32frombits(uint32(state.ReadOperand(inst.Src1, i)))
			dst := src0 - src1
			state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(dst)))
		}
	} else {
		log.Panicf("SDWA for VOP2 instruction opcode  %d not implemented \n", inst.Opcode)
	}
}

func (u *ALU) runVSUBREVF32(state emu.InstEmuState) {
	inst := state.Inst()
	if !inst.IsSdwa {
		exec := state.EXEC()
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}

			src0 := math.Float32frombits(uint32(state.ReadOperand(inst.Src0, i)))
			src1 := math.Float32frombits(uint32(state.ReadOperand(inst.Src1, i)))
			dst := src1 - src0
			state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(dst)))
		}
	} else {
		log.Panicf("SDWA for VOP2 instruction opcode  %d not implemented \n", inst.Opcode)
	}
}

func (u *ALU) runVMULF32(state emu.InstEmuState) {
	inst := state.Inst()
	if !inst.IsSdwa {
		exec := state.EXEC()
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}

			src0 := math.Float32frombits(uint32(state.ReadOperand(inst.Src0, i)))
			src1 := math.Float32frombits(uint32(state.ReadOperand(inst.Src1, i)))
			dst := src0 * src1
			state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(dst)))
		}
	} else {
		log.Panicf("SDWA for VOP2 instruction opcode %d not implemented \n", inst.Opcode)
	}
}

func (u *ALU) runVMULI32I24(state emu.InstEmuState) {
	inst := state.Inst()
	if !inst.IsSdwa {
		exec := state.EXEC()
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}

			src0 := int32(bitops.SignExt(
				bitops.ExtractBitsFromU64(state.ReadOperand(inst.Src0, i), 0, 23), 23))
			src1 := int32(bitops.SignExt(
				bitops.ExtractBitsFromU64(state.ReadOperand(inst.Src1, i), 0, 23), 23))

			dst := src0 * src1
			state.WriteOperand(inst.Dst, i, uint64(dst))
		}
	} else {
		log.Panicf("SDWA for VOP2 instruction opcode %d not implemented \n", inst.Opcode)
	}
}

func (u *ALU) runVMULU32U24(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()

	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src0 := (uint32(state.ReadOperand(inst.Src0, i)) << 8) >> 8
		src1 := (uint32(state.ReadOperand(inst.Src1, i)) << 8) >> 8
		dst := src0 * src1
		state.WriteOperand(inst.Dst, i, uint64(dst))
	}
}

func (u *ALU) runVMULHIU32U24(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()

	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src0 := uint64(uint32(state.ReadOperand(inst.Src0, i)) & 0x00ff_ffff)
		src1 := uint64(uint32(state.ReadOperand(inst.Src1, i)) & 0x00ff_ffff)
		dst := (src0 * src1) >> 32
		state.WriteOperand(inst.Dst, i, dst)
	}
}

func (u *ALU) runVMINF32(state emu.InstEmuState) {
	inst := state.Inst()
	if !inst.IsSdwa {
		exec := state.EXEC()
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}

			src0 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src0, i), 0, inst)))
			src1 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src1, i), 1, inst)))
			dst := amdMinF32(src0, src1)

			state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(dst)))
		}
	} else {
		log.Panicf("SDWA for VOP2 instruction opcode %d not implemented \n", inst.Opcode)
	}
}

func (u *ALU) runVMAXF32(state emu.InstEmuState) {
	inst := state.Inst()
	if !inst.IsSdwa {
		exec := state.EXEC()
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}

			src0 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src0, i), 0, inst)))
			src1 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src1, i), 1, inst)))
			dst := amdMaxF32(src0, src1)

			state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(dst)))
		}
	} else {
		log.Panicf("SDWA for VOP2 instruction opcode %d not implemented \n", inst.Opcode)
	}
}

func (u *ALU) runVMINI32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()

	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		var dst int32
		src0 := asInt32(uint32(state.ReadOperand(inst.Src0, i)))
		src1 := asInt32(uint32(state.ReadOperand(inst.Src1, i)))
		if src0 < src1 {
			dst = src0
		} else {
			dst = src1
		}

		state.WriteOperand(inst.Dst, i, uint64(dst))
	}
}

func (u *ALU) runVMAXI32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()

	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		var dst int32
		src0 := asInt32(uint32(state.ReadOperand(inst.Src0, i)))
		src1 := asInt32(uint32(state.ReadOperand(inst.Src1, i)))
		if src0 > src1 {
			dst = src0
		} else {
			dst = src1
		}

		state.WriteOperand(inst.Dst, i, uint64(dst))
	}
}

func (u *ALU) runVMINU32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()

	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		var dst uint32
		src0 := uint32(state.ReadOperand(inst.Src0, i))
		src1 := uint32(state.ReadOperand(inst.Src1, i))
		if src0 < src1 {
			dst = src0
		} else {
			dst = src1
		}

		state.WriteOperand(inst.Dst, i, uint64(dst))
	}
}

func (u *ALU) runVMAXU32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()

	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		var dst uint32
		src0 := uint32(state.ReadOperand(inst.Src0, i))
		src1 := uint32(state.ReadOperand(inst.Src1, i))
		if src0 >= src1 {
			dst = src0
		} else {
			dst = src1
		}

		state.WriteOperand(inst.Dst, i, uint64(dst))
	}
}

func (u *ALU) runVLSHRREVB32(state emu.InstEmuState) {
	inst := state.Inst()
	if !inst.IsSdwa {
		exec := state.EXEC()
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}
			src0 := state.ReadOperand(inst.Src0, i)
			src1 := state.ReadOperand(inst.Src1, i)
			dst := src1 >> (src0 & 0x1f)
			state.WriteOperand(inst.Dst, i, dst)
		}
	} else {
		log.Panicf("SDWA for VOP2 instruction opcode %d not implemented \n", inst.Opcode)
	}
}

func (u *ALU) runVASHRREVI32(state emu.InstEmuState) {
	inst := state.Inst()
	if !inst.IsSdwa {
		exec := state.EXEC()
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}
			src0 := uint32(state.ReadOperand(inst.Src0, i))
			src1 := int32(state.ReadOperand(inst.Src1, i))
			dst := src1 >> (src0 & 0x1f)
			state.WriteOperand(inst.Dst, i, uint64(dst))
		}
	} else {
		log.Panicf("SDWA for VOP2 instruction opcode  %d not implemented \n", inst.Opcode)
	}
}

func (u *ALU) runVLSHLREVB32(state emu.InstEmuState) {
	inst := state.Inst()
	if !inst.IsSdwa {
		exec := state.EXEC()
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}
			src0 := uint32(state.ReadOperand(inst.Src0, i))
			src1 := uint32(state.ReadOperand(inst.Src1, i))
			dst := src1 << (src0 & 0x1f)
			state.WriteOperand(inst.Dst, i, uint64(dst))
		}
	} else {
		log.Panicf("SDWA for VOP2 instruction opcode  %d not implemented \n", inst.Opcode)
	}
}

func (u *ALU) runVANDB32(state emu.InstEmuState) {
	inst := state.Inst()
	if !inst.IsSdwa {
		exec := state.EXEC()
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}
			src0 := uint32(state.ReadOperand(inst.Src0, i))
			src1 := uint32(state.ReadOperand(inst.Src1, i))
			dst := src0 & src1
			state.WriteOperand(inst.Dst, i, uint64(dst))
		}
	} else {
		exec := state.EXEC()
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}
			src0 := u.sdwaSrcSelect(uint32(state.ReadOperand(inst.Src0, i)), inst.Src0Sel)
			src1 := u.sdwaSrcSelect(uint32(state.ReadOperand(inst.Src1, i)), inst.Src1Sel)
			dst := src0 & src1
			dst = u.sdwaDstSelect(uint32(state.ReadOperand(inst.Dst, i)), dst,
				inst.DstSel, inst.DstUnused)
			state.WriteOperand(inst.Dst, i, uint64(dst))
		}
	}
}

func (u *ALU) runVORB32(state emu.InstEmuState) {
	inst := state.Inst()
	if !inst.IsSdwa {
		exec := state.EXEC()
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}
			src0 := uint32(state.ReadOperand(inst.Src0, i))
			src1 := uint32(state.ReadOperand(inst.Src1, i))
			dst := src0 | src1
			state.WriteOperand(inst.Dst, i, uint64(dst))
		}
	} else {
		exec := state.EXEC()
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}
			src0 := u.sdwaSrcSelect(uint32(state.ReadOperand(inst.Src0, i)), inst.Src0Sel)
			src1 := u.sdwaSrcSelect(uint32(state.ReadOperand(inst.Src1, i)), inst.Src1Sel)
			dst := src0 | src1
			dst = u.sdwaDstSelect(uint32(state.ReadOperand(inst.Dst, i)), dst,
				inst.DstSel, inst.DstUnused)
			state.WriteOperand(inst.Dst, i, uint64(dst))
		}
	}
}

func (u *ALU) runVXORB32(state emu.InstEmuState) {
	inst := state.Inst()
	if !inst.IsSdwa {
		exec := state.EXEC()
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}
			src0 := uint32(state.ReadOperand(inst.Src0, i))
			src1 := uint32(state.ReadOperand(inst.Src1, i))
			dst := src0 ^ src1
			state.WriteOperand(inst.Dst, i, uint64(dst))
		}
	} else {
		exec := state.EXEC()
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}
			src0 := u.sdwaSrcSelect(uint32(state.ReadOperand(inst.Src0, i)), inst.Src0Sel)
			src1 := u.sdwaSrcSelect(uint32(state.ReadOperand(inst.Src1, i)), inst.Src1Sel)
			dst := src0 ^ src1
			dst = u.sdwaDstSelect(uint32(state.ReadOperand(inst.Dst, i)), dst,
				inst.DstSel, inst.DstUnused)
			state.WriteOperand(inst.Dst, i, uint64(dst))
		}
	}
}

func (u *ALU) runVMACF32(state emu.InstEmuState) {
	inst := state.Inst()

	if !inst.IsSdwa {
		exec := state.EXEC()
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}

			dst := asFloat32(uint32(state.ReadOperand(inst.Dst, i)))
			src0 := asFloat32(uint32(state.ReadOperand(inst.Src0, i)))
			src1 := asFloat32(uint32(state.ReadOperand(inst.Src1, i)))
			dst += src0 * src1
			state.WriteOperand(inst.Dst, i, uint64(float32ToBits(dst)))
		}
	} else {
		log.Panicf("SDWA for VOP2 instruction opcode  %d not implemented \n", inst.Opcode)
	}
}

func (u *ALU) runVMADAKF32(state emu.InstEmuState) {
	inst := state.Inst()

	if !inst.IsSdwa {
		exec := state.EXEC()
		k := asFloat32(uint32(state.ReadOperand(inst.Src2, 0)))
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}
			src0 := asFloat32(uint32(state.ReadOperand(inst.Src0, i)))
			src1 := asFloat32(uint32(state.ReadOperand(inst.Src1, i)))
			dst := float32(math.FMA(float64(src0), float64(src1), float64(k)))
			state.WriteOperand(inst.Dst, i, uint64(float32ToBits(dst)))
		}
	} else {
		log.Panicf("SDWA for VOP2 instruction opcode  %d not implemented \n", inst.Opcode)
	}
}

func (u *ALU) runVMADMKF32(state emu.InstEmuState) {
	inst := state.Inst()

	if !inst.IsSdwa {
		exec := state.EXEC()
		k := asFloat32(uint32(state.ReadOperand(inst.Src2, 0)))
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}
			src0 := asFloat32(uint32(state.ReadOperand(inst.Src0, i)))
			src1 := asFloat32(uint32(state.ReadOperand(inst.Src1, i)))
			dst := float32(math.FMA(float64(src0), float64(k), float64(src1)))
			state.WriteOperand(inst.Dst, i, uint64(float32ToBits(dst)))
		}
	} else {
		log.Panicf("SDWA for VOP2 instruction opcode  %d not implemented \n", inst.Opcode)
	}
}

func (u *ALU) runVADDI32(state emu.InstEmuState) {
	inst := state.Inst()

	if inst.IsSdwa {
		u.runVADDI32SDWA(state)
	} else {
		u.runVADDI32Regular(state)
	}
}

func (u *ALU) runVADDI32SDWA(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	var vcc uint64

	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src0 := asInt32(uint32(state.ReadOperand(inst.Src0, i)) & uint32(inst.Src0Sel))
		src1 := asInt32(uint32(state.ReadOperand(inst.Src1, i)) & uint32(inst.Src1Sel))
		if (src1 > 0 && src0 > math.MaxInt32-src1) ||
			(src1 < 0 && src0 < math.MinInt32+src1) {
			vcc |= 1 << uint32(i)
		}
		result := int32ToBits((src0 + src1) & asInt32(uint32(inst.DstSel)))
		state.WriteOperand(inst.Dst, i, uint64(result))
	}
	state.SetVCC(vcc)
}

func (u *ALU) runVADDI32Regular(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	var vcc uint64

	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src0 := uint32(state.ReadOperand(inst.Src0, i))
		src1 := uint32(state.ReadOperand(inst.Src1, i))

		if uint64(src0)+uint64(src1) > 0xffffffff {
			vcc |= 1 << uint32(i)
		}

		state.WriteOperand(inst.Dst, i, uint64(src0+src1))
	}
	state.SetVCC(vcc)
}

func (u *ALU) runVADDNCU32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()

	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src0 := uint32(state.ReadOperand(inst.Src0, i))
		src1 := uint32(state.ReadOperand(inst.Src1, i))
		state.WriteOperand(inst.Dst, i, uint64(src0+src1))
	}
}

func (u *ALU) runVCVTPKRTZF16F32(state emu.InstEmuState) {
	inst := state.Inst()
	forEachExecLane(state, func(i int) {
		s0 := math.Float32frombits(uint32(state.ReadOperand(inst.Src0, i)))
		s1 := math.Float32frombits(uint32(state.ReadOperand(inst.Src1, i)))
		lo := uint32(float32ToFloat16(s0))
		hi := uint32(float32ToFloat16(s1))
		state.WriteOperand(inst.Dst, i, uint64(lo|(hi<<16)))
	})
}

func (u *ALU) runVSUBI32(state emu.InstEmuState) {
	inst := state.Inst()
	if !inst.IsSdwa {
		exec := state.EXEC()
		var vcc uint64
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}

			src0 := uint32(state.ReadOperand(inst.Src0, i))
			src1 := uint32(state.ReadOperand(inst.Src1, i))

			if src0 < src1 {
				vcc |= 1 << uint32(i)
			}

			state.WriteOperand(inst.Dst, i, uint64(src0-src1))
		}
		state.SetVCC(vcc)
	} else {
		log.Panicf("SDWA for VOP2 instruction opcode  %d not implemented \n", inst.Opcode)
	}
}

func (u *ALU) runVSUBREVI32(state emu.InstEmuState) {
	inst := state.Inst()
	if !inst.IsSdwa {
		exec := state.EXEC()
		var vcc uint64
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}

			src0 := uint32(state.ReadOperand(inst.Src0, i))
			src1 := uint32(state.ReadOperand(inst.Src1, i))

			if src0 > src1 {
				vcc |= 1 << uint32(i)
			}

			state.WriteOperand(inst.Dst, i, uint64(src1-src0))
		}
		state.SetVCC(vcc)
	} else {
		log.Panicf("SDWA for VOP2 instruction opcode  %d not implemented \n", inst.Opcode)
	}
}

func (u *ALU) runVADDCU32(state emu.InstEmuState) {
	inst := state.Inst()

	if !inst.IsSdwa {
		exec := state.EXEC()
		oldVCC := state.VCC()
		var newVCC uint64
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}

			carry := (oldVCC & (1 << uint(i))) >> uint(i)

			src0 := uint64(uint32(state.ReadOperand(inst.Src0, i)))
			src1 := uint64(uint32(state.ReadOperand(inst.Src1, i)))
			sum := src0 + src1 + carry

			if sum > 0xffffffff {
				newVCC |= 1 << uint32(i)
			}

			state.WriteOperand(inst.Dst, i, sum&0xffffffff)
		}
		state.SetVCC(newVCC)
	} else {
		log.Panicf("SDWA for VOP2 instruction opcode  %d not implemented \n", inst.Opcode)
	}
}

func (u *ALU) runVSUBBU32(state emu.InstEmuState) {
	inst := state.Inst()

	if !inst.IsSdwa {
		exec := state.EXEC()
		oldVCC := state.VCC()
		var newVCC uint64
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}

			borrow := (oldVCC & (1 << uint(i))) >> uint(i)
			src0 := uint64(uint32(state.ReadOperand(inst.Src0, i)))
			src1 := uint64(uint32(state.ReadOperand(inst.Src1, i)))
			state.WriteOperand(inst.Dst, i, (src0-src1-borrow)&0xffffffff)

			if src0 < src1+borrow {
				newVCC |= 1 << uint(i)
			}
		}
		state.SetVCC(newVCC)
	} else {
		log.Panicf("SDWA for VOP2 instruction opcode  %d not implemented \n", inst.Opcode)
	}
}

func (u *ALU) runVSUBBREVU32(state emu.InstEmuState) {
	inst := state.Inst()

	if !inst.IsSdwa {
		exec := state.EXEC()
		oldVCC := state.VCC()
		var newVCC uint64
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}

			borrow := (oldVCC & (1 << uint(i))) >> uint(i)
			src0 := uint64(uint32(state.ReadOperand(inst.Src0, i)))
			src1 := uint64(uint32(state.ReadOperand(inst.Src1, i)))

			if src1 < src0+borrow {
				newVCC |= 1 << uint32(i)
			}

			state.WriteOperand(inst.Dst, i, (src1-src0-borrow)&0xffffffff)
		}
		state.SetVCC(newVCC)
	} else {
		log.Panicf("SDWA for VOP2 instruction opcode  %d not implemented \n", inst.Opcode)
	}
}

func (u *ALU) runVLSHLREVB16(state emu.InstEmuState) {
	inst := state.Inst()
	if !inst.IsSdwa {
		exec := state.EXEC()
		for i := 0; i < 64; i++ {
			if exec&(1<<uint(i)) == 0 {
				continue
			}
			src0 := uint16(state.ReadOperand(inst.Src0, i))
			src1 := uint16(state.ReadOperand(inst.Src1, i))
			dst := src1 << (src0 & 0xF)
			state.WriteOperand(inst.Dst, i, uint64(dst))
		}
	} else {
		log.Panicf("SDWA for VOP2 instruction opcode %d not implemented\n", inst.Opcode)
	}
}
