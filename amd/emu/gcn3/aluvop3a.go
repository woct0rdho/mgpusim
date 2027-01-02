package gcn3

import (
	"log"
	"math"
	"sort"

	"github.com/sarchlab/mgpusim/v5/amd/bitops"
	"github.com/sarchlab/mgpusim/v5/amd/emu"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

// applyF32Modifier applies abs and neg modifiers for a float32 source operand.
func applyF32Modifier(val uint64, srcIdx int, inst *insts.Inst) uint64 {
	f := math.Float32frombits(uint32(val))
	if inst.Abs&(1<<uint(srcIdx)) != 0 {
		f = float32(math.Abs(float64(f)))
	}
	if inst.Neg&(1<<uint(srcIdx)) != 0 {
		f = -f
	}
	return uint64(math.Float32bits(f))
}

// applyF64Modifier applies abs and neg modifiers for a float64 source operand.
func applyF64Modifier(val uint64, srcIdx int, inst *insts.Inst) uint64 {
	f := math.Float64frombits(val)
	if inst.Abs&(1<<uint(srcIdx)) != 0 {
		f = math.Abs(f)
	}
	if inst.Neg&(1<<uint(srcIdx)) != 0 {
		f = -f
	}
	return math.Float64bits(f)
}

// applyB32Modifier applies neg modifier for a B32 (integer) source operand.
func applyB32Modifier(val uint64, srcIdx int, inst *insts.Inst) uint64 {
	if inst.Neg&(1<<uint(srcIdx)) != 0 {
		v := asInt32(uint32(val))
		v = -v
		return uint64(int32ToBits(v))
	}
	return val
}

//nolint:gocyclo,funlen
func (u *ALU) runVOP3A(state emu.InstEmuState) {
	inst := state.Inst()

	u.vop3aPreprocess(state)

	switch inst.InstName {
	case "v_mov_b16_e64":
		u.runVMOVB16E64(state)
		u.vop3aPostprocess(state)
		return
	case "v_cvt_f16_f32_e64":
		u.runVCVTF16F32(state)
		u.vop3aPostprocess(state)
		return
	case "v_cvt_f32_f16_e64":
		u.runVCVTF32F16(state)
		u.vop3aPostprocess(state)
		return
	case "v_cvt_pk_rtz_f16_f32_e64":
		u.runVCVTPKRTZF16F32(state)
		u.vop3aPostprocess(state)
		return
	case "v_add_f32_e64":
		u.runVADDF32(state)
		u.vop3aPostprocess(state)
		return
	case "v_sub_f32_e64":
		// Shared with the GCN3 table; the VOP3 handler applies the ABS/NEG
		// source modifiers that the VOP2 handler does not model.
		u.runVSUBF32VOP3a(state)
		u.vop3aPostprocess(state)
		return
	case "v_subrev_f32_e64":
		u.runVSUBREVF32(state)
		u.vop3aPostprocess(state)
		return
	case "v_mul_f32_e64":
		u.runVMULF32(state)
		u.vop3aPostprocess(state)
		return
	case "v_mul_u32_u24_e64":
		u.runVMULU32U24(state)
		u.vop3aPostprocess(state)
		return
	case "v_mul_hi_u32_u24_e64":
		u.runVMULHIU32U24(state)
		u.vop3aPostprocess(state)
		return
	case "v_min_f32_e64":
		u.runVMINF32(state)
		u.vop3aPostprocess(state)
		return
	case "v_max_f32_e64":
		u.runVMAXF32(state)
		u.vop3aPostprocess(state)
		return
	case "v_min_i32_e64":
		u.runVMINI32(state)
		u.vop3aPostprocess(state)
		return
	case "v_max_i32_e64":
		u.runVMAXI32(state)
		u.vop3aPostprocess(state)
		return
	case "v_min_u32_e64":
		u.runVMINU32(state)
		u.vop3aPostprocess(state)
		return
	case "v_max_u32_e64":
		u.runVMAXU32(state)
		u.vop3aPostprocess(state)
		return
	case "v_lshlrev_b32_e64":
		u.runVLSHLREVB32(state)
		u.vop3aPostprocess(state)
		return
	case "v_lshrrev_b32_e64":
		u.runVLSHRREVB32(state)
		u.vop3aPostprocess(state)
		return
	case "v_ashrrev_i32_e64":
		u.runVASHRREVI32(state)
		u.vop3aPostprocess(state)
		return
	case "v_and_b32_e64":
		u.runVANDB32(state)
		u.vop3aPostprocess(state)
		return
	case "v_or_b32_e64":
		u.runVORB32(state)
		u.vop3aPostprocess(state)
		return
	case "v_xor_b32_e64":
		u.runVXORB32(state)
		u.vop3aPostprocess(state)
		return
	case "v_xnor_b32_e64":
		u.runVXNORB32(state)
		u.vop3aPostprocess(state)
		return
	case "v_add_nc_u32_e64":
		u.runVADDNCU32(state)
		u.vop3aPostprocess(state)
		return
	case "v_sub_nc_u32_e64":
		u.runVSUBNCU32(state)
		u.vop3aPostprocess(state)
		return
	case "v_subrev_nc_u32_e64":
		u.runVSUBREVNCU32(state)
		u.vop3aPostprocess(state)
		return
	case "v_fmac_f32_e64":
		u.runVFMACF32E64(state)
		u.vop3aPostprocess(state)
		return
	case "v_fma_f32":
		u.runVFMAF32(state)
		u.vop3aPostprocess(state)
		return
	case "v_exp_f32_e64":
		u.runEXPF32(state)
		u.vop3aPostprocess(state)
		return
	case "v_exp_f16_e64":
		u.runEXPF16(state)
		u.vop3aPostprocess(state)
		return
	case "v_max3_f32":
		u.runVMAX3F32(state)
		u.vop3aPostprocess(state)
		return
	case "v_xad_u32":
		u.runVXADU32(state)
		u.vop3aPostprocess(state)
		return
	case "v_permlane16_b32":
		u.runVPERMLANE16B32(state, false)
		u.vop3aPostprocess(state)
		return
	case "v_permlanex16_b32":
		u.runVPERMLANE16B32(state, true)
		u.vop3aPostprocess(state)
		return
	case "v_readlane_b32":
		u.runVREADLANEB32(state)
		u.vop3aPostprocess(state)
		return
	case "v_cndmask_b32_e64":
		// Shared with the GCN3 table; the mask operand is explicit in Src2.
		u.runVCNDMASKB32VOP3a(state)
		u.vop3aPostprocess(state)
		return
	case "v_lshlrev_b16":
		u.runVLshlrevB16(state)
		u.vop3aPostprocess(state)
		return
	case "v_or_b16":
		u.runVOrB16(state)
		u.vop3aPostprocess(state)
		return
	case "v_mad_u32_u24":
		u.runVMadU32U24(state)
		u.vop3aPostprocess(state)
		return
	case "v_add_nc_u16":
		u.runVAddSubNcU16(state, false)
		u.vop3aPostprocess(state)
		return
	case "v_sub_nc_u16":
		u.runVAddSubNcU16(state, true)
		u.vop3aPostprocess(state)
		return
	case "v_max_u16":
		u.runVMinMaxU16(state, true)
		u.vop3aPostprocess(state)
		return
	case "v_min_u16":
		u.runVMinMaxU16(state, false)
		u.vop3aPostprocess(state)
		return
	case "v_mul_lo_u16":
		u.runVMulLoU16(state)
		u.vop3aPostprocess(state)
		return
	case "v_cmp_lt_i32_e64":
		u.runVCmpLtI32VOP3a(state)
		u.vop3aPostprocess(state)
		return
	case "v_cmp_eq_i32_e64":
		u.runVCmpEqU32VOP3a(state)
		u.vop3aPostprocess(state)
		return
	case "v_cmp_le_i32_e64":
		u.runVCmpLeI32VOP3a(state)
		u.vop3aPostprocess(state)
		return
	case "v_cmp_gt_i32_e64":
		u.runVCmpGtI32VOP3a(state)
		u.vop3aPostprocess(state)
		return
	case "v_cmp_ne_i32_e64", "v_cmp_lg_i32_e64":
		u.runVCmpLgU32VOP3a(state)
		u.vop3aPostprocess(state)
		return
	case "v_cmp_ge_i32_e64":
		u.runVCmpGEI32VOP3a(state)
		u.vop3aPostprocess(state)
		return
	case "v_cmp_lt_u32_e64":
		u.runVCmpLtU32VOP3a(state)
		u.vop3aPostprocess(state)
		return
	case "v_cmp_lt_i64_e64":
		u.runVCmpLtI64VOP3a(state)
		u.vop3aPostprocess(state)
		return
	case "v_cmp_eq_u32_e64":
		u.runVCmpEqU32VOP3a(state)
		u.vop3aPostprocess(state)
		return
	case "v_cmp_le_u32_e64":
		u.runVCmpLeU32VOP3a(state)
		u.vop3aPostprocess(state)
		return
	case "v_cmp_gt_u32_e64":
		u.runVCmpGtU32VOP3a(state)
		u.vop3aPostprocess(state)
		return
	case "v_cmp_gt_i64_e64":
		u.runVCmpGtI64VOP3a(state)
		u.vop3aPostprocess(state)
		return
	case "v_cmp_ne_u32_e64":
		u.runVCmpLgU32VOP3a(state)
		u.vop3aPostprocess(state)
		return
	case "v_cmp_ge_u32_e64":
		u.runVCmpGeU32VOP3a(state)
		u.vop3aPostprocess(state)
		return
	}

	switch inst.Opcode {
	case 65: // 0x41
		u.runVCmpLtF32VOP3a(state)
	case 68: //0x44
		u.runVCmpGtF32VOP3a(state)
	case 74:
		u.runVCmpEqU32VOP3a(state)
	case 76:
		u.runVCmpGtU32VOP3a(state)
	case 78: // 0x41
		u.runVCmpNltF32VOP3a(state)
	case 193: // 0xC1
		u.runVCmpLtI32VOP3a(state)
	case 195: // 0xC3
		u.runVCmpLeI32VOP3a(state)
	case 196: // 0xC4
		u.runVCmpGtI32VOP3a(state)
	case 198: // 0xC6
		u.runVCmpGEI32VOP3a(state)
	case 201: // 0xC9
		u.runVCmpLtU32VOP3a(state)
	case 202: // 0xCA
		u.runVCmpEqU32VOP3a(state)
	case 203: // 0xCB
		u.runVCmpLeU32VOP3a(state)
	case 204: // 0xCC
		u.runVCmpGtU32VOP3a(state)
	case 205: // 0xCD
		u.runVCmpLgU32VOP3a(state)
	case 206: // 0xCE
		u.runVCmpGeU32VOP3a(state)
	case 233: // 0xE9
		u.runVCmpLtU64VOP3a(state)
	case 264: // 0x108 v_mul_u32_u24 (VOP3a form)
		u.runVMULU32U24(state)
	case 256, 257:
		u.runVCNDMASKB32VOP3a(state)
	case 258:
		u.runVSUBF32VOP3a(state)
	case 280:
		u.runVLSHLREVB32(state)
	case 281:
		u.runVLSHRREVB32(state)
	case 282:
		u.runVASHRREVI32(state)
	case 283:
		u.runVANDB32(state)
	case 284:
		u.runVORB32(state)
	case 285:
		u.runVXORB32(state)
	case 293:
		u.runVADDNCU32(state)
	case 394:
		u.runVCVTF16F32(state)
	case 412:
		u.runVMOVB16E64(state)
	case 449:
		u.runVMADF32(state)
	case 450, 522:
		u.runVMADI32I24(state)
	case 451, 488:
		u.runVMADU64U32(state)
	case 456, 528:
		u.runVBFEU32(state)
	case 457, 529:
		u.runVBFEI32(state)
	case 460:
		u.runVFMAF64(state)
	case 464:
		u.runVMIN3F32(state)
	case 465:
		u.runVMIN3I32(state)
	case 466:
		u.runVMIN3U32(state)
	case 467:
		u.runVMAX3F32(state)
	case 468:
		u.runVMAX3I32(state)
	case 469:
		u.runVMAX3U32(state)
	case 470:
		u.runVMED3F32(state)
	case 471:
		u.runVMED3I32(state)
	case 472:
		u.runVMED3U32(state)
	case 479:
		u.runVDIVFIXUPF64(state)
	case 483:
		u.runVDIVFMASF64(state)
	case 509, 582:
		u.runVLSHLADDU32(state)
	case 510, 583:
		u.runVADDLSHLU32(state)
	case 493, 580:
		u.runVPERMB32(state)
	case 640:
		u.runVADDF64(state)
	case 641:
		u.runVMULF64(state)
	case 645:
		u.runVMULLOU32(state)
	case 646:
		u.runVMULHIU32(state)
	case 655:
		u.runVLSHLREVB64(state)
	case 657:
		u.runVASHRREVI64(state)
	case 511:
		u.runVADD3U32(state)
	case 576:
		u.runVXOR3B32(state)
	case 597:
		u.runVADD3U32(state)
	case 598:
		u.runVLSHLORB32(state)
	case 599:
		u.runVANDORB32(state)
	case 600:
		u.runVOR3B32(state)
	case 520:
		u.runVLSHLADDU64(state)
	case 812:
		u.runVMULLOU32(state)
	case 828:
		u.runVLSHLREVB64(state)
	default:
		log.Panicf("Opcode %d for VOP3a format is not implemented", inst.Opcode)
	}
	u.vop3aPostprocess(state)
}

func (u *ALU) vop3aPreprocess(state emu.InstEmuState) {
	// No-op: modifiers are now applied inline via applyF32Modifier/applyF64Modifier/applyB32Modifier
}

func (u *ALU) vop3aPostprocess(state emu.InstEmuState) {
	inst := state.Inst()

	if inst.Omod != 0 {
		log.Panic("Output modifiers are not supported.")
	}
}

func (u *ALU) runVMOVB16E64(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	srcHi := inst.OpSel != 0
	dstHi := inst.OpSelHi != 0

	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src := uint32(state.ReadOperand(inst.Src0, i))
		dst := uint32(state.ReadOperand(inst.Dst, i))
		moved := src & 0xffff
		if srcHi {
			moved = src >> 16
		}

		if dstHi {
			dst = (dst & 0x0000ffff) | (moved << 16)
		} else {
			dst = (dst & 0xffff0000) | moved
		}

		state.WriteOperand(inst.Dst, i, uint64(dst))
	}
}

func (u *ALU) runVCmpLtF32VOP3a(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	var dst uint64
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src0, i), 0, inst)))
		src1 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src1, i), 1, inst)))
		if src0 < src1 {
			dst |= 1 << uint(i)
		}
	}
	state.WriteOperand(inst.Dst, 0, dst)
}

func (u *ALU) runVCmpGtF32VOP3a(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	var dst uint64
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src0, i), 0, inst)))
		src1 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src1, i), 1, inst)))
		if src0 > src1 {
			dst |= 1 << uint(i)
		}
	}
	state.WriteOperand(inst.Dst, 0, dst)
}

func (u *ALU) runVCmpNltF32VOP3a(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	var dst uint64
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src0, i), 0, inst)))
		src1 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src1, i), 1, inst)))
		if !(src0 < src1) {
			dst |= 1 << uint(i)
		}
	}
	state.WriteOperand(inst.Dst, 0, dst)
}

func (u *ALU) runVCmpLtI32VOP3a(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	var dst uint64
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := asInt32(uint32(state.ReadOperand(inst.Src0, i)))
		src1 := asInt32(uint32(state.ReadOperand(inst.Src1, i)))
		if src0 < src1 {
			dst |= 1 << uint(i)
		}
	}
	state.WriteOperand(inst.Dst, 0, dst)
}

func (u *ALU) runVCmpLeI32VOP3a(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	var dst uint64
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := asInt32(uint32(state.ReadOperand(inst.Src0, i)))
		src1 := asInt32(uint32(state.ReadOperand(inst.Src1, i)))
		if src0 <= src1 {
			dst |= 1 << uint(i)
		}
	}
	state.WriteOperand(inst.Dst, 0, dst)
}

func (u *ALU) runVCmpGtI32VOP3a(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	var dst uint64
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := asInt32(uint32(state.ReadOperand(inst.Src0, i)))
		src1 := asInt32(uint32(state.ReadOperand(inst.Src1, i)))
		if src0 > src1 {
			dst |= 1 << uint(i)
		}
	}
	state.WriteOperand(inst.Dst, 0, dst)
}

func (u *ALU) runVCmpGEI32VOP3a(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	var dst uint64
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := asInt32(uint32(state.ReadOperand(inst.Src0, i)))
		src1 := asInt32(uint32(state.ReadOperand(inst.Src1, i)))
		if src0 >= src1 {
			dst |= 1 << uint(i)
		}
	}
	state.WriteOperand(inst.Dst, 0, dst)
}

func (u *ALU) runVCmpLtU32VOP3a(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	var dst uint64
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := state.ReadOperand(inst.Src0, i)
		src1 := state.ReadOperand(inst.Src1, i)
		if src0 < src1 {
			dst |= 1 << uint(i)
		}
	}
	state.WriteOperand(inst.Dst, 0, dst)
}

func (u *ALU) runVCmpEqU32VOP3a(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	var dst uint64
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := state.ReadOperand(inst.Src0, i)
		src1 := state.ReadOperand(inst.Src1, i)
		if uint32(src0) == uint32(src1) {
			dst |= 1 << uint(i)
		}
	}
	state.WriteOperand(inst.Dst, 0, dst)
}

func (u *ALU) runVCmpLeU32VOP3a(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	var dst uint64
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := state.ReadOperand(inst.Src0, i)
		src1 := state.ReadOperand(inst.Src1, i)
		if src0 <= src1 {
			dst |= 1 << uint(i)
		}
	}
	state.WriteOperand(inst.Dst, 0, dst)
}

func (u *ALU) runVCmpGtU32VOP3a(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	var dst uint64
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := state.ReadOperand(inst.Src0, i)
		src1 := state.ReadOperand(inst.Src1, i)
		if src0 > src1 {
			dst |= 1 << uint(i)
		}
	}
	state.WriteOperand(inst.Dst, 0, dst)
}

func (u *ALU) runVCmpLgU32VOP3a(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	var dst uint64
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := state.ReadOperand(inst.Src0, i)
		src1 := state.ReadOperand(inst.Src1, i)
		if src0 != src1 {
			dst |= 1 << uint(i)
		}
	}
	state.WriteOperand(inst.Dst, 0, dst)
}

func (u *ALU) runVCmpGeU32VOP3a(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	var dst uint64
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := state.ReadOperand(inst.Src0, i)
		src1 := state.ReadOperand(inst.Src1, i)
		if src0 >= src1 {
			dst |= 1 << uint(i)
		}
	}
	state.WriteOperand(inst.Dst, 0, dst)
}

func (u *ALU) runVCmpLtU64VOP3a(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	var dst uint64
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := state.ReadOperand(inst.Src0, i)
		src1 := state.ReadOperand(inst.Src1, i)
		if src0 < src1 {
			dst |= 1 << uint(i)
		}
	}
	state.WriteOperand(inst.Dst, 0, dst)
}

func (u *ALU) runVCmpLtI64VOP3a(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	var dst uint64
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := asInt64(state.ReadOperand(inst.Src0, i))
		src1 := asInt64(state.ReadOperand(inst.Src1, i))
		if src0 < src1 {
			dst |= 1 << uint(i)
		}
	}
	state.WriteOperand(inst.Dst, 0, dst)
}

func (u *ALU) runVCmpGtI64VOP3a(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	var dst uint64
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := asInt64(state.ReadOperand(inst.Src0, i))
		src1 := asInt64(state.ReadOperand(inst.Src1, i))
		if src0 > src1 {
			dst |= 1 << uint(i)
		}
	}
	state.WriteOperand(inst.Dst, 0, dst)
}

func (u *ALU) runVCNDMASKB32VOP3a(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := state.ReadOperand(inst.Src0, i)
		src1 := state.ReadOperand(inst.Src1, i)
		src2 := state.ReadOperand(inst.Src2, i)
		if (src2 & (1 << uint(i))) > 0 {
			state.WriteOperand(inst.Dst, i, src1)
		} else {
			state.WriteOperand(inst.Dst, i, src0)
		}
	}
}

func (u *ALU) runVSUBF32VOP3a(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src0, i), 0, inst)))
		src1 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src1, i), 1, inst)))
		dst := src0 - src1
		state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(dst)))
	}
}

func (u *ALU) runVMADF32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src0, i), 0, inst)))
		src1 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src1, i), 1, inst)))
		src2 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src2, i), 2, inst)))
		res := src0*src1 + src2
		state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(res)))
	}
}

func (u *ALU) runVMADI32I24(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := int32(bitops.SignExt(
			bitops.ExtractBitsFromU64(state.ReadOperand(inst.Src0, i), 0, 23), 23))
		src1 := int32(bitops.SignExt(
			bitops.ExtractBitsFromU64(state.ReadOperand(inst.Src1, i), 0, 23), 23))
		src2 := int32(state.ReadOperand(inst.Src2, i))
		state.WriteOperand(inst.Dst, i, uint64(src0*src1+src2))
	}
}

func (u *ALU) runVMADU64U32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := state.ReadOperand(inst.Src0, i)
		src1 := state.ReadOperand(inst.Src1, i)
		src2 := state.ReadOperand(inst.Src2, i)
		state.WriteOperand(inst.Dst, i, src0*src1+src2)
	}
}

func (u *ALU) runVBFEU32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := uint32(state.ReadOperand(inst.Src0, i))
		offset := uint32(state.ReadOperand(inst.Src1, i)) & 0x1F
		width := uint32(state.ReadOperand(inst.Src2, i)) & 0x1F
		if width == 0 {
			state.WriteOperand(inst.Dst, i, 0)
		} else if offset+width < 32 {
			mask := uint32((1 << width) - 1)
			state.WriteOperand(inst.Dst, i, uint64((src0>>offset)&mask))
		} else {
			state.WriteOperand(inst.Dst, i, uint64(src0>>offset))
		}
	}
}

func (u *ALU) runVBFEI32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := uint32(state.ReadOperand(inst.Src0, i))
		offset := uint32(state.ReadOperand(inst.Src1, i)) & 0x1F
		width := uint32(state.ReadOperand(inst.Src2, i)) & 0x1F
		if width == 0 {
			state.WriteOperand(inst.Dst, i, 0)
		} else if offset+width < 32 {
			mask := uint32((1 << width) - 1)
			extracted := (src0 >> offset) & mask
			if extracted&(1<<(width-1)) != 0 {
				signExtMask := uint32(0xFFFFFFFF << width)
				state.WriteOperand(inst.Dst, i, uint64(int32(extracted|signExtMask)))
			} else {
				state.WriteOperand(inst.Dst, i, uint64(extracted))
			}
		} else {
			extracted := src0 >> offset
			state.WriteOperand(inst.Dst, i, uint64(int32(extracted)))
		}
	}
}

func (u *ALU) runVADD3U32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := uint32(state.ReadOperand(inst.Src0, i))
		src1 := uint32(state.ReadOperand(inst.Src1, i))
		src2 := uint32(state.ReadOperand(inst.Src2, i))
		state.WriteOperand(inst.Dst, i, uint64(src0+src1+src2))
	}
}

func (u *ALU) runVLSHLORB32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := uint32(state.ReadOperand(inst.Src0, i))
		shift := uint32(state.ReadOperand(inst.Src1, i)) & 0x1F
		src2 := uint32(state.ReadOperand(inst.Src2, i))
		state.WriteOperand(inst.Dst, i, uint64((src0<<shift)|src2))
	}
}

func (u *ALU) runVADDLSHLU32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src0 := uint32(state.ReadOperand(inst.Src0, i))
		src1 := uint32(state.ReadOperand(inst.Src1, i))
		shift := uint32(state.ReadOperand(inst.Src2, i)) & 0x1F
		state.WriteOperand(inst.Dst, i, uint64((src0+src1)<<shift))
	}
}

func (u *ALU) runVLSHLADDU32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src0 := uint32(state.ReadOperand(inst.Src0, i))
		shift := uint32(state.ReadOperand(inst.Src1, i)) & 0x1F
		src2 := uint32(state.ReadOperand(inst.Src2, i))
		state.WriteOperand(inst.Dst, i, uint64((src0<<shift)+src2))
	}
}

func (u *ALU) runVPERMB32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src0 := uint32(state.ReadOperand(inst.Src0, i))
		src1 := uint32(state.ReadOperand(inst.Src1, i))
		sel := uint32(state.ReadOperand(inst.Src2, i))

		result := uint32(permByte(src0, src1, byte(sel))) |
			(uint32(permByte(src0, src1, byte(sel>>8))) << 8) |
			(uint32(permByte(src0, src1, byte(sel>>16))) << 16) |
			(uint32(permByte(src0, src1, byte(sel>>24))) << 24)
		state.WriteOperand(inst.Dst, i, uint64(result))
	}
}

func permByte(src0, src1 uint32, selector byte) byte {
	inputBytes := [8]byte{
		byte(src1),
		byte(src1 >> 8),
		byte(src1 >> 16),
		byte(src1 >> 24),
		byte(src0),
		byte(src0 >> 8),
		byte(src0 >> 16),
		byte(src0 >> 24),
	}

	switch {
	case selector >= 13:
		return 0xff
	case selector == 12:
		return 0x00
	case selector == 11:
		return signFillByte(inputBytes[7])
	case selector == 10:
		return signFillByte(inputBytes[5])
	case selector == 9:
		return signFillByte(inputBytes[3])
	case selector == 8:
		return signFillByte(inputBytes[1])
	default:
		return inputBytes[selector]
	}
}

func signFillByte(value byte) byte {
	if value&0x80 != 0 {
		return 0xff
	}

	return 0x00
}

func (u *ALU) runVANDORB32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src0 := uint32(state.ReadOperand(inst.Src0, i))
		src1 := uint32(state.ReadOperand(inst.Src1, i))
		src2 := uint32(state.ReadOperand(inst.Src2, i))
		state.WriteOperand(inst.Dst, i, uint64((src0&src1)|src2))
	}
}

func (u *ALU) runVOR3B32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src0 := uint32(state.ReadOperand(inst.Src0, i))
		src1 := uint32(state.ReadOperand(inst.Src1, i))
		src2 := uint32(state.ReadOperand(inst.Src2, i))
		state.WriteOperand(inst.Dst, i, uint64(src0|src1|src2))
	}
}

func (u *ALU) runVLSHLADDU64(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := state.ReadOperand(inst.Src0, i)
		src1 := uint32(state.ReadOperand(inst.Src1, i)) & 0x3F
		src2 := state.ReadOperand(inst.Src2, i)
		state.WriteOperand(inst.Dst, i, (src0<<src1)+src2)
	}
}

func (u *ALU) runVMULLOU32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := state.ReadOperand(inst.Src0, i)
		src1 := state.ReadOperand(inst.Src1, i)
		state.WriteOperand(inst.Dst, i, src0*src1)
	}
}

func (u *ALU) runVMULHIU32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := state.ReadOperand(inst.Src0, i)
		src1 := state.ReadOperand(inst.Src1, i)
		state.WriteOperand(inst.Dst, i, (src0*src1)>>32)
	}
}

func (u *ALU) runVLSHLREVB64(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := state.ReadOperand(inst.Src0, i)
		src1 := state.ReadOperand(inst.Src1, i)
		state.WriteOperand(inst.Dst, i, src1<<src0)
	}
}

func (u *ALU) runVASHRREVI64(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := state.ReadOperand(inst.Src0, i)
		src1 := state.ReadOperand(inst.Src1, i)
		state.WriteOperand(inst.Dst, i, int64ToBits(asInt64(src1)>>src0))
	}
}

func (u *ALU) runVADDF64(state emu.InstEmuState) {
	inst := state.Inst()
	if inst.IsSdwa {
		log.Panicf("SDWA for VOP3A instruction opcode  %d not implemented \n", inst.Opcode)
	}
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := math.Float64frombits(applyF64Modifier(state.ReadOperand(inst.Src0, i), 0, inst))
		src1 := math.Float64frombits(applyF64Modifier(state.ReadOperand(inst.Src1, i), 1, inst))
		dst := src0 + src1
		state.WriteOperand(inst.Dst, i, math.Float64bits(dst))
	}
}

func (u *ALU) runVFMAF64(state emu.InstEmuState) {
	inst := state.Inst()
	if inst.IsSdwa {
		log.Panicf("SDWA for VOP3A instruction opcode  %d not implemented \n", inst.Opcode)
	}
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := math.Float64frombits(applyF64Modifier(state.ReadOperand(inst.Src0, i), 0, inst))
		src1 := math.Float64frombits(applyF64Modifier(state.ReadOperand(inst.Src1, i), 1, inst))
		src2 := math.Float64frombits(applyF64Modifier(state.ReadOperand(inst.Src2, i), 2, inst))
		dst := src0*src1 + src2
		state.WriteOperand(inst.Dst, i, math.Float64bits(dst))
	}
}

func (u *ALU) runVMIN3F32(state emu.InstEmuState) {
	inst := state.Inst()
	if inst.IsSdwa {
		log.Panicf("SDWA for VOP3A instruction opcode  %d not implemented \n", inst.Opcode)
	}
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src0, i), 0, inst)))
		src1 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src1, i), 1, inst)))
		src2 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src2, i), 2, inst)))
		dst := src0
		if src1 < dst {
			dst = src1
		}
		if src2 < dst {
			dst = src2
		}
		state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(dst)))
	}
}

func (u *ALU) runVMIN3I32(state emu.InstEmuState) {
	inst := state.Inst()
	if inst.IsSdwa {
		log.Panicf("SDWA for VOP3A instruction opcode  %d not implemented \n", inst.Opcode)
	}
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := asInt32(uint32(state.ReadOperand(inst.Src0, i)))
		src1 := asInt32(uint32(state.ReadOperand(inst.Src1, i)))
		src2 := asInt32(uint32(state.ReadOperand(inst.Src2, i)))
		dst := src0
		if src1 < dst {
			dst = src1
		}
		if src2 < dst {
			dst = src2
		}
		state.WriteOperand(inst.Dst, i, uint64(int32ToBits(dst)))
	}
}

func (u *ALU) runVMIN3U32(state emu.InstEmuState) {
	inst := state.Inst()
	if inst.IsSdwa {
		log.Panicf("SDWA for VOP3A instruction opcode  %d not implemented \n", inst.Opcode)
	}
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := uint32(state.ReadOperand(inst.Src0, i))
		src1 := uint32(state.ReadOperand(inst.Src1, i))
		src2 := uint32(state.ReadOperand(inst.Src2, i))
		dst := src0
		if src1 < dst {
			dst = src1
		}
		if src2 < dst {
			dst = src2
		}
		state.WriteOperand(inst.Dst, i, uint64(dst))
	}
}

func (u *ALU) runVMAX3F32(state emu.InstEmuState) {
	inst := state.Inst()
	if inst.IsSdwa {
		log.Panicf("SDWA for VOP3A instruction opcode  %d not implemented \n", inst.Opcode)
	}
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src0, i), 0, inst)))
		src1 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src1, i), 1, inst)))
		src2 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src2, i), 2, inst)))
		dst := amdMaxF32(amdMaxF32(src0, src1), src2)
		state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(dst)))
	}
}

func (u *ALU) runVMAX3I32(state emu.InstEmuState) {
	inst := state.Inst()
	if inst.IsSdwa {
		log.Panicf("SDWA for VOP3A instruction opcode  %d not implemented \n", inst.Opcode)
	}
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := asInt32(uint32(state.ReadOperand(inst.Src0, i)))
		src1 := asInt32(uint32(state.ReadOperand(inst.Src1, i)))
		src2 := asInt32(uint32(state.ReadOperand(inst.Src2, i)))
		dst := src0
		if src1 > dst {
			dst = src1
		}
		if src2 > dst {
			dst = src2
		}
		state.WriteOperand(inst.Dst, i, uint64(int32ToBits(dst)))
	}
}

func (u *ALU) runVMAX3U32(state emu.InstEmuState) {
	inst := state.Inst()
	if inst.IsSdwa {
		log.Panicf("SDWA for VOP3A instruction opcode  %d not implemented \n", inst.Opcode)
	}
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := uint32(state.ReadOperand(inst.Src0, i))
		src1 := uint32(state.ReadOperand(inst.Src1, i))
		src2 := uint32(state.ReadOperand(inst.Src2, i))
		dst := src0
		if src1 > dst {
			dst = src1
		}
		if src2 > dst {
			dst = src2
		}
		state.WriteOperand(inst.Dst, i, uint64(dst))
	}
}

func (u *ALU) runVMED3F32(state emu.InstEmuState) {
	inst := state.Inst()
	if inst.IsSdwa {
		log.Panicf("SDWA for VOP3A instruction opcode  %d not implemented \n", inst.Opcode)
	}
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src0, i), 0, inst)))
		src1 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src1, i), 1, inst)))
		src2 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src2, i), 2, inst)))
		list := []float64{float64(src0), float64(src1), float64(src2)}
		sort.Float64s(list)
		state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(float32(list[1]))))
	}
}

func (u *ALU) runVMED3I32(state emu.InstEmuState) {
	inst := state.Inst()
	if inst.IsSdwa {
		log.Panicf("SDWA for VOP3A instruction opcode  %d not implemented \n", inst.Opcode)
	}
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := asInt32(uint32(state.ReadOperand(inst.Src0, i)))
		src1 := asInt32(uint32(state.ReadOperand(inst.Src1, i)))
		src2 := asInt32(uint32(state.ReadOperand(inst.Src2, i)))
		list := []int{int(src0), int(src1), int(src2)}
		sort.Ints(list)
		dst := int32(list[1])
		state.WriteOperand(inst.Dst, i, uint64(int32ToBits(dst)))
	}
}

func (u *ALU) runVMED3U32(state emu.InstEmuState) {
	inst := state.Inst()
	if inst.IsSdwa {
		log.Panicf("SDWA for VOP3A instruction opcode  %d not implemented \n", inst.Opcode)
	}
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := uint32(state.ReadOperand(inst.Src0, i))
		src1 := uint32(state.ReadOperand(inst.Src1, i))
		src2 := uint32(state.ReadOperand(inst.Src2, i))
		dst := median3Uint32(src0, src1, src2)
		state.WriteOperand(inst.Dst, i, uint64(dst))
	}
}

func median3Uint32(a, b, c uint32) uint32 {
	out := a

	if (b < a && b > c) || (b > a && b < c) {
		out = b
	}

	if (c < a && c > b) || (c > a && c < b) {
		out = c
	}

	return out
}

func (u *ALU) runVMULF64(state emu.InstEmuState) {
	inst := state.Inst()
	if inst.IsSdwa {
		log.Panicf("SDWA for VOP3A instruction opcode  %d not implemented \n", inst.Opcode)
	}
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := math.Float64frombits(applyF64Modifier(state.ReadOperand(inst.Src0, i), 0, inst))
		src1 := math.Float64frombits(applyF64Modifier(state.ReadOperand(inst.Src1, i), 1, inst))
		dst := src0 * src1
		state.WriteOperand(inst.Dst, i, math.Float64bits(dst))
	}
}

func (u *ALU) runVDIVFMASF64(state emu.InstEmuState) {
	inst := state.Inst()
	if inst.IsSdwa {
		log.Panicf("SDWA for VOP3A instruction opcode  %d not implemented \n", inst.Opcode)
	}
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		vccVal := state.VCC() & (1 << uint(i))
		src0 := math.Float64frombits(applyF64Modifier(state.ReadOperand(inst.Src0, i), 0, inst))
		src1 := math.Float64frombits(applyF64Modifier(state.ReadOperand(inst.Src1, i), 1, inst))
		src2 := math.Float64frombits(applyF64Modifier(state.ReadOperand(inst.Src2, i), 2, inst))
		var dst float64
		if vccVal == 1 {
			dst = math.Pow(2.0, 64) * (src0*src1 + src2)
		} else {
			dst = src0*src1 + src2
		}
		state.WriteOperand(inst.Dst, i, math.Float64bits(dst))
	}
}

func (u *ALU) runVDIVFIXUPF64(state emu.InstEmuState) {
	inst := state.Inst()
	if inst.IsSdwa {
		log.Panicf("SDWA for VOP3A instruction opcode %d not implemented \n", inst.Opcode)
	}
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := applyF64Modifier(state.ReadOperand(inst.Src0, i), 0, inst)
		src1 := applyF64Modifier(state.ReadOperand(inst.Src1, i), 1, inst)
		src2 := applyF64Modifier(state.ReadOperand(inst.Src2, i), 2, inst)
		state.WriteOperand(inst.Dst, i, u.calculateDivFixUpF64(src0, src1, src2))
	}
}

//nolint:gocyclo,funlen
func (u *ALU) calculateDivFixUpF64(
	src0Bits, src1Bits, src2Bits uint64,
) uint64 {
	signS1 := src1Bits >> 63
	signS2 := src2Bits >> 63
	signOut := (signS1) ^ (signS2)

	src0 := math.Float64frombits(src0Bits)
	src1 := math.Float64frombits(src1Bits)
	src2 := math.Float64frombits(src2Bits)

	exponentSrc1 := (src1Bits << 1) >> 53
	exponentSrc2 := (src2Bits << 1) >> 53

	var dst float64

	nan := math.Float64frombits(0x7FFFFFFFFFFFFFFF)
	nanWithQuieting := math.Float64frombits(0x7FF8_0000_0000_0001)
	undetermined := float64(0xFFF8_0000_0000_0000)

	if src2 == nan {
		dst = nanWithQuieting
	} else if src1 == nan {
		dst = nanWithQuieting
	} else if (src1 == 0) && (src2 == 0) {
		dst = undetermined
	} else if u.isInfByInf(src1, src2) {
		dst = undetermined
	} else if src1 == 0 || (math.Abs(src2) == 0x7FF0000000000000 || math.Abs(src2) == 0xFFF0000000000000) {
		// x/0 , or inf / y
		if signOut == 1 {
			dst = 0xFFF0000000000000 // -INF
		} else {
			dst = 0x7FF0000000000000 // +INF
		}
	} else if (math.Abs(src1) == 0x7FF0000000000000 || math.Abs(src1) == 0xFFF0000000000000) || (src2 == 0) {
		// x/inf, 0/y
		if signOut == 1 {
			dst = 0x8000000000000000 // -0
		} else {
			dst = 0x0000000000000000 // +0
		}
	} else if u.isDIVFIXUPF64Overflow(exponentSrc1, exponentSrc2) {
		log.Panicf("Underflow for VOP3A instruction DIVFIXUPF64 not implemented \n")
	} else {
		if signOut == 1 {
			dst = math.Abs(src0) * (-1.0)
		} else {
			dst = math.Abs(src0)
		}
	}

	return math.Float64bits(dst)
}

func (u *ALU) isInfByInf(src1, src2 float64) bool {
	return (math.Abs(src1) == 0x7FF0000000000000 ||
		math.Abs(src1) == 0xFFF0000000000000) &&
		(math.Abs(src2) == 0x7FF0000000000000 ||
			math.Abs(src2) == 0xFFF0000000000000)
}

func (u *ALU) isDIVFIXUPF64Overflow(
	exponentSrc1, exponentSrc2 uint64,
) bool {
	return int64(exponentSrc2-exponentSrc1) < -1075 ||
		exponentSrc1 == 2047
}

func (u *ALU) runVMulLoU16(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < execLaneCount(state); i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := uint32(state.ReadOperand(inst.Src0, i)) & 0xffff
		src1 := uint32(state.ReadOperand(inst.Src1, i)) & 0xffff
		state.WriteOperand(inst.Dst, i, uint64(src0*src1))
	}
}

func (u *ALU) runVAddSubNcU16(state emu.InstEmuState, subtract bool) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < execLaneCount(state); i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := uint16(state.ReadOperand(inst.Src0, i))
		src1 := uint16(state.ReadOperand(inst.Src1, i))
		var result uint16
		if subtract {
			result = src0 - src1
		} else {
			result = src0 + src1
		}
		state.WriteOperand(inst.Dst, i, uint64(result))
	}
}

func (u *ALU) runVMinMaxU16(state emu.InstEmuState, isMax bool) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < execLaneCount(state); i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := uint16(state.ReadOperand(inst.Src0, i))
		src1 := uint16(state.ReadOperand(inst.Src1, i))
		result := min(src0, src1)
		if isMax {
			result = max(src0, src1)
		}
		state.WriteOperand(inst.Dst, i, uint64(result))
	}
}

func (u *ALU) runVMaxI16(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < execLaneCount(state); i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := int16(state.ReadOperand(inst.Src0, i))
		src1 := int16(state.ReadOperand(inst.Src1, i))
		state.WriteOperand(inst.Dst, i, uint64(uint16(max(src0, src1))))
	}
}

func (u *ALU) runVMinI16(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < execLaneCount(state); i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := int16(state.ReadOperand(inst.Src0, i))
		src1 := int16(state.ReadOperand(inst.Src1, i))
		state.WriteOperand(inst.Dst, i, uint64(uint16(min(src0, src1))))
	}
}

func (u *ALU) runVLshlrevB16(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < execLaneCount(state); i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		shift := uint32(state.ReadOperand(inst.Src0, i)) & 0xf
		value := uint16(state.ReadOperand(inst.Src1, i))
		state.WriteOperand(inst.Dst, i, uint64(value<<shift))
	}
}

func (u *ALU) runVOrB16(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < execLaneCount(state); i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := uint16(state.ReadOperand(inst.Src0, i))
		src1 := uint16(state.ReadOperand(inst.Src1, i))
		state.WriteOperand(inst.Dst, i, uint64(src0|src1))
	}
}

func (u *ALU) runVMadU32U24(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < execLaneCount(state); i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := uint32(state.ReadOperand(inst.Src0, i)) & 0xffffff
		src1 := uint32(state.ReadOperand(inst.Src1, i)) & 0xffffff
		src2 := uint32(state.ReadOperand(inst.Src2, i))
		state.WriteOperand(inst.Dst, i, uint64(src0*src1+src2))
	}
}

func (u *ALU) runVXNORB32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < execLaneCount(state); i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := uint32(state.ReadOperand(inst.Src0, i))
		src1 := uint32(state.ReadOperand(inst.Src1, i))
		state.WriteOperand(inst.Dst, i, uint64(^(src0 ^ src1)))
	}
}

func (u *ALU) runVSUBNCU32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < execLaneCount(state); i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := uint32(state.ReadOperand(inst.Src0, i))
		src1 := uint32(state.ReadOperand(inst.Src1, i))
		state.WriteOperand(inst.Dst, i, uint64(src0-src1))
	}
}

func (u *ALU) runVSUBREVNCU32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < execLaneCount(state); i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := uint32(state.ReadOperand(inst.Src0, i))
		src1 := uint32(state.ReadOperand(inst.Src1, i))
		state.WriteOperand(inst.Dst, i, uint64(src1-src0))
	}
}

func (u *ALU) runVXOR3B32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < execLaneCount(state); i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := uint32(state.ReadOperand(inst.Src0, i))
		src1 := uint32(state.ReadOperand(inst.Src1, i))
		src2 := uint32(state.ReadOperand(inst.Src2, i))
		state.WriteOperand(inst.Dst, i, uint64(src0^src1^src2))
	}
}

func (u *ALU) runVFMAF32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < execLaneCount(state); i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src0, i), 0, inst)))
		src1 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src1, i), 1, inst)))
		src2 := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src2, i), 2, inst)))
		res := float32(math.FMA(float64(src0), float64(src1), float64(src2)))
		state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(res)))
	}
}

func (u *ALU) runVFMACF32E64(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < execLaneCount(state); i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := math.Float32frombits(uint32(state.ReadOperand(inst.Src0, i)))
		src1 := math.Float32frombits(uint32(state.ReadOperand(inst.Src1, i)))
		src2 := math.Float32frombits(uint32(state.ReadOperand(inst.Src2, i)))
		state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(src0*src1+src2)))
	}
}

func (u *ALU) runVXADU32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < execLaneCount(state); i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src0 := uint32(state.ReadOperand(inst.Src0, i))
		src1 := uint32(state.ReadOperand(inst.Src1, i))
		src2 := uint32(state.ReadOperand(inst.Src2, i))
		state.WriteOperand(inst.Dst, i, uint64((src0^src1)+src2))
	}
}

func (u *ALU) runVPERMLANE16B32(state emu.InstEmuState, crossRow bool) {
	inst := state.Inst()
	exec := state.EXEC()
	laneCount := execLaneCount(state)
	var tmp [64]uint32
	for i := 0; i < laneCount; i++ {
		tmp[i] = uint32(state.ReadOperand(inst.Src0, i))
	}
	laneSel := uint64(uint32(state.ReadOperand(inst.Src1, 0))) |
		(uint64(uint32(state.ReadOperand(inst.Src2, 0))) << 32)
	fi := inst.OpSel&1 != 0
	bc := inst.OpSel&2 != 0

	rows := laneCount / 16
	for row := 0; row < rows; row++ {
		srcRow := row
		if crossRow {
			srcRow = row ^ 1
		}
		for i := 0; i < 16; i++ {
			dstLane := row*16 + i
			if exec&(1<<uint(dstLane)) == 0 {
				continue
			}
			sel := int((laneSel >> uint(i*4)) & 0xf)
			srcLane := srcRow*16 + sel
			if exec&(1<<uint(srcLane)) != 0 || fi {
				state.WriteOperand(inst.Dst, dstLane, uint64(tmp[srcLane]))
			} else if bc {
				state.WriteOperand(inst.Dst, dstLane, 0)
			}
		}
	}
}

func (u *ALU) runVREADLANEB32(state emu.InstEmuState) {
	inst := state.Inst()
	laneMask := uint32(execLaneCount(state) - 1)
	lane := int(uint32(state.ReadOperand(inst.Src1, 0)) & laneMask)
	// Per RDNA 3.5 ISA, V_READLANE_B32 ignores EXEC for the source VGPR read.
	val := uint32(state.ReadOperand(inst.Src0, lane))
	state.WriteOperand(inst.Dst, 0, uint64(val))
}
