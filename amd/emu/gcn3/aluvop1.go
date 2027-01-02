package gcn3

import (
	"log"
	"math"

	"github.com/sarchlab/mgpusim/v5/amd/emu"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

//nolint:gocyclo,funlen
func (u *ALU) runVOP1(state emu.InstEmuState) {
	switch vop1InstName(state.Inst()) {
	case "v_nop":
		// No architectural effect; the issue slot and pipe advance normally.
	case "v_mov_b32_e32":
		u.runVMOVB32(state)
	case "v_readfirstlane_b32":
		u.runVREADFIRSTLANEB32(state)
	case "v_cvt_f64_i32_e32":
		u.runVCVTF64I32(state)
	case "v_cvt_f32_i32":
		u.runVCVTF32I32(state)
	case "v_cvt_f32_u32_e32":
		u.runVCVTF32U32(state)
	case "v_cvt_u32_f32_e32":
		u.runVCVTU32F32(state)
	case "v_cvt_i32_f32_e32":
		u.runVCVTI32F32(state)
	case "v_cvt_f16_f32":
		u.runVCVTF16F32(state)
	case "v_cvt_f32_f16":
		u.runVCVTF32F16(state)
	case "v_cvt_f32_f64_e32":
		u.runVCVTF32F64(state)
	case "v_cvt_f64_f32_e32":
		u.runVCVTF64F32(state)
	case "v_cvt_f32_ubyte0":
		u.runVCVTF32UBYTE0(state)
	case "v_trunc_f32_e32":
		u.runTRUNKF32(state)
	case "v_mov_b16_e32":
		u.runVMOVB16E32(state)
	case "v_rndne_f32_e32":
		u.runRNDNEF32(state)
	case "v_exp_f32_e32":
		u.runEXPF32(state)
	case "v_exp_f16_e32":
		u.runEXPF16(state)
	case "v_log_f32":
		u.runLOGF32(state)
	case "v_cvt_i32_i16":
		u.runVCvtI32I16(state)
	case "v_cvt_u32_u16":
		u.runVCvtU32U16(state)
	case "v_cvt_u16_f16":
		u.runVCvtU16F16(state)
	case "v_cvt_i16_f16":
		u.runVCvtI16F16(state)
	case "v_rcp_f32_e32", "v_rcp_iflag_f32_e32":
		u.runVRCPIFLAGF32(state)
	case "v_rsq_f32_e32":
		u.runVRSQF32(state)
	case "v_rcp_f64_e32":
		u.runVRCPF64(state)
	case "v_sqrt_f32_e32":
		u.runVSQRTF32(state)
	case "v_not_b32_e32":
		u.runVNOTB32(state)
	case "v_bfrev_b32_e32":
		u.runBFREVB32(state)
	case "v_log_legacy_f32":
		u.runLogLegacyF32(state)
	default:
		inst := state.Inst()
		log.Panicf("Opcode %d for VOP1 format is not implemented", inst.Opcode)
	}
}

var vop1SemanticNames = map[insts.Opcode]string{
	1:  "v_mov_b32_e32",
	2:  "v_readfirstlane_b32",
	4:  "v_cvt_f64_i32_e32",
	5:  "v_cvt_f32_i32",
	6:  "v_cvt_f32_u32_e32",
	7:  "v_cvt_u32_f32_e32",
	8:  "v_cvt_i32_f32_e32",
	10: "v_cvt_f16_f32",
	11: "v_cvt_f32_f16",
	15: "v_cvt_f32_f64_e32",
	16: "v_cvt_f64_f32_e32",
	17: "v_cvt_f32_ubyte0",
	28: "v_trunc_f32_e32",
	30: "v_rndne_f32_e32",
	32: "v_exp_f32_e32",
	33: "v_log_f32",
	34: "v_rcp_f32_e32",
	35: "v_rcp_iflag_f32_e32",
	36: "v_rsq_f32_e32",
	37: "v_rcp_f64_e32",
	39: "v_sqrt_f32_e32",
	43: "v_not_b32_e32",
	44: "v_bfrev_b32_e32",
	76: "v_log_legacy_f32",
}

func vop1InstName(inst *insts.Inst) string {
	if inst.InstName != "" {
		return inst.InstName
	}

	return vop1SemanticNames[inst.Opcode]
}

func (u *ALU) runVMOVB32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src0 := state.ReadOperand(inst.Src0, i)
		state.WriteOperand(inst.Dst, i, src0)
	}
}

func (u *ALU) runVMOVB16E32(state emu.InstEmuState) {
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

func (u *ALU) runVREADFIRSTLANEB32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	var laneid int
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		laneid = i
		break
	}

	src0 := state.ReadOperand(inst.Src0, laneid)
	for i := 0; i < 64; i++ {
		state.WriteOperand(inst.Dst, i, src0)
	}
}

func (u *ALU) runVCVTF64I32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src0 := state.ReadOperand(inst.Src0, i)
		dst := math.Float64bits(float64(int32(src0)))
		state.WriteOperand(inst.Dst, i, dst)
	}
}

func (u *ALU) runVCVTF32I32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src0 := state.ReadOperand(inst.Src0, i)
		dst := uint64(math.Float32bits(float32(int32(src0))))
		state.WriteOperand(inst.Dst, i, dst)
	}
}

func (u *ALU) runVCVTF32U32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src0 := state.ReadOperand(inst.Src0, i)
		dst := uint64(math.Float32bits(float32(uint32(src0))))
		state.WriteOperand(inst.Dst, i, dst)
	}
}

func (u *ALU) runVCVTU32F32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src := math.Float32frombits(uint32(state.ReadOperand(inst.Src0, i)))

		var dst uint64
		if math.IsNaN(float64(src)) {
			dst = 0
		} else if src < 0 {
			dst = 0
		} else if uint64(src) > math.MaxUint32 {
			dst = math.MaxUint32
		} else {
			dst = uint64(src)
		}

		state.WriteOperand(inst.Dst, i, dst)
	}
}

func (u *ALU) runVCVTI32F32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src := math.Float32frombits(uint32(state.ReadOperand(inst.Src0, i)))
		var dst uint64
		if math.IsNaN(float64(src)) || math.IsNaN(float64(0-src)) {
			dst = 0
		} else if int32(src) > math.MaxInt32 {
			dst = math.MaxInt32
		} else if int32(src) < (0 - math.MaxInt32) {
			dst = uint64(int32ToBits(0 - math.MaxInt32))
		} else {
			dst = uint64(int32ToBits(int32(src)))
		}

		state.WriteOperand(inst.Dst, i, dst)
	}
}

func (u *ALU) runTRUNKF32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src := math.Float32frombits(uint32(state.ReadOperand(inst.Src0, i)))
		dst := float32(math.Trunc(float64(src)))
		state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(dst)))
	}
}

func (u *ALU) runRNDNEF32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src := math.Float32frombits(uint32(state.ReadOperand(inst.Src0, i)))
		dst := float32(math.RoundToEven(float64(src)))
		state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(dst)))
	}
}

func (u *ALU) runEXPF32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src := math.Float32frombits(uint32(applyF32Modifier(state.ReadOperand(inst.Src0, i), 0, inst)))
		dst := float32(math.Exp2(float64(src)))
		if inst.Clamp {
			dst = max(0, min(1, dst))
		}
		state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(dst)))
	}
}

func (u *ALU) runEXPF16(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	srcHi := inst.OpSel != 0
	dstHi := inst.OpSelHi != 0
	for i := 0; i < execLaneCount(state); i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		raw := uint32(state.ReadOperand(inst.Src0, i))
		half := uint16(raw)
		if srcHi {
			half = uint16(raw >> 16)
		}
		val := float16ToFloat32(half)
		if inst.Abs&1 != 0 {
			val = float32(math.Abs(float64(val)))
		}
		if inst.Neg&1 != 0 {
			val = -val
		}
		res := float32(math.Exp2(float64(val)))
		if inst.Clamp {
			res = max(0, min(1, res))
		}
		outHalf := uint32(float32ToFloat16(res))
		dst := uint32(state.ReadOperand(inst.Dst, i))
		if dstHi {
			dst = (dst & 0x0000ffff) | (outHalf << 16)
		} else {
			dst = (dst & 0xffff0000) | outHalf
		}
		state.WriteOperand(inst.Dst, i, uint64(dst))
	}
}

func (u *ALU) runLOGF32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src := math.Float32frombits(uint32(state.ReadOperand(inst.Src0, i)))
		dst := float32(math.Log2(float64(src)))
		state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(dst)))
	}
}

func (u *ALU) runVRSQF32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src := math.Float32frombits(uint32(state.ReadOperand(inst.Src0, i)))
		dst := float32(1.0 / math.Sqrt(float64(src)))
		state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(dst)))
	}
}

func (u *ALU) runVRCPIFLAGF32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src := math.Float32frombits(uint32(state.ReadOperand(inst.Src0, i)))
		dst := 1 / src
		state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(dst)))
	}
}

func (u *ALU) runVNOTB32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src := uint32(state.ReadOperand(inst.Src0, i))
		dst := ^src
		state.WriteOperand(inst.Dst, i, uint64(dst))
	}
}

func (u *ALU) runBFREVB32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src := uint32(state.ReadOperand(inst.Src0, i))
		dst := uint32(0)
		for j := 0; j < 32; j++ {
			bit := uint32(1 << (31 - j))
			bit = src & bit
			bit = bit >> (31 - j)
			bit = bit << j
			dst = dst | bit
		}
		state.WriteOperand(inst.Dst, i, uint64(dst))
	}
}

func (u *ALU) runVCVTF32UBYTE0(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src0 := state.ReadOperand(inst.Src0, i)
		state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(
			float32((uint32(src0)<<24)>>24))))
	}
}

func (u *ALU) runVCVTF64F32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src := math.Float32frombits(uint32(state.ReadOperand(inst.Src0, i)))
		state.WriteOperand(inst.Dst, i, math.Float64bits(float64(src)))
	}
}

func (u *ALU) runVRCPF64(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src := math.Float64frombits(state.ReadOperand(inst.Src0, i))
		dst := float64(1.0) / src
		state.WriteOperand(inst.Dst, i, math.Float64bits(dst))
	}
}

func (u *ALU) runVSQRTF32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src := math.Float32frombits(uint32(state.ReadOperand(inst.Src0, i)))
		dst := float32(math.Sqrt(float64(src)))
		state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(dst)))
	}
}

func (u *ALU) runVCVTF32F64(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src := math.Float64frombits(state.ReadOperand(inst.Src0, i))
		dst := float32(src)
		state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(dst)))
	}
}

func (u *ALU) runVCVTF16F32(state emu.InstEmuState) {
	inst := state.Inst()
	dstHi := inst.OpSelHi != 0
	forEachExecLane(state, func(i int) {
		src := math.Float32frombits(uint32(state.ReadOperand(inst.Src0, i)))
		f16 := uint32(float32ToFloat16(src))
		dst := uint32(state.ReadOperand(inst.Dst, i))
		if dstHi {
			dst = (dst & 0x0000ffff) | (f16 << 16)
		} else {
			dst = (dst & 0xffff0000) | f16
		}

		state.WriteOperand(inst.Dst, i, uint64(dst))
	})
}

func (u *ALU) runVCVTF32F16(state emu.InstEmuState) {
	inst := state.Inst()
	srcHi := inst.OpSel != 0
	forEachExecLane(state, func(i int) {
		raw := uint32(state.ReadOperand(inst.Src0, i))
		half := uint16(raw)
		if srcHi {
			half = uint16(raw >> 16)
		}
		f32 := float16ToFloat32(half)
		state.WriteOperand(inst.Dst, i, uint64(math.Float32bits(f32)))
	})
}

func (u *ALU) runLogLegacyF32(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		src0 := state.ReadOperand(inst.Src0, i)
		state.WriteOperand(inst.Dst, i, src0)
	}
}

func (u *ALU) runVCvtI32I16(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < execLaneCount(state); i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src := uint32(state.ReadOperand(inst.Src0, i))
		state.WriteOperand(inst.Dst, i, uint64(int32(int16(uint16(src)))))
	}
}

func (u *ALU) runVCvtU32U16(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < execLaneCount(state); i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src := uint32(state.ReadOperand(inst.Src0, i))
		state.WriteOperand(inst.Dst, i, uint64(uint32(uint16(src))))
	}
}

func (u *ALU) runVCvtU16F16(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < execLaneCount(state); i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src := uint16(state.ReadOperand(inst.Src0, i))
		value := float16ToFloat32(src)
		state.WriteOperand(inst.Dst, i, uint64(uint32(value)))
	}
}

func (u *ALU) runVCvtI16F16(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()
	for i := 0; i < execLaneCount(state); i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}
		src := uint16(state.ReadOperand(inst.Src0, i))
		value := int32(float16ToFloat32(src))
		state.WriteOperand(inst.Dst, i, uint64(uint32(int16(value))))
	}
}
