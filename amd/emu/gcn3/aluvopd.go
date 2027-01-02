package gcn3

import (
	"log"
	"math"

	"github.com/sarchlab/mgpusim/v5/amd/emu"
)

type vopdLaneState struct {
	xSrc0  uint64
	xSrc1  uint64
	ySrc0  uint64
	ySrc1  uint64
	active bool
}

func (u *ALU) runVOPD(state emu.InstEmuState) {
	inst := state.Inst()
	laneStates := make([]vopdLaneState, execLaneCount(state))

	forEachExecLane(state, func(i int) {
		laneStates[i] = vopdLaneState{
			xSrc0:  state.ReadOperand(inst.VOPDSrc0X, i),
			xSrc1:  state.ReadOperand(inst.VOPDSrc1X, i),
			ySrc0:  state.ReadOperand(inst.VOPDSrc0Y, i),
			ySrc1:  state.ReadOperand(inst.VOPDSrc1Y, i),
			active: true,
		}
	})

	var lit uint32
	if inst.Src2 != nil {
		lit = inst.Src2.LiteralConstant
	}
	vcc := state.VCC()
	for i, lane := range laneStates {
		if !lane.active {
			continue
		}

		xDst := state.ReadOperand(inst.VOPDDstX, i)
		yDst := state.ReadOperand(inst.VOPDDstY, i)
		vccBit := vcc&(1<<uint(i)) != 0

		state.WriteOperand(
			inst.VOPDDstX,
			i,
			u.vopdResult(inst.VOPDXInstName, lane.xSrc0, lane.xSrc1, xDst, lit, vccBit),
		)
		state.WriteOperand(
			inst.VOPDDstY,
			i,
			u.vopdResult(inst.VOPDYInstName, lane.ySrc0, lane.ySrc1, yDst, lit, vccBit),
		)
	}
}

func (u *ALU) vopdResult(
	instName string,
	src0, src1, dst uint64,
	lit uint32,
	vccBit bool,
) uint64 {
	lhs := math.Float32frombits(uint32(src0))
	rhs := math.Float32frombits(uint32(src1))
	k := math.Float32frombits(lit)

	switch instName {
	case "v_dual_mov_b32":
		return src0
	case "v_dual_add_f32":
		return uint64(math.Float32bits(lhs + rhs))
	case "v_dual_mul_f32":
		return uint64(math.Float32bits(lhs * rhs))
	case "v_dual_fmac_f32":
		acc := math.Float32frombits(uint32(dst))
		return uint64(math.Float32bits(acc + lhs*rhs))
	case "v_dual_fmaak_f32":
		return uint64(math.Float32bits(float32(math.FMA(float64(lhs), float64(rhs), float64(k)))))
	case "v_dual_fmamk_f32":
		return uint64(math.Float32bits(float32(math.FMA(float64(lhs), float64(k), float64(rhs)))))
	case "v_dual_sub_f32":
		return uint64(math.Float32bits(lhs - rhs))
	case "v_dual_subrev_f32":
		return uint64(math.Float32bits(rhs - lhs))
	case "v_dual_mul_dx9_zero_f32":
		return 0
	case "v_dual_max_f32":
		return uint64(math.Float32bits(amdMaxF32(lhs, rhs)))
	case "v_dual_min_f32":
		return uint64(math.Float32bits(amdMinF32(lhs, rhs)))
	case "v_dual_cndmask_b32":
		if vccBit {
			return src1
		}
		return src0
	case "v_dual_add_nc_u32":
		return uint64(uint32(src0) + uint32(src1))
	case "v_dual_lshlrev_b32":
		return uint64(uint32(src1) << (uint32(src0) & 0x1f))
	case "v_dual_and_b32":
		return uint64(uint32(src0) & uint32(src1))
	default:
		log.Panicf("VOPD op %s is not implemented", instName)
		return 0
	}
}
