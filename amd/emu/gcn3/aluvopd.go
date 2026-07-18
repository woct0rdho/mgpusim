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
	exec := state.EXEC()
	laneStates := make([]vopdLaneState, 64)

	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		laneStates[i] = vopdLaneState{
			xSrc0:  state.ReadOperand(inst.VOPDSrc0X, i),
			xSrc1:  state.ReadOperand(inst.VOPDSrc1X, i),
			ySrc0:  state.ReadOperand(inst.VOPDSrc0Y, i),
			ySrc1:  state.ReadOperand(inst.VOPDSrc1Y, i),
			active: true,
		}
	}

	for i, lane := range laneStates {
		if !lane.active {
			continue
		}

		state.WriteOperand(
			inst.VOPDDstX,
			i,
			u.vopdResult(inst.VOPDXInstName, lane.xSrc0, lane.xSrc1),
		)
		state.WriteOperand(
			inst.VOPDDstY,
			i,
			u.vopdResult(inst.VOPDYInstName, lane.ySrc0, lane.ySrc1),
		)
	}
}

func (u *ALU) vopdResult(instName string, src0, src1 uint64) uint64 {
	switch instName {
	case "v_dual_mov_b32":
		return src0
	case "v_dual_add_f32":
		lhs := math.Float32frombits(uint32(src0))
		rhs := math.Float32frombits(uint32(src1))
		return uint64(math.Float32bits(lhs + rhs))
	case "v_dual_mul_f32":
		lhs := math.Float32frombits(uint32(src0))
		rhs := math.Float32frombits(uint32(src1))
		return uint64(math.Float32bits(lhs * rhs))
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
