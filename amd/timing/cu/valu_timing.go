package cu

import (
	"strings"

	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

const (
	rdna35WMMALatency         = 32
	wave32WMMAPeerLoadLatency = 112
)

func valuExecLatency(cu *ComputeUnit, inst *insts.Inst, numSinglePrecisionUnit int) int {
	laneCount := 64
	if cu != nil && cu.comp.Spec().WavefrontSize > 0 {
		laneCount = cu.comp.Spec().WavefrontSize
	}

	switch {
	case isWMMAInst(inst):
		return rdna35WMMALatency * max(1, divideRoundUp(laneCount, 32))
	case isVOPDInst(inst):
		return divideRoundUp(laneCount, max(1, numSinglePrecisionUnit))
	case isFP64VALUInst(inst):
		return divideRoundUp(laneCount, max(1, numSinglePrecisionUnit/2))
	default:
		return divideRoundUp(laneCount, max(1, numSinglePrecisionUnit))
	}
}

func valuScoreboardLatency(inst *insts.Inst) int {
	switch {
	case isWMMAInst(inst):
		return rdna35WMMALatency
	case isVOPDInst(inst):
		return 2
	case isFP64VALUInst(inst):
		return 8
	default:
		return 4
	}
}

func valuMetricName(inst *insts.Inst) string {
	switch {
	case isWMMAInst(inst):
		return "wmma"
	case isVOPDInst(inst):
		return "vopd"
	default:
		return "valu"
	}
}

func isWMMAInst(inst *insts.Inst) bool {
	return inst != nil && inst.InstName == "v_wmma_f32_16x16x16_f16"
}

func isVOPDInst(inst *insts.Inst) bool {
	return inst != nil && (inst.InstName == "vopd" || inst.FormatType == insts.VOPD)
}

func isFP64VALUInst(inst *insts.Inst) bool {
	return inst != nil && strings.Contains(inst.InstName, "f64")
}
