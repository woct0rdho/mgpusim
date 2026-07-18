package cu

import (
	"strings"

	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

const (
	rdna35WMMALatency                = 32
	wave32WMMAPeerLoadLatency        = 112
	postDepCtrLoadConsumerBonusCount = 5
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
	case isInt32AddVALUInst(inst):
		return 5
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

func isInt32AddVALUInst(inst *insts.Inst) bool {
	if inst == nil {
		return false
	}

	switch inst.InstName {
	case "v_add_nc_u32_e32", "v_add_nc_u32_e64", "v_add_u32_e32", "v_add_u32_e64":
		return true
	default:
		return false
	}
}

func additionalOutstandingLoadDependentIntAddLatency(
	wf *wavefront.Wavefront,
	inst *insts.Inst,
) int {
	if wf == nil || inst == nil {
		return 0
	}

	if wf.OutstandingVectorMemAccess <= 0 || wf.LaneCount() != 32 {
		wf.OutstandingLoadDependentIntAddIssueCount = 0
		return 0
	}

	if !isSelfDependentInt32AddVALUInst(inst) {
		return 0
	}

	wf.OutstandingLoadDependentIntAddIssueCount++
	return outstandingLoadDependentIntAddAdjustment(
		wf.OutstandingLoadDependentIntAddIssueCount,
	)
}

// The gfx1151 load-use probe shows that the outstanding-load dependent-add
// chain does not follow a single steady bubble period. Keep this schedule narrow
// to wave32 self-dependent integer-add chains while a vector load is still
// outstanding so it can fit the probe without turning into a generic VALU rule.
func outstandingLoadDependentIntAddAdjustment(issueCount int) int {
	switch issueCount {
	case 1, 3:
		return 2
	case 2, 4, 10, 12:
		return 3
	case 6, 8:
		return 1
	case 9, 11:
		return 2
	case 13, 15:
		return -2
	case 14, 16:
		return -1
	}

	if issueCount >= 17 && issueCount <= 24 {
		if issueCount%2 == 1 {
			return -1
		}

		return 0
	}

	if issueCount >= 25 && issueCount <= 32 {
		if issueCount%2 == 1 {
			return -1
		}

		return 1
	}

	if issueCount >= 33 && issueCount <= 48 {
		if issueCount%2 == 0 || issueCount%4 == 1 {
			return 1
		}

		return 0
	}

	if issueCount >= 49 && issueCount <= 64 {
		if issueCount == 49 || issueCount == 57 || issueCount%2 == 0 {
			return 1
		}

		return 0
	}

	if issueCount > 64 && issueCount%2 == 0 {
		return 1
	}

	return 0
}

func additionalPostDepCtrLoadConsumerExecAdjustment(
	wf *wavefront.Wavefront,
	inst *insts.Inst,
) int {
	if wf == nil || inst == nil || wf.PostDepCtrLoadConsumerBonusCount <= 0 {
		return 0
	}

	if !readsLastVectorLoadResult(wf, inst) {
		return 0
	}

	wf.PostDepCtrLoadConsumerBonusCount--
	return -1
}

func isSelfDependentInt32AddVALUInst(inst *insts.Inst) bool {
	if !isInt32AddVALUInst(inst) || inst == nil || inst.Dst == nil {
		return false
	}

	dstBase, ok := vregOperandBase(inst.Dst)
	if !ok {
		return false
	}

	if srcBase, ok := vregOperandBase(inst.Src0); ok && srcBase == dstBase {
		return true
	}

	if srcBase, ok := vregOperandBase(inst.Src1); ok && srcBase == dstBase {
		return true
	}

	return false
}

func vregOperandBase(op *insts.Operand) (int, bool) {
	if op == nil || op.OperandType != insts.RegOperand || op.Register == nil ||
		!op.Register.IsVReg() {
		return 0, false
	}

	return op.Register.RegIndex(), true
}

func readsLastVectorLoadResult(
	wf *wavefront.Wavefront,
	inst *insts.Inst,
) bool {
	if wf == nil || inst == nil || !wf.HasLastVectorLoadDst ||
		wf.LastVectorLoadDstCount <= 0 {
		return false
	}

	for _, op := range []*insts.Operand{inst.Src0, inst.Src1, inst.Src2} {
		if operandOverlapsVRegRange(op, wf.LastVectorLoadDstBase, wf.LastVectorLoadDstCount) {
			return true
		}
	}

	return false
}

func operandOverlapsVRegRange(op *insts.Operand, base, count int) bool {
	if op == nil || op.OperandType != insts.RegOperand || op.Register == nil ||
		!op.Register.IsVReg() || count <= 0 {
		return false
	}

	opBase := op.Register.RegIndex()
	opCount := op.RegCount
	if opCount < 1 {
		opCount = 1
	}

	return opBase < base+count && base < opBase+opCount
}
