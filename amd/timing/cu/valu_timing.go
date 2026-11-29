package cu

import "github.com/sarchlab/mgpusim/v5/amd/insts"

// wmmaExecutionCycles is the aggregate execution time of one wave32 WMMA
// instruction. The register-only dual-wave probe measures 32.8-33.6 cycles per
// WMMA per SIMD from one to eight waves, so 32 is a useful aggregate prior. It
// is not a per-wave latency or a WMMA/VALU co-issue calibration.
const wmmaExecutionCycles = 32

// vopdExecutionCycles is the first-order issue occupancy of a dual-VALU VOPD
// instruction. A VOPD is one issue slot for two independent operations, not two
// separate VALU instructions. Two cycles is a provisional prior from the
// WMMA/VALU interleave probe; it does not yet model co-issue with WMMA.
const vopdExecutionCycles = 2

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
