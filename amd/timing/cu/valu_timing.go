package cu

import "github.com/sarchlab/mgpusim/v5/amd/insts"

// The gfx1151 WMMA probe separates the issue occupancy of a WMMA from its
// pipeline residency. ATT shows a WMMA occupying the SIMD issue slot for one
// cycle, while results become available through a per-SIMD FIFO that completes
// one WMMA every wmmaPipeInterval cycles. The FIFO holds wmmaPipeDepth
// instructions, so up to that many back-to-back WMMAs can be in the pipe
// before the issue stage stalls on pipe backpressure.
const (
	wmmaExecutionCycles = 1
	wmmaPipeInterval    = 33
	wmmaPipeDepth       = 4
	// A consumer that does not use the accumulator-forwarding path waits for
	// the matrix result writeback, one cycle above the pipe service interval.
	wmmaResultLatency = 35

	// vopdExecutionCycles is the issue occupancy of a dual-VALU VOPD
	// instruction. A VOPD is one issue slot for two independent operations,
	// not two separate VALU instructions.
	vopdExecutionCycles = 1

	// RDNA3.5 result latencies used by the register scoreboard and by
	// s_delay_alu. Ordinary VALU results are usable five cycles after issue;
	// scalar results after one.
	valuResultLatency = 5
	saluResultLatency = 1
)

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
