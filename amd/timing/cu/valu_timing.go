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

	// valuPostIssueDepth is the total per-SIMD post-issue FIFO and pipeline
	// credit capacity shared by WMMA, VOPD, and ordinary VALU instructions on
	// RDNA3.5 (1 instruction executing plus 7 queued behind an active WMMA).
	// Each admitted instruction returns its credit valuCreditTailCycles after
	// finishing its shared-pipe service window, matching the 33-cycle stall on
	// the eighth VALU instruction after a WMMA in single-wave ATT traces while
	// keeping pure VALU streams at one instruction per cycle.
	valuPostIssueDepth   = 8
	valuCreditTailCycles = 7
	// valuFIFODepth is the number of ordinary VALU/VOPD entries that may be
	// in flight per SIMD in the post-issue FIFO. The FIFO executes in order at
	// one entry per cycle and holds results for valuResultFIFOLatency cycles.
	valuFIFODepth   = 5
	valuFIFOLatency = 5
	// valuQueuedResultTail is the remaining writeback tail after a VALU/VOPD's
	// 1-cycle service behind a WMMA whose 32 dot2 passes freed the execution
	// input two cycles before WMMAPipeReady.
	valuQueuedResultTail = 2
	// wmmaDistinctOperandCycles is the extra VGPR-bank read cycle when a
	// non-C-reuse WMMA reads three distinct 8-VGPR operands (A != B plus C).
	wmmaDistinctOperandCycles = 1

	// wmmaWritebackHoldoffCycles is the measured interval from a WMMA's
	// matrix-pipe completion to the next LDS instruction issue on the same
	// SIMD. A wave32 FP32x8 WMMA writes 8 VGPRs per lane (1024 B); the
	// writeback burst plus the LDS issue-to-writeback reservation keeps LDS
	// issue off the SIMD for 18 cycles after WMMAPipeReady.
	wmmaWritebackHoldoffCycles = 18
	// vopdLDSWritebackHoldoffCycles is the measured interval from a VOPD
	// issue to the next LDS issue on the same SIMD. The dual-VALU result
	// burst occupies the writeback path before an LDS instruction can
	// reserve its destination burst.
	vopdLDSWritebackHoldoffCycles = 16
	// ldsLoadVALUIssueCycles is the VALU issue holdoff after an LDS load on
	// the same wave. ATT shows a 7-cycle load-to-VALU spacing, i.e. six
	// blocked cycles before the normal next-cycle issue edge.
	ldsLoadVALUIssueCycles = 6

	// vopdExecutionCycles is the issue occupancy of a dual-VALU VOPD
	// instruction. A VOPD is one issue slot for two independent operations,
	// not two separate VALU instructions.
	vopdExecutionCycles = 1

	// RDNA3.5 result latencies used by the register scoreboard and by
	// s_delay_alu. Ordinary VALU results are usable four cycles after issue (issue-scale-probe
	// Study 1c: four independent accumulators sustain 1 VALU/cycle);
	// scalar ALU results after two (issue-scale-probe Study 1a).
	valuResultLatency = 4
	valuDelayLatency  = 5
	saluResultLatency = 2
	// s_getreg_b32 drains the scalar pipeline before another s_getreg_b32.
	getregDrainCycles = 8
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
