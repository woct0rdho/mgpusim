package cu

import "github.com/sarchlab/mgpusim/v5/amd/insts"

// The gfx1151 WMMA and hazard probes separate a WMMA's 1-cycle issue
// occupancy from its matrix-pipe service and 8-entry per-SIMD post-issue FIFO.
// Native v_wmma_f32_16x16x16_f16 takes wmmaPipeInterval (32 cycles) when its
// 4-bank VGPR operand reads ({A%4}, {B%4 if B!=A}, {C%4, (C+1)%4}) are
// conflict-free, and adds 1 cycle per extra bank conflict (33 or 34 cycles);
// same-wave back-to-back C-reuse with >=1 bank conflict takes 34 cycles
// (verified across all 40 cells of the gfx1151 4x4 A/B/C bank matrix).
const (
	wmmaExecutionCycles       = 1
	wmmaPipeInterval          = 32
	wmmaMaxBankConflictCycles = 2
	// wmmaVALUSwitchCycles is the 1-cycle shared vector/matrix datapath
	// turnaround when a WMMA starts behind a queued ordinary VALU/VOPD op
	// (wmma-dualwave-scheduler chain/novopd/ratio-vop2/ratio-vopd, Study A3
	// vmov7_m11, and Study A2 dep_valu_0_m11).
	wmmaVALUSwitchCycles = 1

	// Multi-pass main-pipe VALU and separate TRANS32 pipe timings measured on
	// gfx1151 (launch-epilogue-valu-probe Study 4A):
	//   - Half-rate 64-bit VALU (v_lshlrev_b64 etc.): 2 passes/op, 6-cy lat.
	//   - Quarter-rate main-pipe VALU (v_mul_lo_u32 etc.): 4 passes/op, 8-cy lat.
	//   - Separate parallel TRANS32 pipe (v_exp_f32, v_rcp_f32, ...): 4 passes/op
	//     independent of main VALU pipe, 10-cy RAW and TRANS32_DEP_* latency.
	halfRateVALUPasses    = 2
	quarterRateVALUPasses = 4
	trans32PipePasses     = 4
	trans32ResultLatency  = 10
	// wmmaWritebackTailCycles is the VGPR writeback tail after matrix-pipe
	// service before a dependent VALU instruction can read the result (Study A2
	// dep_valu_0: 34 + 6 + 1 = 41 cycles/iter; depctr_va_vdst(0) = end + 6 + 12).
	wmmaWritebackTailCycles = 6
	// wmmaOperandReadLeadCycles is the lead cycles inside a WMMA's matrix
	// execution before its source VGPRs are consumed (Study A2 dep_valu_0_m01:
	// 33 + 6 + 5 - 3 = 41 cycles; dab-128: 34 + (6 - 3) + 34 = 71 cycles).
	wmmaOperandReadLeadCycles = 3
	// wmmaDelayALULatency is the uncongested s_delay_alu VALU_DEP_* release
	// offset after WMMA issue (ATT b2_dly1md / dep_valu_1 / indep_valu_1: +9).
	wmmaDelayALULatency = 9
	// valuDelayTrackedDepth is the 5-entry back-end execution queue depth
	// tracked by s_delay_alu (1 executing + 4 queued). The remaining 3 entries
	// of the 8-entry post-issue FIFO form the front-end admission buffer; an
	// instruction admitted behind >= 5 older ops releases s_delay_alu
	// valuDelayQueueTailCycles after the (k-4)-th oldest credit frees.
	valuDelayTrackedDepth    = 5
	valuDelayQueueTailCycles = 7

	// valuPostIssueDepth is the total per-SIMD post-issue FIFO and pipeline
	// credit capacity shared by WMMA, VOPD, and ordinary VALU instructions on
	// RDNA3.5 (1 instruction executing plus 7 queued). When all 8 credits are
	// occupied, both VALU and SALU dispatch on that SIMD stall until a credit
	// returns (valuCreditTailCycles after pipe completion).
	valuPostIssueDepth   = 8
	valuCreditTailCycles = 7
	// valuFIFODepth is the 3-entry queued back-end execution FIFO depth for
	// ordinary VALU/VOPD and TRANS32 ops per SIMD (verified by lds-fragment
	// barrier_skew16_mff SQ_WAIT_INST_VALU, issue-scale valu_only, and
	// launch-epilogue-valu Study 4A).
	valuFIFODepth   = 3
	valuFIFOLatency = 5

	// RDNA 3.5 VALU VCC carry/compare scoreboard durations (cycles):
	//   - rdna35VCCBusyCycles (17): VALU->SALU VCC reader hazard (att-lu).
	//   - rdna35VALUVCCRAWCycles (3): same-wave VALU->VALU VCC carry RAW
	//     (Study 4A op14/op15, 1x_co+ci_vcc).
	//   - rdna35VALUVCCWAWCycles (2): same-wave VALU->VALU VCC WAW
	//     (Study 4A 8x_co_vcc).
	rdna35VCCBusyCycles    = 17
	rdna35VALUVCCRAWCycles = 3
	rdna35VALUVCCWAWCycles = 2

	// RDNA 3.5 WMMA accesses the SIMD VGPR file in a 5-cycle window starting
	// at Start+8 per matrix pass (Study B2 ds_load_b128 phase sweep: 5
	// colliding phases at ph=7,9,10,11,12 out of 34; Study B1 async ds/global
	// loads: 0.12-0.16 cy/op on WMMA, 0 cycles on peer). Same-SIMD LDS/VMEM
	// VGPR accesses win arbitration with zero deferral and slip the active
	// WMMA by 1 cycle.
	wmmaVGPRWindowStart = 8
	wmmaVGPRWindowWidth = 5

	// wmmaToDSCompletionHoldoffCycles is the measured interval from a WMMA
	// matrix-pipe completion to the same wave's next DS issue (ATT: VALU/VOPD
	// result writeback takes 16 cycles; a WMMA issues to DS after 51 cycles,
	// i.e. completion + 18). The dependency is per-wave VA_VDST == 0.
	wmmaToDSCompletionHoldoffCycles = 18
	// valuToDSIssueCycles is the measured per-wave VALU/VOPD issue-to-DS
	// spacing from same-wave ATT traces (16 cycles).
	valuToDSIssueCycles = 16
	// dsToVALUBaseCycles is the per-wave VM_VSRC spacing after DS issue. The
	// measured issue spacing is 6 blocked cycles plus the instruction's send
	// occupancy (loads 1 cycle, stores 1 + bytes/4 cycles).
	dsToVALUBaseCycles = 6
	// ldsSubDwordStoreExtraCycles is the measured extra store replay latency
	// when a misaligned store address is not dword aligned (b32/b64/b128:
	// +31 cycles in addition to the 32-cycle serialized unaligned service).
	ldsSubDwordStoreExtraCycles = 31

	// vopdExecutionCycles is the issue occupancy of a dual-VALU VOPD
	// instruction. A VOPD is one issue slot for two independent operations,
	// not two separate VALU instructions.
	vopdExecutionCycles = 1

	// RDNA3.5 result latencies used by the register scoreboard and by
	// s_delay_alu. Ordinary VALU results are usable four cycles after issue (issue-scale-probe
	// Study 1c: four independent accumulators sustain 1 VALU/cycle);
	// scalar ALU results after two (issue-scale-probe Study 1a).
	// Silicon microprobes (probe_isa_interlocks) additionally confirm:
	//   - Half-rate scalar integer multiply (s_mul_i32, s_mul_hi_u32): 2 cy/op
	//     issue cadence, 3-cycle RAW latency.
	//   - Scalar FPU (WriteSFPU: s_mul_f32, s_add_f32, s_cvt_*): 1 cy/op
	//     pipelined issue, 4-cycle RAW latency.
	valuResultLatency    = 4
	valuDelayLatency     = 5
	saluResultLatency    = 2
	saluMulPasses        = 2
	saluMulResultLatency = 3
	sfpuResultLatency    = 4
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
	if inst == nil {
		return false
	}
	return inst.InstName == "v_wmma_f32_16x16x16_f16" ||
		inst.InstName == "v_wmma_f32_16x16x16_bf16"
}

func isVOPDInst(inst *insts.Inst) bool {
	return inst != nil && (inst.InstName == "vopd" || inst.FormatType == insts.VOPD)
}
