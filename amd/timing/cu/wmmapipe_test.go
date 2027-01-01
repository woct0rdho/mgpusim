package cu

import (
	"testing"

	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

func makeTestWMMAInst(dst, src0, src1, src2 int) *insts.Inst {
	inst := insts.NewInst()
	inst.ExeUnit = insts.ExeUnitVALU
	inst.InstName = "v_wmma_f32_16x16x16_f16"
	inst.Dst = insts.NewVRegOperand(dst, dst, 8)
	inst.Src0 = insts.NewVRegOperand(src0, src0, 8)
	inst.Src1 = insts.NewVRegOperand(src1, src1, 8)
	inst.Src2 = insts.NewVRegOperand(src2, src2, 8)
	return inst
}

func makeTestVAddInst(dst, src0 int) *insts.Inst {
	inst := insts.NewInst()
	inst.ExeUnit = insts.ExeUnitVALU
	inst.Format = insts.FormatTable[insts.VOP2]
	inst.FormatType = insts.VOP2
	inst.InstName = "v_add_f32_e32"
	inst.Dst = insts.NewVRegOperand(dst, dst, 1)
	inst.Src0 = insts.NewVRegOperand(src0, src0, 1)
	return inst
}

func TestWMMAPipeSharedEightEntryFIFOAndSALUBackpressure(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	u := NewSIMDUnit(cu, "CU.SIMD0", nil)
	u.index = 0
	wf := newTestWave()
	peer := newTestWave()
	registerTestWave(cu, wf)
	registerTestWave(cu, peer)
	wf.execution().SIMDID = 0
	peer.execution().SIMDID = 0

	inst := makeTestWMMAInst(0, 16, 24, 0)
	completions := make([]uint64, 0, valuPostIssueDepth)
	for now := uint64(0); now < valuPostIssueDepth; now++ {
		if !u.canAcceptSALUFromVALUQueue(wf, now) {
			t.Fatalf("SALU rejected before 8-entry vector FIFO filled at %d", now)
		}
		completion, delayReady, ok := u.reserveWMMA(wf, inst, now)
		if !ok {
			t.Fatalf("WMMA %d rejected with open FIFO slot", now)
		}
		if now < valuDelayTrackedDepth && delayReady != now+wmmaDelayALULatency {
			t.Fatalf("uncongested WMMA %d delayReady=%d, want %d",
				now, delayReady, now+wmmaDelayALULatency)
		}
		if now >= valuDelayTrackedDepth {
			wantDelay := u.state().VALUCredits[now-valuDelayTrackedDepth].FreeCycle +
				valuDelayQueueTailCycles
			if delayReady != wantDelay {
				t.Fatalf("congested WMMA %d delayReady=%d, want %d",
					now, delayReady, wantDelay)
			}
		}
		completions = append(completions, completion)
	}

	if u.canAcceptWMMA(valuPostIssueDepth) {
		t.Fatal("shared FIFO accepted a ninth WMMA before the first credit freed")
	}
	if u.canAcceptSALUFromVALUQueue(wf, valuPostIssueDepth) {
		t.Fatal("staging-slot owner SALU not stalled when all 8 shared vector FIFO credits are occupied")
	}
	if !u.canAcceptSALUFromVALUQueue(peer, valuPostIssueDepth) {
		t.Fatal("peer wave SALU erroneously stalled by another wave's 8th staging slot")
	}
	firstFree := completions[0] + valuCreditTailCycles
	if got := u.nextVALUCreditFreeCycle(valuPostIssueDepth); got != firstFree {
		t.Fatalf("nextVALUCreditFreeCycle = %d, want %d", got, firstFree)
	}

	completion, _, ok := u.reserveWMMA(wf, inst, firstFree)
	if !ok {
		t.Fatal("FIFO did not free its first slot at its credit return cycle")
	}
	if completion <= completions[len(completions)-1] {
		t.Fatalf("completion after first slot freed = %d, want > %d",
			completion, completions[len(completions)-1])
	}
}

func TestWMMACReuse34vsIndependentAndCrossWave33(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	u := NewSIMDUnit(cu, "CU.SIMD0", nil)
	u.index = 0
	w0 := newTestWave()
	w1 := newTestWave()
	registerTestWave(cu, w0)
	registerTestWave(cu, w1)

	acc0 := makeTestWMMAInst(40, 16, 16, 40)       // A == B (broadcast)
	acc1 := makeTestWMMAInst(48, 16, 16, 48)       // A == B (broadcast)
	staggerAB := makeTestWMMAInst(48, 32, 17, 48)  // A%4=0 != B%4=1 (no bank conflict)
	distAB := makeTestWMMAInst(40, 16, 24, 40)     // A%4=0 == B%4=0 (4-bank conflict)

	// First A==B (bank 0), C=40 (bank 0 -> 1 bank conflict): 33 cycles.
	c0, _, ok := u.reserveWMMA(w0, acc0, 0)
	if !ok || c0 != 33 {
		t.Fatalf("first WMMA = (%d,%v), want (33,true)", c0, ok)
	}
	// Consecutive same-wave C-reuse (A==B, C=40 -> conflict=1): +34 cycles.
	c1, _, ok := u.reserveWMMA(w0, acc0, 1)
	if !ok || c1-c0 != 34 {
		t.Fatalf("same-wave C-reuse delta = %d, want 34", c1-c0)
	}
	// Independent accumulator on same wave (A==B, C=48 bank 0 -> conflict=1): +33 cycles.
	c2, _, ok := u.reserveWMMA(w0, acc1, 2)
	if !ok || c2-c1 != 33 {
		t.Fatalf("independent accumulator delta = %d, want 33", c2-c1)
	}
	// Cross-wave switch with bank-staggered distinct A!=B (A%4=0, B%4=1, C%4=0 -> conflict=1): +33 cycles.
	c3, _, ok := u.reserveWMMA(w1, staggerAB, 3)
	if !ok || c3-c2 != 33 {
		t.Fatalf("bank-staggered A%%4!=B%%4 delta = %d, want 33", c3-c2)
	}
	// Cross-wave same-bank distinct A!=B (A%4=0, B%4=0, C%4=0 -> conflict=2): +34 cycles.
	c4, _, ok := u.reserveWMMA(w0, distAB, 4)
	if !ok || c4-c3 != 34 {
		t.Fatalf("same-bank A%%4==B%%4 delta = %d, want 34", c4-c3)
	}
	// Same-wave C-reuse with same-bank A!=B stays +34 cycles (max 34, not 35).
	c5, _, ok := u.reserveWMMA(w0, distAB, 5)
	if !ok || c5-c4 != 34 {
		t.Fatalf("same-wave C-reuse same-bank A!=B delta = %d, want 34", c5-c4)
	}
}

func TestWMMAVALUSwitchTurnaroundAndCForwarding(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	u := NewSIMDUnit(cu, "CU.SIMD0", nil)
	u.index = 0
	w0 := newTestWave()
	w1 := newTestWave()
	registerTestWave(cu, w0)
	registerTestWave(cu, w1)
	w0.state().HasScoreboard = true

	// Independent VALU queued behind WMMA triggers a 1-cycle VALU->WMMA switch
	// turnaround on the shared vector/matrix pipe (33 + 1 VALU + 1 switch = 35),
	// without breaking C-accumulator forwarding on the same wave.
	acc0 := makeTestWMMAInst(40, 16, 16, 40)
	indepAdd := makeTestVAddInst(8, 8)
	s0, _, _ := u.reserveWMMA(w0, acc0, 0)
	w0.scoreboard().MarkBusy(acc0, int(s0+wmmaWritebackTailCycles))
	if _, _, ok := u.chargeVALUInstruction(w0, indepAdd, 1); !ok {
		t.Fatal("independent VALU behind WMMA rejected")
	}
	s1, _, ok := u.reserveWMMA(w0, acc0, 2)
	if !ok || s1-s0 != 35 {
		t.Fatalf("same-wave WMMA->indepVALU->WMMA delta = %d, want 35", s1-s0)
	}
	if _, _, ok := u.chargeVALUInstruction(w0, indepAdd, 3); !ok {
		t.Fatal("second independent VALU rejected")
	}
	s2, _, ok := u.reserveWMMA(w1, acc0, 4)
	if !ok || s2-s1 != 35 {
		t.Fatalf("cross-wave WMMA->indepVALU->WMMA delta = %d, want 35", s2-s1)
	}
}

func TestWMMAInPipeRAWToDependentVALU(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	u := NewSIMDUnit(cu, "CU.SIMD0", nil)
	u.index = 0
	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.state().HasScoreboard = true

	// WMMA (A==B) -> dependent VALU -> WMMA executes at 41 cy/iter.
	wmma := makeTestWMMAInst(40, 16, 16, 40)
	depAdd := makeTestVAddInst(40, 40)
	c0, _, ok := u.reserveWMMA(wf, wmma, 0)
	if !ok {
		t.Fatal("WMMA #1 rejected")
	}
	wf.scoreboard().MarkBusy(wmma, int(c0+wmmaWritebackTailCycles))
	wf.scoreboard().Tick()
	wf.scoreboard().Tick()
	ready, _, ok := u.chargeVALUInstruction(wf, depAdd, 2)
	if !ok {
		t.Fatal("dependent VALU behind WMMA rejected")
	}
	wantExec := c0 + wmmaWritebackTailCycles
	if got := u.state().VALUFIFO[0].ExecCycle; got != wantExec {
		t.Fatalf("dependent VALU exec = %d, want %d", got, wantExec)
	}
	if ready != wantExec+valuFIFOLatency {
		t.Fatalf("dependent VALU ready = %d, want %d", ready, wantExec+valuFIFOLatency)
	}
	wf.scoreboard().MarkBusy(depAdd, int(ready-2))
	wf.scoreboard().Tick()
	wf.scoreboard().Tick()
	// Next WMMA reads depAdd's overwritten v40 with wmmaOperandReadLeadCycles=3 -> 41 cy/iter.
	c1, _, ok := u.reserveWMMA(wf, wmma, 4)
	if !ok {
		t.Fatal("WMMA #2 rejected")
	}
	if got := c1 - c0; got != 41 {
		t.Fatalf("WMMA->depVALU->WMMA iteration delta = %d, want 41", got)
	}
}

func TestWMMAInPipeRAWToDependentWMMA(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	u := NewSIMDUnit(cu, "CU.SIMD0", nil)
	u.index = 0
	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.state().HasScoreboard = true

	// WMMA (A!=B) -> dependent WMMA (D->A): waits until writeback - 3-cycle lead (71 cy).
	wA := makeTestWMMAInst(40, 16, 24, 40)
	wB := makeTestWMMAInst(48, 40, 24, 48)
	d0, _, _ := u.reserveWMMA(wf, wA, 0)
	wf.scoreboard().MarkBusy(wA, int(d0+wmmaWritebackTailCycles))
	wf.scoreboard().Tick()
	d1, _, _ := u.reserveWMMA(wf, wB, 1)
	wantD1 := d0 + (wmmaWritebackTailCycles - wmmaOperandReadLeadCycles) + 34
	if d1 != wantD1 {
		t.Fatalf("WMMA D->A completion = %d, want %d", d1, wantD1)
	}
}

func TestDelayALUTrackerSaturationPerWave(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	u := NewSIMDUnit(cu, "CU.SIMD0", nil)
	u.index = 0
	cu.SIMDUnit = []SubComponent{u}
	sched := NewScheduler(cu, nil, nil)

	w0 := newTestWave()
	w1 := newTestWave()
	registerTestWave(cu, w0)
	registerTestWave(cu, w1)
	w0.execution().SIMDID = 0
	w1.execution().SIMDID = 0

	// Fill 6 credits owned by w0 (total=6 > 5, own=6 >= 5) -> DEP_4 saturates to DEP_1.
	inst := makeTestWMMAInst(40, 16, 24, 40)
	for i := uint64(0); i < 6; i++ {
		_, delayReady, _ := u.reserveWMMA(w0, inst, i)
		sched.recordVALUIssueCycle(w0, delayReady)
	}
	rule4 := wavefront.DelayALURule{InstructionOffset: 0, DependencyCode: 4}
	got, ok := delayALURuleReadyForWave(cu, w0, rule4, 6)
	if !ok || got != w0.execution().RecentVALUReadyCycles[0] {
		t.Fatalf("saturated single-wave DEP_4 ready = (%d,%v), want DEP_1 %d",
			got, ok, w0.execution().RecentVALUReadyCycles[0])
	}

	// Reset and split 6 credits across w0 (4) and w1 (2): total=6 > 5, own=4 < 5 -> NOT saturated.
	cu.comp.State.SIMDs[0] = SIMDState{LastWMMADstReg: -1}
	w0.execution().RecentVALUIssueCount = 0
	for i := uint64(0); i < 4; i++ {
		_, delayReady, _ := u.reserveWMMA(w0, inst, i)
		sched.recordVALUIssueCycle(w0, delayReady)
	}
	for i := uint64(4); i < 6; i++ {
		u.reserveWMMA(w1, inst, i)
	}
	got, ok = delayALURuleReadyForWave(cu, w0, rule4, 6)
	if !ok || got != w0.execution().RecentVALUReadyCycles[3] {
		t.Fatalf("unsaturated 2-wave DEP_4 ready = (%d,%v), want DEP_4 %d",
			got, ok, w0.execution().RecentVALUReadyCycles[3])
	}
}

func TestVALUPostIssueBackpressureBehindWMMA(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	u := NewSIMDUnit(cu, "CU.SIMD0", nil)
	u.index = 0
	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.execution().SIMDID = 0

	wmmaEnd, _, ok := u.reserveWMMA(wf, makeTestWMMAInst(40, 16, 24, 40), 0)
	if !ok {
		t.Fatal("initial WMMA rejected")
	}

	vadd := makeTestVAddInst(8, 8)
	for now := uint64(1); now < valuPostIssueDepth; now++ {
		if !u.canAcceptVALU(now) {
			t.Fatalf("VALU at cycle %d rejected before post-issue FIFO filled", now)
		}
		gotReady, _, ok := u.chargeVALUInstruction(wf, vadd, now)
		if !ok {
			t.Fatalf("VALU %d rejected", now)
		}
		wantReady := wmmaEnd + (now - 1) + valuFIFOLatency
		if gotReady != wantReady {
			t.Fatalf("queued VALU %d ready at %d, want %d", now, gotReady, wantReady)
		}
	}

	firstFree := wmmaEnd + valuCreditTailCycles
	for now := uint64(valuPostIssueDepth); now < firstFree; now++ {
		if u.canAcceptVALU(now) {
			t.Fatalf("eighth VALU accepted early at cycle %d, want blocked until %d",
				now, firstFree)
		}
	}

	if !u.canAcceptVALU(firstFree) {
		t.Fatalf("eighth VALU still blocked at credit-return cycle %d", firstFree)
	}
}

func TestPureVALUStreamSustainsOnePerCycle(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	u := NewSIMDUnit(cu, "CU.SIMD0", nil)
	u.index = 0
	wf := newTestWave()
	registerTestWave(cu, wf)
	vadd := makeTestVAddInst(8, 8)

	for now := uint64(0); now < 64; now++ {
		if !u.canAcceptVALU(now) {
			t.Fatalf("pure VALU stream stalled at cycle %d", now)
		}
		if _, _, ok := u.chargeVALUInstruction(wf, vadd, now); !ok {
			t.Fatalf("pure VALU stream charge failed at cycle %d", now)
		}
	}
}

func TestDelayALUPrecedesWMMAPipeInWaitTracker(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	u := NewSIMDUnit(cu, "CU.SIMD0", nil)
	u.index = 0
	cu.SIMDUnit = []SubComponent{u}

	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.execution().State = wavefront.WfReady
	wf.execution().SIMDID = 0

	inst := makeTestWMMAInst(40, 16, 24, 40)
	for now := uint64(0); now < valuPostIssueDepth; now++ {
		if _, _, ok := u.reserveWMMA(wf, inst, now); !ok {
			t.Fatalf("WMMA %d rejected", now)
		}
	}

	wf.execution().RecentVALUIssueCount = 1
	wf.execution().RecentVALUReadyCycles[0] = 100
	wf.execution().DelayALURules = []wavefront.DelayALURule{
		{InstructionOffset: 0, DependencyCode: 1},
	}

	wmma := testInst(testIDs.NewID(), inst)
	wf.setTestNextInst(wmma)

	tracker := NewWavefrontStateTracker(cu)
	if got := tracker.classifyIssueWait(wf); got != "delay_alu_wait" {
		t.Fatalf("classifyIssueWait = %q, want delay_alu_wait when Stage-1 delay_alu is active", got)
	}
}

func TestRDNA35WMMABankConflictMatrix(t *testing.T) {
	// Study 4B verified 4-bank VGPR cadence across {A%4}, {B%4 if B!=A},
	// {C%4, (C+1)%4}: 0 conflicts -> 32, 1 conflict -> 33, >=2 conflicts or
	// same-wave C-reuse with >=1 conflict -> 34.
	cases := []struct {
		name         string
		d, a, b, c   int
		cReuse       bool
		wantInterval uint64
	}{
		{"all_distinct_banks", 40, 16, 17, 42, false, 32},
		{"a_eq_b_distinct_c", 40, 16, 16, 42, false, 32},
		{"a_eq_b_hit_c", 40, 16, 16, 40, false, 33},
		{"a_eq_b_hit_c_creuse", 40, 16, 16, 40, true, 34},
		{"a_ne_b_same_bank_distinct_c", 40, 16, 20, 42, false, 33},
		{"a_ne_b_same_bank_hit_c", 40, 16, 20, 40, false, 34},
		{"a_ne_b_distinct_banks_hit_c", 40, 16, 17, 40, false, 33},
		{"a_ne_b_distinct_banks_hit_c_creuse", 40, 16, 17, 40, true, 34},
	}
	for _, tc := range cases {
		inst := makeTestWMMAInst(tc.d, tc.a, tc.b, tc.c)
		conflicts := wmmaOperandBankConflicts(inst)
		got := uint64(wmmaPipeInterval + conflicts)
		if tc.cReuse && conflicts > 0 {
			got = uint64(wmmaPipeInterval + wmmaMaxBankConflictCycles)
		}
		if got != tc.wantInterval {
			t.Fatalf("%s: interval = %d (conflicts=%d), want %d", tc.name, got, conflicts, tc.wantInterval)
		}
	}
}

func TestRDNA35HalfRateVALUAndTrans32Pipe(t *testing.T) {
	// Half-rate 64b VALU (2 passes/op) vs separate parallel TRANS32 pipe
	// (4 passes/op, 10-cycle ready, independent of main VALU issue port and
	// VALU_DEP_* s_delay_alu tracking).
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	u := NewSIMDUnit(cu, "CU.SIMD0", nil)
	u.index = 0
	cu.SIMDUnit = []SubComponent{u}
	sched := NewScheduler(cu, nil, nil)
	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.execution().SIMDID = 0

	shift64 := insts.NewInst()
	shift64.ExeUnit = insts.ExeUnitVALU
	shift64.InstName = "v_lshlrev_b64"
	if !isHalfRateVALU(shift64) {
		t.Fatal("v_lshlrev_b64 should be classified as half-rate VALU")
	}
	execEnd, ready, _, ok := u.chargeVALUInstructionWithExec(wf, shift64, 10)
	if !ok || execEnd != 11 || ready != 16 || u.state().VALUIssueFreeAt != 12 {
		t.Fatalf("v_lshlrev_b64 = (exec=%d ready=%d free=%d ok=%v), want (11,16,12,true)",
			execEnd, ready, u.state().VALUIssueFreeAt, ok)
	}

	exp32 := insts.NewInst()
	exp32.ExeUnit = insts.ExeUnitVALU
	exp32.InstName = "v_exp_f32"
	if !isTrans32VALU(exp32) {
		t.Fatal("v_exp_f32 should be classified as TRANS32")
	}
	// TRANS32 issues even while main-pipe VALUIssueFreeAt=12 is busy at cycle 11.
	tExec, tReady, tDelay, ok := u.chargeVALUInstructionWithExec(wf, exp32, 11)
	if !ok || tExec != 14 || tReady != 21 || tDelay != 21 || u.state().TransIssueFreeAt != 15 {
		t.Fatalf("v_exp_f32 = (exec=%d ready=%d delay=%d free=%d ok=%v), want (14,21,21,15,true)",
			tExec, tReady, tDelay, u.state().TransIssueFreeAt, ok)
	}
	sched.recordTransIssueCycle(wf, tDelay)
	// Ordinary VALU can issue in parallel at cycle 12 while TRANS32 is busy until 15.
	vadd := makeTestVAddInst(8, 8)
	if !u.canAcceptVALUFor(vadd, 12) {
		t.Fatal("ordinary VALU blocked by parallel TRANS32 pipe")
	}
	if u.canAcceptVALUFor(exp32, 12) {
		t.Fatal("second TRANS32 accepted before TransIssueFreeAt=15")
	}
	// TRANS32_DEP_1 (code 5) resolves to 21; VALU_DEP_1 (code 1) is independent.
	if got, ok := delayALUReadyCycle(wf.execution(), 5); !ok || got != 21 {
		t.Fatalf("TRANS32_DEP_1 = (%d,%v), want (21,true)", got, ok)
	}
	if _, ok := delayALUReadyCycle(wf.execution(), 1); ok {
		t.Fatal("VALU_DEP_1 should not observe TRANS32 history")
	}
}
