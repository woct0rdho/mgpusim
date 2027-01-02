package cu

import (
	"testing"

	"github.com/sarchlab/akita/v5/mem/memprotocol"
	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/akita/v5/sim/timing"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/kernels"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

func TestRDNA35ScalarUnitRetiresInOneCycle(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	alu := new(mockALU)
	unit := NewScalarUnit(cu, alu)
	unit.log2CachelineSize = 6

	wf := newTestWave()
	registerTestWave(cu, wf)
	inst := testInst(testIDs.NewID(), insts.NewInst())
	inst.FormatType = insts.SOP2
	inst.InstName = "s_add_u32"
	inst.ByteSize = 4
	wf.setTestInst(inst)
	wf.execution().State = wavefront.WfRunning
	wf.execution().PC = 0x100

	unit.AcceptWave(wf)
	if !unit.Run() {
		t.Fatal("RDNA 3.5 scalar unit made no progress")
	}
	if wf.execution().State != wavefront.WfReady {
		t.Fatalf("state = %v, want WfReady", wf.execution().State)
	}
	if wf.execution().PC != 0x104 {
		t.Fatalf("PC = %#x, want 0x104", wf.execution().PC)
	}
	if unit.state().Stages.Read != 0 {
		t.Fatal("scalar pipeline kept the wave in the read stage")
	}
}

func TestRDNA35BranchUnitsPerSIMD(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	b := MakeBuilder()
	b.spec = DefaultSpec()
	b.spec.ArchitectureType = arch.RDNA35
	b.spec.SIMDCount = 4
	b.resources.ALU = new(mockALU)
	b.equipScalarUnits(cu)

	if len(cu.BranchUnits) != 4 {
		t.Fatalf("branch units = %d, want 4", len(cu.BranchUnits))
	}
	for i, unit := range cu.BranchUnits {
		if unit.(*BranchUnit).index != i {
			t.Fatalf("branch unit %d has index %d", i, unit.(*BranchUnit).index)
		}
	}
}

func TestRDNA35ScalarFlagAndGetregRules(t *testing.T) {
	add := insts.NewInst()
	add.ExeUnit = insts.ExeUnitScalar
	add.FormatType = insts.SOP2
	add.InstName = "s_add_u32"
	if !writesSCC(add) {
		t.Fatal("s_add_u32 should write SCC")
	}
	if rdna35ScoreboardLatency(add) != saluResultLatency {
		t.Fatalf("s_add_u32 latency = %d", rdna35ScoreboardLatency(add))
	}

	cmp := insts.NewInst()
	cmp.ExeUnit = insts.ExeUnitScalar
	cmp.FormatType = insts.SOPC
	cmp.InstName = "s_cmp_lt_u32"
	if !writesSCC(cmp) {
		t.Fatal("s_cmp_lt_u32 should write SCC")
	}

	for _, tc := range []struct {
		name   string
		format insts.FormatType
	}{
		{"s_mov_b32", insts.SOP1},
		{"s_getreg_b32", insts.SOPK},
	} {
		inst := insts.NewInst()
		inst.ExeUnit = insts.ExeUnitScalar
		inst.FormatType = tc.format
		inst.InstName = tc.name
		if writesSCC(inst) {
			t.Fatalf("%s should not write SCC", tc.name)
		}
	}
	reg := insts.NewInst()
	reg.ExeUnit = insts.ExeUnitScalar
	reg.FormatType = insts.SOPK
	reg.InstName = "s_getreg_b32"
	if got := rdna35ScoreboardLatency(reg); got != 1 {
		t.Fatalf("s_getreg_b32 scoreboard latency = %d, want 1", got)
	}
}

//nolint:funlen
func TestRDNA35WaitCntDepCtrFieldDeadlines(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	sched := NewScheduler(cu, nil, nil)

	cases := []struct {
		name string
		set  func(*wavefront.ExecutionState, timing.VTimeInPicoSec)
		inst func(*insts.Inst)
	}{
		{"va_sdst", func(e *wavefront.ExecutionState, at timing.VTimeInPicoSec) {
			e.DepCtrVaSdstReady = at
		}, func(i *insts.Inst) {
			i.DepCtrVaSdst = 0
		}},
		{"va_vcc", func(e *wavefront.ExecutionState, at timing.VTimeInPicoSec) {
			e.DepCtrVaVccReady = at
		}, func(i *insts.Inst) {
			i.DepCtrVaVcc = 0
		}},
		{"sa_sdst", func(e *wavefront.ExecutionState, at timing.VTimeInPicoSec) {
			e.DepCtrSaSdstReady = at
		}, func(i *insts.Inst) {
			i.DepCtrSaSdst = 0
		}},
		{"va_ssrc", func(e *wavefront.ExecutionState, at timing.VTimeInPicoSec) {
			e.DepCtrVaSsrcReady = at
		}, func(i *insts.Inst) {
			i.DepCtrVaSsrc = 0
		}},
	}
	for _, tc := range cases {
		wf := newTestWave()
		registerTestWave(cu, wf)
		inst := insts.NewInst()
		inst.ExeUnit = insts.ExeUnitSpecial
		inst.FormatType = insts.SOPP
		inst.InstName = "s_waitcnt_depctr"
		inst.DepCtrHoldCnt = 1
		inst.DepCtrSaSdst = 1
		inst.DepCtrVaSdst = 7
		inst.DepCtrVaSsrc = 1
		inst.DepCtrVaVcc = 1
		inst.DepCtrVmVsrc = 7
		tc.inst(inst)
		wf.setTestInst(testInst(wf.cu.comp.NewID(), inst))
		wf.execution().State = wavefront.WfRunning
		tc.set(wf.execution(), cu.comp.Spec.Freq.NCyclesLater(5, 0))

		if progress, completed := sched.evalSWaitCntDepCtr(wf); progress || completed {
			t.Fatalf("%s did not wait for its producer deadline", tc.name)
		}
		if wf.execution().State != wavefront.WfRunning {
			t.Fatalf("%s released the wave early", tc.name)
		}
		tc.set(wf.execution(), 0)
		// The wait occupies its drain cycle after all deadlines have passed.
		if progress, completed := sched.evalSWaitCntDepCtr(wf); progress || completed {
			t.Fatalf("%s completed without the drain cycle", tc.name)
		}
		if progress, completed := sched.evalSWaitCntDepCtr(wf); !progress || !completed {
			t.Fatalf("%s did not complete after its deadline", tc.name)
		}
	}
}

func timingAt(cycle uint64) timing.VTimeInPicoSec {
	return timing.VTimeInPicoSec(cycle * 1000) // 1 GHz period is 1000 ps
}

func TestRDNA35PrefetchDistanceState(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	sched := NewScheduler(cu, nil, nil)
	wf := newTestWave()
	registerTestWave(cu, wf)
	inst := insts.NewInst()
	inst.ExeUnit = insts.ExeUnitSpecial
	inst.FormatType = insts.SOPP
	inst.InstName = "s_set_inst_prefetch_distance"
	inst.ByteSize = 4
	inst.SImm16 = insts.NewIntOperand(0, 3)
	wf.setTestInst(testInst(wf.cu.comp.NewID(), inst))
	wf.execution().State = wavefront.WfRunning

	if progress, completed := sched.evalSPrefetchDistance(wf); !progress || !completed {
		t.Fatal("s_set_inst_prefetch_distance did not complete")
	}
	if wf.execution().PrefetchDistance != 3 {
		t.Fatalf("prefetch distance = %d, want 3", wf.execution().PrefetchDistance)
	}
}

func TestRDNA35WakeupClearsSleepingWaves(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	sched := NewScheduler(cu, nil, nil)

	group := newTestRawGroup(nil, messaging.Msg{ID: testIDs.NewID()})
	w0 := newTestWave()
	w1 := newTestWave()
	setTestWaves(group, []*Wavefront{w0, w1})
	w0.state().SleepUntil = cu.comp.Spec.Freq.NCyclesLater(10, 0)
	w1.state().SleepUntil = cu.comp.Spec.Freq.NCyclesLater(10, 0)

	sched.evalSWakeup(w0)
	if w0.state().SleepUntil != 0 || w1.state().SleepUntil != 0 {
		t.Fatal("s_wakeup did not clear sleeping waves in the group")
	}
}

func TestRDNA35VALUFIFOCapacityAndDrain(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	simd := NewSIMDUnit(cu, "SIMD0", nil)
	cu.SIMDUnit = []SubComponent{simd}
	cu.comp.State.SIMDs = make([]SIMDState, 1)
	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.execution().SIMDID = 0

	inst := insts.NewInst()
	inst.ExeUnit = insts.ExeUnitVALU
	inst.FormatType = insts.VOP1
	inst.InstName = "v_add_nc_u32_e32"
	inst.ByteSize = 4

	for i := 0; i <= valuFIFODepth; i++ {
		ready, delayReady, ok := simd.chargeVALUInstruction(wf, inst, 0)
		if !ok {
			t.Fatalf("FIFO entry %d was rejected", i)
		}
		if ready != delayReady {
			t.Fatalf("entry %d ready=%d delayReady=%d", i, ready, delayReady)
		}
	}
	if _, _, ok := simd.chargeVALUInstruction(wf, inst, 0); ok {
		t.Fatal("FIFO accepted an entry beyond its depth")
	}
	if got := simd.waveVALUFIFOReady(wf.handle, 0); got < valuFIFOLatency {
		t.Fatalf("wave FIFO drain ready=%d, want at least %d", got, valuFIFOLatency)
	}
	simd.pruneVALUFIFO(uint64(100))
	if _, _, ok := simd.chargeVALUInstruction(wf, inst, uint64(100)); !ok {
		t.Fatal("FIFO did not release a drained entry")
	}
}

func setupFourWaveRDNA35Pool(t *testing.T) (*fakeEngine, *IssueArbiter, *WavefrontPool, []*Wavefront) {
	t.Helper()
	engine := newFakeEngine()
	cu := newTestComputeUnit("CU", engine)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.SIMDUnit = []SubComponent{NewSIMDUnit(cu, "SIMD0", nil)}
	cu.comp.State.SIMDs = make([]SIMDState, 1)
	pool := NewWavefrontPool(cu, 0, 10)

	waves := make([]*Wavefront, 4)
	for i := range waves {
		wf := newTestWave()
		registerTestWave(cu, wf)
		wf.execution().SIMDID = 0
		wf.execution().State = wavefront.WfReady
		valu := insts.NewInst()
		valu.ExeUnit = insts.ExeUnitVALU
		valu.FormatType = insts.VOP1
		valu.InstName = "v_add_nc_u32_e32"
		valu.ByteSize = 4
		wf.setTestNextInst(testInst(testIDs.NewID(), valu))
		testAddWave(pool, wf)
		waves[i] = wf
	}
	return engine, NewIssueArbiter(cu), pool, waves
}

func TestRDNA35FourCycleQuantumLFSRArbiterFairness(t *testing.T) {
	engine, arbiter, pool, waves := setupFourWaveRDNA35Pool(t)

	// Within the 4-cycle quantum, the selected wave retains the unit.
	engine.now = timing.VTimeInPicoSec(1000)
	first := arbiter.Arbitrate([]*WavefrontPool{pool})
	if len(first) != 1 {
		t.Fatalf("initial pick count = %d, want 1", len(first))
	}
	for cyc := uint64(2); cyc <= 4; cyc++ {
		engine.now = timing.VTimeInPicoSec(cyc * 1000)
		got := arbiter.Arbitrate([]*WavefrontPool{pool})
		if len(got) != 1 || got[0].UID != first[0].UID {
			t.Fatalf("cycle %d mid-quantum pick = %v, want %v", cyc, got, first[0])
		}
	}

	// Over many 4-cycle quanta, all 4 equal-priority waves receive balanced
	// shares (no static slot starvation across 4-wave SIMDs).
	counts := make(map[uint64]int, 4)
	for q := uint64(1); q <= 400; q++ {
		engine.now = timing.VTimeInPicoSec((1 + q*4) * 1000)
		got := arbiter.Arbitrate([]*WavefrontPool{pool})
		if len(got) != 1 {
			t.Fatalf("quantum %d pick count = %d, want 1", q, len(got))
		}
		counts[got[0].UID]++
	}
	for i, wf := range waves {
		if counts[wf.UID] < 60 || counts[wf.UID] > 140 {
			t.Fatalf("wave %d won %d/400 quanta, expected balanced share (~100)", i, counts[wf.UID])
		}
	}

	// Higher UserPriority strictly preempts equal-WaveAge peers immediately.
	waves[3].execution().UserPriority = 2
	engine.now = timing.VTimeInPicoSec((1 + 400*4 + 1) * 1000)
	got := arbiter.Arbitrate([]*WavefrontPool{pool})
	if len(got) != 1 || got[0].UID != waves[3].UID {
		t.Fatalf("high-priority pick = %v, want wave 3", got)
	}
}

func TestRDNA35SALUFIFODepthAndCrossWaveOverlap(t *testing.T) {
	cu := newTestComputeUnit("CU", newFakeEngine())
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	su := NewScalarUnit(cu, nil)
	w0 := newTestWave()
	w1 := newTestWave()
	registerTestWave(cu, w0)
	registerTestWave(cu, w1)

	// Dependent s_add_u32 chain: 8 instructions issue at 1/cycle (cycles 0..7)
	// while 4 execute at 2 cyc/op (0, 2, 4, 6), leaving 4 queued entries
	// (8, 10, 12, 14) so cycle 8 stalls until cycle 9 (matches salu_dep_ff ATT).
	var ready uint64
	for cyc := uint64(0); cyc < 8; cyc++ {
		opReady := ready
		if opReady < cyc {
			opReady = cyc
		}
		exec, nextReady, ok := su.chargeSALU(w0, cyc, opReady, 1, saluResultLatency)
		if !ok {
			t.Fatalf("dependent SALU %d rejected prematurely", cyc)
		}
		if exec != cyc*2 {
			t.Fatalf("dependent SALU %d exec=%d, want %d", cyc, exec, cyc*2)
		}
		ready = nextReady
	}
	if su.canAcceptSALU(8) {
		t.Fatal("4-entry SALU FIFO accepted a 5th queued entry at cycle 8")
	}
	if free := su.nextSALUFIFOFreeCycle(8); free != 9 {
		t.Fatalf("next free cycle = %d, want 9", free)
	}

	// At cycle 9, w0's cycle-8 op retires; an independent peer wave w1 enters
	// and executes 1 cycle after w0's last op (exec=15, eliminating the RAW
	// bubble at the cross-wave boundary).
	execW1, _, ok := su.chargeSALU(w1, 9, 9, 1, saluResultLatency)
	if !ok || execW1 != 15 {
		t.Fatalf("peer wave w1 exec=(%d,%v), want (15,true)", execW1, ok)
	}
}

func TestRDNA35HasPeerSMEMInFlight(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	p0 := NewWavefrontPool(cu, 0, 10)
	p1 := NewWavefrontPool(cu, 1, 10)
	cu.WfPools = []*WavefrontPool{p0, p1}

	w0 := newTestWave()
	w1 := newTestWave()
	w2 := newTestWave()
	registerTestWave(cu, w0)
	registerTestWave(cu, w1)
	registerTestWave(cu, w2)
	w0.execution().SIMDID = 0
	w1.execution().SIMDID = 0
	w2.execution().SIMDID = 1
	testAddWave(p0, w0)
	testAddWave(p0, w1)
	testAddWave(p1, w2)

	// Idle/VALU peer on same SIMD, LDS-only peer on same SIMD (lgkmcnt > 0
	// without in-flight SMEM), and active SMEM peer on another SIMD must not
	// trigger per-SIMD SMEM contention.
	w1.execution().OutstandingScalarMemAccess = 1
	cu.comp.State.Scalar = []ScalarAccessState{{WF: w2.handle}}
	if cu.hasPeerSMEMInFlight(w0) {
		t.Fatal("different-SIMD SMEM peer or same-SIMD LDS peer should not trigger SMEM contention")
	}

	// Active SMEM peer on the same SIMD triggers per-SIMD SMEM contention.
	cu.comp.State.Scalar = append(cu.comp.State.Scalar, ScalarAccessState{WF: w1.handle})
	if !cu.hasPeerSMEMInFlight(w0) {
		t.Fatal("same-SIMD SMEM peer with in-flight load was not detected")
	}
}

func TestRDNA35VALUFIFOBehindWMMANoDoubleGate(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	simd := NewSIMDUnit(cu, "SIMD0", nil)
	cu.SIMDUnit = []SubComponent{simd}
	cu.comp.State.SIMDs = make([]SIMDState, 1)

	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.execution().SIMDID = 0

	if _, _, ok := simd.reserveWMMA(wf, nil, 0); !ok {
		t.Fatal("failed to reserve WMMA")
	}
	vopd := insts.NewInst()
	vopd.ExeUnit = insts.ExeUnitVALU
	vopd.FormatType = insts.VOPD
	vopd.InstName = "v_dual_fmaak_f32"
	// With 1 WMMA occupying 1 of 8 shared credits, 7 subsequent VOPDs must be
	// admitted without being prematurely blocked at valuFIFODepth (5).
	for i := uint64(1); i <= 7; i++ {
		if _, _, ok := simd.chargeVALUInstruction(wf, vopd, i); !ok {
			t.Fatalf("VOPD %d behind active WMMA was blocked early (credits=%d)",
				i, len(simd.state().VALUCredits))
		}
	}
	if simd.canAcceptVALU(8) {
		t.Fatal("9th instruction exceeded 8-credit shared WMMA/VALU queue")
	}
}

func TestRDNA35QuarterRateVALUExecution(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	simd := NewSIMDUnit(cu, "SIMD0", nil)
	cu.SIMDUnit = []SubComponent{simd}
	cu.comp.State.SIMDs = make([]SIMDState, 1)

	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.execution().SIMDID = 0

	mul := insts.NewInst()
	mul.ExeUnit = insts.ExeUnitVALU
	mul.Format = insts.FormatTable[insts.VOP3a]
	mul.InstName = "v_mul_lo_u32"

	add := insts.NewInst()
	add.ExeUnit = insts.ExeUnitVALU
	add.Format = insts.FormatTable[insts.VOP2]
	add.InstName = "v_add_nc_u32"

	ready1, delay1, ok := simd.chargeVALUInstruction(wf, mul, 10)
	if !ok || ready1 != 18 || delay1 != 18 {
		t.Fatalf("first quarter-rate mul: ready=%d delay=%d ok=%v, want 18/18/true",
			ready1, delay1, ok)
	}
	// Study 4A (op18=50, op19=35): a 4-pass main-pipe VALU holds the main
	// VALU issue port for cycles 10..13; the next main-pipe VALU issues at
	// cycle 14 and completes at 14 + 5 = 19.
	if simd.canAcceptVALUFor(add, 11) || simd.canAcceptVALUFor(add, 13) {
		t.Fatal("main-pipe VALU accepted during quarter-rate mul 4-pass window")
	}
	ready2, _, ok := simd.chargeVALUInstruction(wf, add, 14)
	if !ok || ready2 != 19 {
		t.Fatalf("VALU after quarter-rate mul: ready=%d ok=%v, want 19/true",
			ready2, ok)
	}
}

func TestRDNA35TakenBranchFrontBufferMissDelaysL1IFetch(t *testing.T) {
	engine := newFakeEngine()
	engine.now = timing.VTimeInPicoSec(10000)
	cu := newTestComputeUnit("CU", engine)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.InstBlockByteSize = 64
	bu := NewBranchUnit(cu, nil)

	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.execution().SIMDID = 0
	wf.execution().State = wavefront.WfRunning
	br := insts.NewInst()
	br.ExeUnit = insts.ExeUnitBranch
	br.FormatType = insts.SOPP
	br.InstName = "s_cbranch_scc1"
	br.ByteSize = 4
	wf.setTestInst(testInst(testIDs.NewID(), br))
	wf.SetPC(0x4000)
	bu.state().BranchTaken = true
	bu.completeBranch(wf)

	wantBlockDelay := cu.comp.Spec.Freq.NCyclesLater(
		rdna35NotTakenBranchResolveCycles+frontBufferHitCycles, engine.now)
	if wf.execution().BlockFetchNotBefore != wantBlockDelay {
		t.Fatalf("BlockFetchNotBefore = %v, want %v on front-buffer miss",
			wf.execution().BlockFetchNotBefore, wantBlockDelay)
	}
	wantResolve := cu.comp.Spec.Freq.NCyclesLater(rdna35BranchResolveCycles, engine.now)
	if wf.state().BranchResolveNotBefore != wantResolve {
		t.Fatalf("BranchResolveNotBefore = %v, want %v",
			wf.state().BranchResolveNotBefore, wantResolve)
	}
	wantFetchWait := cu.comp.Spec.Freq.NCyclesLater(rdna35BranchFetchWaitCycles, engine.now)
	if wf.execution().FetchWaitNotBefore != wantFetchWait {
		t.Fatalf("FetchWaitNotBefore = %v, want %v",
			wf.execution().FetchWaitNotBefore, wantFetchWait)
	}
}

func TestRDNA35FrontBufferCoalescingOnlyOtherPrimaryWave(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	wa := newTestWave()
	wb := newTestWave()
	registerTestWave(cu, wa)
	registerTestWave(cu, wb)
	wa.execution().SIMDID = 0
	wb.execution().SIMDID = 0

	line := uint64(0x2000)
	cu.comp.State.InstFetch = []FetchState{{
		Line: line, PID: wb.PID(), SIMD: 0, WF: wa.handle,
	}}
	if !cu.hasPendingFetchLine(wb, line) {
		t.Fatal("other wave's primary pending line was not visible")
	}
	if cu.hasPendingFetchLine(wa, line) {
		t.Fatal("same wave must issue its own second block request")
	}
	cu.comp.State.InstFetch[0].Coalesced = true
	if cu.hasPendingFetchLine(wb, line) {
		t.Fatal("coalesced waiter must not count as a primary pending fill")
	}
}

func TestRDNA35PrefetchDistanceRetainsBehindPCBlocks(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.InstBlockByteSize = 64
	for _, tc := range []struct {
		pf       int
		wantPrev int
	}{{1, 128}, {2, 64}, {3, 0}} {
		wf := newTestWave()
		registerTestWave(cu, wf)
		state := wf.execution()
		state.PrefetchDistance = tc.pf
		state.InstBufferStartPC = 0x1000
		state.InstBuffer = make([]byte, 4*64)
		wf.SetPC(0x1080)
		cu.removeStaleInstBuffer(wf)
		if len(state.PrevInstBuffer) != tc.wantPrev {
			t.Fatalf("pf=%d retained %d behind bytes, want %d",
				tc.pf, len(state.PrevInstBuffer), tc.wantPrev)
		}
		if state.InstBufferStartPC != 0x1080 {
			t.Fatalf("pf=%d start=%#x, want 0x1080", tc.pf, state.InstBufferStartPC)
		}
	}
}

func TestRDNA35SMEMIssuePipelinesInOneCycle(t *testing.T) {
	cu := newTestComputeUnit("CU", newFakeEngine())
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.ToScalarMem = newFakePort("CU.ToScalarMem")
	cu.comp.Spec.ScalarMem = "ScalarMem"
	su := NewScalarUnit(cu, nil)
	su.log2CachelineSize = 6

	wf := newTestRawWave(kernels.NewWavefront(testIDs.NewID()))
	startTestWave(cu, wf)
	regAccessor := newMockRegFileAccessor()
	setTestAccessor(wf, regAccessor)
	inst := testInst(testIDs.NewID(), insts.NewInst())
	startTestInst(cu, inst.ID)
	inst.FormatType = insts.SMEM
	inst.Opcode = 0
	inst.Data = insts.NewSRegOperand(0, 0, 1)
	inst.Base = insts.NewSRegOperand(2, 2, 2)
	inst.Offset = insts.NewIntOperand(0, 0)
	wf.setTestInst(inst)
	regAccessor.setRegValue(insts.SReg(2), 2, 0, wf.execution().SRegOffset,
		insts.Uint64ToBytes(0x1000)[:8])

	su.AcceptWave(wf)
	if !su.Run() {
		t.Fatal("RDNA 3.5 scalar unit made no progress on SMEM load")
	}
	if wf.execution().State != wavefront.WfReady {
		t.Fatalf("wave state = %v, want WfReady after one SMEM issue cycle",
			wf.execution().State)
	}
	if wf.execution().PC != uint64(inst.ByteSize) {
		t.Fatalf("PC = %d, want %d", wf.execution().PC, inst.ByteSize)
	}
	if len(su.state().Reads) != 1 {
		t.Fatalf("queued scalar reads = %d, want 1", len(su.state().Reads))
	}
}

func TestRDNA35ClauseHandoverDoesNotBlockSpecialClause(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.SIMDUnit = []SubComponent{NewSIMDUnit(cu, "SIMD0", nil)}
	cu.comp.State.SIMDs = make([]SIMDState, 1)
	arbiter := NewIssueArbiter(cu)
	pool := NewWavefrontPool(cu, 0, 10)
	clauseWave := newTestWave()
	peer := newTestWave()
	for _, wf := range []*Wavefront{clauseWave, peer} {
		registerTestWave(cu, wf)
		wf.execution().SIMDID = 0
		wf.execution().State = wavefront.WfReady
		wf.execution().HasIssued = true
		testAddWave(pool, wf)
	}
	clauseWave.execution().ActiveClauseLength = 4
	clauseWave.execution().ActiveClauseExeUnit = insts.ExeUnitVALU
	valu := insts.NewInst()
	valu.ExeUnit = insts.ExeUnitVALU
	valu.FormatType = insts.VOP1
	valu.InstName = "v_add_nc_u32_e32"
	valu.ByteSize = 4
	clauseWave.setTestNextInst(testInst(testIDs.NewID(), valu))
	clause := insts.NewInst()
	clause.ExeUnit = insts.ExeUnitSpecial
	clause.FormatType = insts.SOPP
	clause.InstName = "s_clause"
	clause.ByteSize = 4
	peer.setTestNextInst(testInst(testIDs.NewID(), clause))

	candidates := arbiter.Arbitrate([]*WavefrontPool{pool})
	if len(candidates) != 2 ||
		!containsWaveUID(candidates, clauseWave.UID) ||
		!containsWaveUID(candidates, peer.UID) {
		t.Fatalf("clause handover candidates = %v, want clause owner and special peer",
			candidates)
	}
}

func containsWaveUID(waves []*Wavefront, uid uint64) bool {
	for _, wf := range waves {
		if wf.UID == uid {
			return true
		}
	}
	return false
}

func TestRDNA35FrontBufferStrictFIFOAndSALUDelayCycle(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.Freq = 1 * timing.GHz
	cu.comp.Spec.Log2CachelineSize = 7 // 128 B
	cu.comp.Spec.InstBlockByteSize = 64
	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.execution().SIMDID = 0

	line := make([]byte, 128)
	// Fill all 32 FIFO entries (0x0000..0x0f80), re-insert line 0 (must NOT
	// promote it to MRU), then insert line 32 (0x1000) and verify line 0 is evicted.
	for i := uint64(0); i < frontBufferLineLimit; i++ {
		cu.frontBufferInsert(wf, i*128, line)
	}
	cu.frontBufferInsert(wf, 0, line)
	cu.frontBufferInsert(wf, frontBufferLineLimit*128, line)
	if cu.frontBufferHasAddr(wf, 0) {
		t.Fatal("frontBufferInsert promoted re-inserted line 0 instead of strict FIFO eviction")
	}
	if !cu.frontBufferHasAddr(wf, 128) || !cu.frontBufferHasAddr(wf, frontBufferLineLimit*128) {
		t.Fatal("strict FIFO eviction dropped unexpected line")
	}

	// SALU_CYCLE_1..3 insert 1..3 idle cycles after LastScalarIssueCycle (dt=2..4)
	// and attribute to stage1_wait rather than delay_alu_wait.
	wf.execution().HasScalarIssue = true
	wf.execution().LastScalarIssueCycle = 10
	for code, want := range map[int]uint64{9: 12, 10: 13, 11: 14} {
		got, ok := delayALUReadyCycle(wf.execution(), code)
		if !ok || got != want {
			t.Fatalf("delayALUReadyCycle(code=%d) = (%d,%v), want (%d,true)", code, got, ok, want)
		}
	}
	wf.execution().DelayALURules = []wavefront.DelayALURule{{InstructionOffset: 0, DependencyCode: 9}}
	tracker := NewWavefrontStateTracker(cu)
	if got := tracker.delayALUWaitState(wf); got != "stage1_wait" {
		t.Fatalf("SALU_CYCLE_1 wait class = %q, want stage1_wait", got)
	}
}

func TestRDNA35ExeUnitSpecialDoesNotConsumeArbiterLFSR(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.SIMDUnit = []SubComponent{NewSIMDUnit(cu, "SIMD0", nil)}
	cu.comp.State.SIMDs = make([]SIMDState, 1)
	arbiter := NewIssueArbiter(cu)
	pool := NewWavefrontPool(cu, 0, 10)
	w0 := newTestWave()
	w1 := newTestWave()
	for _, wf := range []*Wavefront{w0, w1} {
		registerTestWave(cu, wf)
		wf.execution().SIMDID = 0
		wf.execution().State = wavefront.WfReady
		wf.execution().HasIssued = true
		nop := insts.NewInst()
		nop.ExeUnit = insts.ExeUnitSpecial
		nop.FormatType = insts.SOPP
		nop.InstName = "s_nop"
		nop.ByteSize = 4
		wf.setTestNextInst(testInst(testIDs.NewID(), nop))
		testAddWave(pool, wf)
	}
	before := cu.comp.State.Scheduler.ArbitrationLFSR[0]
	got := arbiter.Arbitrate([]*WavefrontPool{pool})
	after := cu.comp.State.Scheduler.ArbitrationLFSR[0]
	if len(got) != 1 || got[0].UID != w0.UID {
		t.Fatalf("special arbitration = %v, want deterministic first contender w0", got)
	}
	if after != before {
		t.Fatalf("ExeUnitSpecial consumed SIMD ArbRandState: before=%#x after=%#x", before, after)
	}
}

func TestRDNA35SMEMClauseDoesNotBlockSiblingSALUAndBreaksOnICacheMiss(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.SIMDUnit = []SubComponent{NewSIMDUnit(cu, "SIMD0", nil)}
	cu.comp.State.SIMDs = make([]SIMDState, 1)
	arbiter := NewIssueArbiter(cu)
	pool := NewWavefrontPool(cu, 0, 10)
	owner := newTestWave()
	peer := newTestWave()
	for _, wf := range []*Wavefront{owner, peer} {
		registerTestWave(cu, wf)
		wf.execution().SIMDID = 0
		wf.execution().State = wavefront.WfReady
		wf.execution().HasIssued = true
		testAddWave(pool, wf)
	}
	owner.execution().ActiveClauseLength = 3
	owner.execution().ActiveClauseExeUnit = insts.ExeUnitScalar
	smem := insts.NewInst()
	smem.ExeUnit = insts.ExeUnitScalar
	smem.FormatType = insts.SMEM
	smem.InstName = "s_load_b128"
	smem.ByteSize = 8
	owner.setTestNextInst(testInst(testIDs.NewID(), smem))

	salu := newTestScalarInst(insts.SOP2, "s_add_u32", insts.NewSRegOperand(2, 2, 1), nil)
	salu.ByteSize = 4
	peer.setTestNextInst(testInst(testIDs.NewID(), salu))

	// Both owner (SMEM) and peer (sibling SALU) can contend without deadlock;
	// on I$ miss (empty InstBuffer), owner's active clause must break.
	if cands := arbiter.Arbitrate([]*WavefrontPool{pool}); len(cands) == 0 {
		t.Fatal("SMEM clause stalled sibling SALU")
	}
	owner.execution().ActiveClauseLength = 3
	owner.execution().ActiveClauseExeUnit = insts.ExeUnitScalar
	owner.execution().InstBuffer = nil
	owner.setTestNextInst(nil)
	arbiter.Arbitrate([]*WavefrontPool{pool})
	if owner.execution().ActiveClauseLength != 0 {
		t.Fatalf("SMEM clause did not break on I$ miss: ActiveClauseLength=%d",
			owner.execution().ActiveClauseLength)
	}
}

func TestRDNA35InstPreloadFromComputePgmRsrc3(t *testing.T) {
	cu := newTestComputeUnit("CU", newFakeEngine())
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.Log2CachelineSize = 7
	cu.comp.Spec.InstBlockByteSize = 64
	cu.comp.Spec.InstPrefetchLines = 63
	cu.comp.Spec.InstPrefetchMem = "L1I"
	toPrefetch := newFakePort("CU.ToInstPrefetch")
	cu.ToInstPrefetch = toPrefetch
	cu.WfPools = []*WavefrontPool{NewWavefrontPool(cu, 0, 10), NewWavefrontPool(cu, 1, 10)}

	wf := newTestWave()
	registerTestWave(cu, wf)
	co := &cu.comp.State.Groups[wf.state().Group].Raw.CodeObject
	co.Present, co.HasMeta, co.Meta.ComputePgmRsrc3 = true, true, 5<<4
	wf.SetPC(0x240)
	recordCodeEnd(wf, 0x200, 0x600)

	cu.armRDNA35InstPreload(wf)
	if st := cu.comp.State.InstPreload; st.NextLine != 0x200 || st.EndLine != 0x480 {
		t.Fatalf("preload range = [%#x, %#x), want [0x200, 0x480)", st.NextLine, st.EndLine)
	}

	s := NewScheduler(cu, nil, nil)
	if !s.doRDNA35InstPreload() || len(toPrefetch.sent) != 1 {
		t.Fatalf("first cycle sent %d preloads, want 1", len(toPrefetch.sent))
	}
	for s.doRDNA35InstPreload() {
	}
	if len(toPrefetch.sent) != 5 {
		t.Fatalf("total preloads sent = %d, want 5", len(toPrefetch.sent))
	}
	for i, msg := range toPrefetch.sent {
		if req := msg.Payload.(memprotocol.ReadReq); req.Address != uint64(0x200+i*128) || req.AccessByteSize != 128 {
			t.Fatalf("preload[%d] = (%#x, %d), want (%#x, 128)", i, req.Address, req.AccessByteSize, 0x200+i*128)
		}
	}

	cu.armRDNA35InstPreload(wf)
	if s.doRDNA35InstPreload() {
		t.Fatal("same-kernel re-arming re-issued preload stream")
	}
	cu.comp.State.InstPreload = InstPreloadState{}
	cu.armRDNA35InstPreload(wf)
	if st := cu.comp.State.InstPreload; st.NextLine != 0x200 || st.EndLine != 0x480 {
		t.Fatalf("re-armed preload range = [%#x, %#x), want [0x200, 0x480)", st.NextLine, st.EndLine)
	}
}
