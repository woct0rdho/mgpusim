package cu

import (
	"testing"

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

func TestRDNA35WaveAgeAdvancesOnTwoCycleClock(t *testing.T) {
	engine := newFakeEngine()
	cu := newTestComputeUnit("CU", engine)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	arbiter := NewIssueArbiter(cu)
	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.execution().WaveAge = 3
	wf.execution().WaveAgeTick = 0

	engine.now = timing.VTimeInPicoSec(1000)
	arbiter.advanceWaveAge(wf)
	if wf.execution().WaveAge != 3 {
		t.Fatalf("age advanced on first timestamp: %d", wf.execution().WaveAge)
	}
	engine.now = timing.VTimeInPicoSec(2000)
	arbiter.advanceWaveAge(wf)
	if wf.execution().WaveAge != 3 {
		t.Fatalf("age advanced before two cycles: %d", wf.execution().WaveAge)
	}
	engine.now = timing.VTimeInPicoSec(3000)
	arbiter.advanceWaveAge(wf)
	if wf.execution().WaveAge != 4 {
		t.Fatalf("age = %d, want 4 after two-cycle step", wf.execution().WaveAge)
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
