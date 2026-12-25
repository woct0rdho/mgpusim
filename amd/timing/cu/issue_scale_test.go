package cu

import (
	"testing"

	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/akita/v5/sim/timing"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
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
