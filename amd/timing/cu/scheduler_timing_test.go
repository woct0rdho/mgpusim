package cu

import (
	"testing"

	"github.com/sarchlab/akita/v5/sim/timing"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

func TestDelayALUInstructionOffset(t *testing.T) {
	cases := map[int]int{
		0: 0, // SAME: the next instruction
		1: 1, // NEXT: the second instruction
		2: 2, // SKIP_1: the third
		5: 5, // SKIP_4
		6: 5, // reserved values clamp to SKIP_4
		7: 5,
	}

	for instSkip, want := range cases {
		if got := delayALUInstructionOffset(instSkip); got != want {
			t.Fatalf("instskip %d targets offset %d, want %d", instSkip, got, want)
		}
	}
}

func TestScoreboardCReuseBypassesTiedAccumulator(t *testing.T) {
	inst := insts.NewInst()
	inst.Src2 = insts.NewVRegOperand(0, 0, 8)
	inst.Dst = insts.NewVRegOperand(0, 0, 8)

	sb := NewScoreboard()
	sb.MarkBusy(inst, 10)

	if !sb.HasHazard(inst) {
		t.Fatal("the tied accumulator should be a normal register hazard")
	}
	if sb.HasHazardWithCReuse(inst, true) {
		t.Fatal("a C-reuse edge should bypass the tied accumulator hazard")
	}
}

func TestZeroCycleSpecialDoesNotBreakWMMACReuse(t *testing.T) {
	delay := insts.NewInst()
	delay.ExeUnit = insts.ExeUnitSpecial
	delay.InstName = "s_delay_alu"
	if !isZeroCycleSpecial(delay) {
		t.Fatal("s_delay_alu should be a zero-cycle special")
	}

	add := insts.NewInst()
	add.ExeUnit = insts.ExeUnitVALU
	add.InstName = "v_add_f32"
	if isZeroCycleSpecial(add) {
		t.Fatal("a VALU instruction must break C-reuse")
	}
}

func TestSpecialDoesNotOverwriteLastScalarIssueCycle(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	sched := NewScheduler(cu, nil, nil)
	wf := newTestWave()
	registerTestWave(cu, wf)

	salu := testInst(testIDs.NewID(), insts.NewInst())
	salu.Inst.ExeUnit = insts.ExeUnitScalar
	salu.Inst.InstName = "s_add_i32"
	wf.setTestInst(salu)
	sched.recordWaveIssue(wf, salu.ID, 1)
	saluCycle := wf.execution().LastScalarIssueCycle

	cu.comp.TickAt(cu.comp.Spec.Freq.NCyclesLater(3, cu.CurrentTime()))
	// Simulate issuing s_delay_alu at a later cycle by advancing LastIssueCycle check:
	wf.execution().LastScalarIssueCycle = 10
	special := testInst(testIDs.NewID(), insts.NewInst())
	special.Inst.ExeUnit = insts.ExeUnitSpecial
	special.Inst.InstName = "s_delay_alu"
	wf.setTestInst(special)
	sched.recordWaveIssue(wf, special.ID, 0)

	if wf.execution().LastScalarIssueCycle != 10 {
		t.Fatalf("LastScalarIssueCycle = %d after s_delay_alu, want 10 (initial %d)",
			wf.execution().LastScalarIssueCycle, saluCycle)
	}
}

func TestRDNA35SDelayALUBranchTarget(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	d := insts.NewDisassembler()
	d.SetArchitecture(arch.RDNA35)
	cu.Decoder = d
	cu.WfPools = []*WavefrontPool{NewWavefrontPool(cu, 0, 10)}
	sched := NewScheduler(cu, nil, nil)

	// s_delay_alu instid0(SALU_CYCLE_1) = 0xBF870009 followed by s_nop 0 = 0xBF800000
	code := []byte{
		0x09, 0x00, 0x87, 0xBF,
		0x00, 0x00, 0x80, 0xBF,
	}

	wf := newTestWave()
	registerTestWave(cu, wf)
	cu.WfPools[0].AddWf(wf)
	wf.execution().State = wavefront.WfReady
	wf.execution().InstBufferStartPC = 0
	wf.execution().PC = 0
	wf.execution().InstBuffer = append([]byte(nil), code...)

	// Following a non-branch instruction, s_delay_alu co-issues in zero cycles
	// and decodeNextInst advances straight to s_nop.
	wf.execution().LastIssuedExeUnit = insts.ExeUnitScalar
	if !sched.decodeNextInst(false) {
		t.Fatal("decodeNextInst made no progress")
	}
	if wf.NextInst() == nil || wf.NextInst().InstName != "s_nop" {
		t.Fatalf("non-branch next inst = %v, want s_nop after zero-cycle s_delay_alu", wf.NextInst())
	}

	// At a branch target (no preceding instruction to co-issue with),
	// s_delay_alu is decoded to consume one issue cycle via evalSDelayALU.
	wf.execution().ToIssueID = 0
	wf.execution().PC = 0
	wf.execution().InstBufferStartPC = 0
	wf.execution().InstBuffer = append([]byte(nil), code...)
	wf.execution().LastIssuedExeUnit = insts.ExeUnitBranch
	if !sched.decodeNextInst(false) {
		t.Fatal("decodeNextInst at branch target made no progress")
	}
	if wf.NextInst() == nil || wf.NextInst().InstName != "s_delay_alu" {
		t.Fatalf("branch-target next inst = %v, want s_delay_alu", wf.NextInst())
	}
}

func newTestScalarInst(
	ft insts.FormatType, name string, dst, src0 *insts.Operand,
) *insts.Inst {
	inst := insts.NewInst()
	inst.Format = &insts.Format{FormatType: ft}
	inst.ExeUnit = insts.ExeUnitScalar
	inst.InstName = name
	inst.Dst = dst
	inst.Src0 = src0
	return inst
}

func TestRDNA35SALUSGPRForwardToBranch(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.Freq = 1 * timing.GHz
	sched := NewScheduler(cu, nil, nil)
	sched.sccToBranchCycles = 9

	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.state().HasScoreboard = true
	wf.state().Scoreboard = *NewScoreboard()

	sAdd := newTestScalarInst(insts.SOP2, "s_add_i32", insts.NewSRegOperand(1, 1, 1), nil)
	sCmp := newTestScalarInst(insts.SOPC, "s_cmp_eq_u32", nil, insts.NewSRegOperand(1, 1, 1))
	sMov := newTestScalarInst(insts.SOP1, "s_mov_b32", insts.NewSRegOperand(2, 2, 1), nil)

	// Producer age 1..5 cycles: operand forwarded at producer+4 with 7-cycle
	// execute-to-branch latency; age >= 6 reads SGPR file for 9 cycles.
	for age, want := range map[int]uint64{1: 10, 2: 9, 3: 8, 4: 7, 5: 7, 6: 9} {
		wf.scoreboard().Clear()
		wf.scoreboard().MarkSALUForward(sAdd, rdna35SALUForwardWindow)
		for i := 0; i < age; i++ {
			wf.scoreboard().Tick()
		}
		rem := wf.scoreboard().maxSALUForwardRem(sCmp)
		wf.execution().SCCBranchNotBefore = 0
		sched.recordIssueBookkeeping(wf, sCmp, 0, 0, rem)
		if got := cu.comp.Spec.Freq.Cycle(wf.execution().SCCBranchNotBefore); got != want {
			t.Fatalf("age=%d (rem=%d): SCCBranchNotBefore=%d, want %d", age, rem, got, want)
		}
	}

	// Trailing non-SCC SALU (s_mov_b32) extends pending SCCBranchNotBefore by 1.
	wf.execution().SCCBranchNotBefore = cu.comp.Spec.Freq.NCyclesLater(7, 0)
	sched.recordIssueBookkeeping(wf, sMov, 0, 0, 0)
	if got := cu.comp.Spec.Freq.Cycle(wf.execution().SCCBranchNotBefore); got != 8 {
		t.Fatalf("after trailing s_mov_b32: SCCBranchNotBefore=%d, want 8", got)
	}
}

func TestRDNA35SharedWGPBarrierController(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.SIMDCount = 4
	cu.comp.Spec.Freq = 1 * timing.GHz
	cu.comp.Spec.RDNA35LDSBarrierActiveCycles = 0
	cu.comp.Spec.RDNA35LDSBarrierReleaseCycles = 11
	sched := NewScheduler(cu, nil, nil)

	w0 := newTestWave()
	w1 := newTestWave()
	registerTestWave(cu, w0)
	registerTestWave(cu, w1)
	w1.state().Group = w0.state().Group
	w0.execution().SIMDID = 0
	w1.execution().SIMDID = 1
	w0.group().state().Waves = []waveHandle{w0.handle, w1.handle}

	bar := insts.NewInst()
	bar.ExeUnit = insts.ExeUnitSpecial
	bar.InstName = "s_barrier"
	w0.setTestInst(testInst(testIDs.NewID(), bar))
	w1.setTestInst(testInst(testIDs.NewID(), bar))

	// Both SIMDs arrive at the shared WGP barrier controller on cycle 0:
	// controller serializes arrivals 1/cycle (ctrl=1, ctrl=2) and acks at
	// ctrl+1 (2, 3), with release at max(now, ctrl) + 11 = 13.
	if _, _, opens := sched.evalSBarrier(w0); opens {
		t.Fatal("first wave should not open 2-wave barrier")
	}
	if cu.comp.State.Scheduler.BarrierCtrlFreeUntil != 1 ||
		cu.comp.State.Scheduler.BarrierFreeUntil[0] != 2 {
		t.Fatalf("after w0 arrival: ctrl=%d free0=%d, want 1/2",
			cu.comp.State.Scheduler.BarrierCtrlFreeUntil,
			cu.comp.State.Scheduler.BarrierFreeUntil[0])
	}
	if _, _, opens := sched.evalSBarrier(w1); opens {
		t.Fatal("barrier should wait for release delay before opening")
	}
	if cu.comp.State.Scheduler.BarrierCtrlFreeUntil != 2 ||
		cu.comp.State.Scheduler.BarrierFreeUntil[1] != 3 ||
		w1.state().BarrierReleaseCycle != 13 {
		t.Fatalf("after w1 arrival: ctrl=%d free1=%d rel=%d, want 2/3/13",
			cu.comp.State.Scheduler.BarrierCtrlFreeUntil,
			cu.comp.State.Scheduler.BarrierFreeUntil[1],
			w1.state().BarrierReleaseCycle)
	}
}
