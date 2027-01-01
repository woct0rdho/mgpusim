package cu

import (
	"testing"

	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

func trackerTestWave(wf *Wavefront, name string, exe insts.ExeUnit, opcode insts.Opcode) {
	inst := insts.NewInst()
	inst.InstType = &insts.InstType{
		InstName: name, Opcode: opcode, ExeUnit: exe,
	}
	wf.setTestInst(testInst(wf.cu.comp.NewID(), inst))
	wf.execution().State = wavefront.WfRunning
}

func TestWavefrontStateTrackerCountsActiveExecutionBehindLoad(t *testing.T) {
	wf := newTestWave()
	tracker := NewWavefrontStateTracker(wf.cu)
	wf.execution().OutstandingVectorMemAccess = 1

	trackerTestWave(wf, "v_add_f32_e32", insts.ExeUnitVALU, 0)
	if got := tracker.classify(wf); got != "exec_valu" {
		t.Fatalf("active VALU behind load classified as %q, want exec_valu", got)
	}

	trackerTestWave(wf, "s_addk_i32", insts.ExeUnitScalar, 15)
	if got := tracker.classify(wf); got != "exec_scalar" {
		t.Fatalf("active SALU behind load classified as %q, want exec_scalar", got)
	}

	trackerTestWave(wf, "s_waitcnt", insts.ExeUnitSpecial, 12)
	wf.Inst().VMCNT = 0
	if got := tracker.classify(wf); got != "vmem_wait" {
		t.Fatalf("blocked s_waitcnt classified as %q, want vmem_wait", got)
	}
}

func TestWavefrontStateTrackerSpecialInstsWithInFlightMemory(t *testing.T) {
	wf := newTestWave()
	tracker := NewWavefrontStateTracker(wf.cu)
	wf.execution().OutstandingScalarMemAccess = 1

	cases := []struct {
		name   string
		opcode insts.Opcode
		want   string
	}{
		{name: "s_delay_alu", opcode: 7, want: "special_delay_alu"},
		{name: "s_clause", opcode: 5, want: "special_clause"},
		{name: "s_setprio", opcode: 53, want: "special_setprio"},
		{name: "s_barrier", opcode: 61, want: "barrier_wait"},
		{name: "s_endpgm", opcode: 48, want: "endpgm_wait"},
		{name: "buffer_gl0_inv", opcode: 43, want: "special_buffer_gl0_inv"},
		{name: "s_waitcnt_lgkmcnt", opcode: 27, want: "waitcnt"},
	}

	for _, tc := range cases {
		trackerTestWave(wf, tc.name, insts.ExeUnitSpecial, tc.opcode)
		if got := tracker.classify(wf); got != tc.want {
			t.Fatalf("%s with in-flight scalar/LDS access classified as %q, want %q",
				tc.name, got, tc.want)
		}
	}

	wf.execution().OutstandingScalarMemAccess = 0
	wf.execution().OutstandingVectorMemAccess = 1
	wf.execution().OutstandingVectorMemStore = 0
	trackerTestWave(wf, "s_waitcnt_vscnt", insts.ExeUnitSpecial, 24)
	wf.Inst().VMCNT = 0
	wf.Inst().VSCNT = 0
	if got := tracker.classify(wf); got != "waitcnt" {
		t.Fatalf("satisfied s_waitcnt_vscnt with load in flight classified as %q, want waitcnt", got)
	}

	wf.execution().OutstandingVectorMemStore = 1
	if got := tracker.classify(wf); got != "vmem_wait" {
		t.Fatalf("blocked s_waitcnt_vscnt classified as %q, want vmem_wait", got)
	}
}

func TestWavefrontStateTrackerBarrierAdmissionWait(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.Freq = 1
	wf := newTestWave()
	setTestCodeObject(wf.group(), &insts.KernelCodeObject{
		KernelCodeObjectMeta: &insts.KernelCodeObjectMeta{},
	})
	registerTestWave(cu, wf)
	wf.execution().SIMDID = 0
	wf.execution().State = wavefront.WfReady
	inst := insts.NewInst()
	inst.InstType = &insts.InstType{
		InstName: "s_barrier", Opcode: 61, ExeUnit: insts.ExeUnitSpecial,
	}
	wf.setTestNextInst(testInst(testIDs.NewID(), inst))
	cu.comp.State.Scheduler.BarrierFreeUntil = []uint64{10, 0, 0, 0}

	tracker := NewWavefrontStateTracker(cu)
	if got := tracker.classify(wf); got != "issue_wait_special" {
		t.Fatalf("ready barrier in admission window = %q, want issue_wait_special", got)
	}
	cu.comp.State.Scheduler.BarrierFreeUntil[0] = 0
	if got := tracker.classify(wf); got == "issue_wait_special" {
		t.Fatal("barrier outside admission window was still classified special")
	}
}

func TestWavefrontStateTrackerStage1DependencyHold(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.Freq = 1
	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.execution().SIMDID = 0
	wf.execution().State = wavefront.WfReady
	inst := insts.NewInst()
	inst.InstType = &insts.InstType{
		InstName: "v_add_f32_e32", Opcode: 0, ExeUnit: insts.ExeUnitVALU,
	}
	wf.setTestNextInst(testInst(testIDs.NewID(), inst))
	wf.state().VM_VSRCNotBefore = 10

	tracker := NewWavefrontStateTracker(cu)
	if got := tracker.classify(wf); got != "stage1_wait" {
		t.Fatalf("VALU after DS hold = %q, want stage1_wait", got)
	}
}

func TestSchedulerPopulationTrackerCountsBarrierBusy(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.WfPools = []*WavefrontPool{NewWavefrontPool(cu, 0, 10)}
	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.execution().SIMDID = 0
	testAddWave(cu.WfPools[0], wf)
	wf.execution().State = wavefront.WfAtBarrier
	tracker := NewSchedulerPopulationTracker(cu)
	tracker.Tick()
	if got := tracker.CUBusyWaveCycles(); got != 1 {
		t.Fatalf("busy cycles = %d, want 1 for barrier-waiting wave", got)
	}
	if got := tracker.CURunningWaveCycles(); got != 0 {
		t.Fatalf("running cycles = %d, want 0", got)
	}
}
