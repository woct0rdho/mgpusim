package cu

import (
	"testing"

	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

func TestWMMAPipeFIFOBackpressure(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	u := NewSIMDUnit(cu, "CU.SIMD0", nil)
	u.index = 0

	completions := make([]uint64, 0, wmmaPipeDepth)
	for now := uint64(0); now < wmmaPipeDepth; now++ {
		completion, ok := u.reserveWMMA(now, false)
		if !ok {
			t.Fatalf("WMMA %d rejected with an empty pipe", now)
		}
		completions = append(completions, completion)
	}

	for i, completion := range completions {
		if completion <= uint64(i) {
			t.Fatalf("completion %d = %d is not in the future", i, completion)
		}
		if i > 0 && completion <= completions[i-1] {
			t.Fatalf("completion %d = %d does not follow %d", i, completion, completions[i-1])
		}
	}

	if u.canAcceptWMMA(wmmaPipeDepth) {
		t.Fatal("the pipe accepted a fifth WMMA before the first completed")
	}

	completion, ok := u.reserveWMMA(completions[0], false)
	if !ok {
		t.Fatal("the pipe did not free its first entry at its completion cycle")
	}
	if completion <= completions[len(completions)-1] {
		t.Fatalf("completion after the first slot freed = %d, want later than %d",
			completion, completions[len(completions)-1])
	}
}

func TestVALUPostIssueBackpressureBehindWMMA(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	u := NewSIMDUnit(cu, "CU.SIMD0", nil)
	u.index = 0

	wmmaEnd, ok := u.reserveWMMA(0, false)
	if !ok {
		t.Fatal("initial WMMA rejected")
	}

	for now := uint64(1); now < valuPostIssueDepth; now++ {
		if !u.canAcceptVALU(now) {
			t.Fatalf("VALU at cycle %d rejected before post-issue FIFO filled", now)
		}
		gotReady := u.chargeVALU(now)
		wantReady := wmmaEnd + now + valuQueuedResultTail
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
	u := NewSIMDUnit(cu, "CU.SIMD0", nil)
	u.index = 0

	for now := uint64(0); now < 64; now++ {
		if !u.canAcceptVALU(now) {
			t.Fatalf("pure VALU stream stalled at cycle %d", now)
		}
		u.chargeVALU(now)
	}
}

func TestDelayALUPrecedesWMMAPipeInWaitTracker(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	u := NewSIMDUnit(cu, "CU.SIMD0", nil)
	u.index = 0
	cu.SIMDUnit = []SubComponent{u}

	for now := uint64(0); now < wmmaPipeDepth; now++ {
		if _, ok := u.reserveWMMA(now, false); !ok {
			t.Fatalf("WMMA %d rejected", now)
		}
	}

	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.execution().State = wavefront.WfReady
	wf.execution().SIMDID = 0
	wf.execution().RecentVALUIssueCount = 1
	wf.execution().RecentVALUReadyCycles[0] = 100
	wf.execution().DelayALURules = []wavefront.DelayALURule{
		{InstructionOffset: 0, DependencyCode: 1},
	}

	wmma := testInst(testIDs.NewID(), insts.NewInst())
	wmma.Inst.ExeUnit = insts.ExeUnitVALU
	wmma.Inst.InstName = "v_wmma_f32_16x16x16_f16"
	wf.setTestNextInst(wmma)

	tracker := NewWavefrontStateTracker(cu)
	if got := tracker.classifyIssueWait(wf); got != "delay_alu_wait" {
		t.Fatalf("classifyIssueWait = %q, want delay_alu_wait when Stage-1 delay_alu is active", got)
	}
}
