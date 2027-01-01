package cu

import (
	"testing"

	"github.com/sarchlab/akita/v5/sim/timing"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

func TestWMMAVGPRPortWindowExtendsPipeOnce(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	u := NewSIMDUnit(cu, "CU.SIMD0", nil)
	u.index = 0
	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.execution().SIMDID = 0

	completion, _, ok := u.reserveWMMA(wf, makeTestWMMAInst(40, 16, 24, 40), 0)
	if !ok {
		t.Fatal("initial WMMA rejected")
	}
	wf.state().VA_VDSTNotBefore = completion + wmmaToDSCompletionHoldoffCycles

	// Accesses outside the contiguous [Start+8, Start+13) window do not stall WMMA.
	u.noteVGPRPortAccess(wmmaVGPRWindowStart-1, true)
	u.noteVGPRPortAccess(wmmaVGPRWindowStart+wmmaVGPRWindowWidth, true)
	if got := u.state().WMMAPipe[0].End; got != completion {
		t.Fatalf("out-of-window access changed completion to %d, want %d", got, completion)
	}

	// Access inside [Start+8, Start+13) slips the active WMMA by 1 cycle and
	// keeps VA_VDSTNotBefore and VALUCredits synchronized.
	u.noteVGPRPortAccess(wmmaVGPRWindowStart, true)
	want := completion + 1
	if got := u.state().WMMAPipe[0].End; got != want {
		t.Fatalf("collision completion = %d, want %d", got, want)
	}
	if !u.state().WMMAPipe[0].Collision {
		t.Fatal("collision state was not recorded")
	}
	if got := wf.state().VA_VDSTNotBefore; got != want+wmmaToDSCompletionHoldoffCycles {
		t.Fatalf("VA_VDSTNotBefore = %d, want %d", got, want+wmmaToDSCompletionHoldoffCycles)
	}

	// A WMMA pays at most one collision cycle.
	u.noteVGPRPortAccess(wmmaVGPRWindowStart+1, true)
	if got := u.state().WMMAPipe[0].End; got != want {
		t.Fatalf("second collision changed completion to %d, want %d", got, want)
	}
	if got := u.state().WMMAPipeReady; got != want {
		t.Fatalf("WMMAPipeReady = %d, want %d", got, want)
	}

	u.pruneWMMAPipe(want)
	if len(u.state().WMMAPipe) != 0 {
		t.Fatalf("WMMAPipe not pruned at completion: %+v", u.state().WMMAPipe)
	}
}

func TestWMMAVGPRCollisionShiftsQueuedWMMAAndCredits(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	u := NewSIMDUnit(cu, "CU.SIMD0", nil)
	u.index = 0
	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.execution().SIMDID = 0

	inst := makeTestWMMAInst(40, 16, 24, 40)
	for i := uint64(0); i < 3; i++ {
		if _, _, ok := u.reserveWMMA(wf, inst, i); !ok {
			t.Fatalf("WMMA %d rejected", i)
		}
	}
	secondStart := u.state().WMMAPipe[1].Start
	secondEnd := u.state().WMMAPipe[1].End
	thirdStart := u.state().WMMAPipe[2].Start
	thirdEnd := u.state().WMMAPipe[2].End
	creditEnd := u.state().VALUCredits[len(u.state().VALUCredits)-1].FreeCycle

	u.noteVGPRPortAccess(secondStart+wmmaVGPRWindowStart, false)
	if got := u.state().WMMAPipe[1].Start; got != secondStart {
		t.Fatalf("colliding WMMA start = %d, want %d", got, secondStart)
	}
	if got := u.state().WMMAPipe[1].End; got != secondEnd+1 {
		t.Fatalf("colliding WMMA completion = %d, want %d", got, secondEnd+1)
	}
	if got := u.state().WMMAPipe[2].Start; got != thirdStart+1 {
		t.Fatalf("queued WMMA start = %d, want %d", got, thirdStart+1)
	}
	if got := u.state().WMMAPipe[2].End; got != thirdEnd+1 {
		t.Fatalf("queued WMMA completion = %d, want %d", got, thirdEnd+1)
	}
	if got := u.state().WMMAPipeReady; got != thirdEnd+1 {
		t.Fatalf("WMMAPipeReady = %d, want %d", got, thirdEnd+1)
	}
	if got := u.state().VALUCredits[len(u.state().VALUCredits)-1].FreeCycle; got != creditEnd+1 {
		t.Fatalf("VALU credit = %d, want %d", got, creditEnd+1)
	}
}

func TestRDNA35LDSLoadReturnHasStrictPriorityOverWMMA(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.Freq = 1 * timing.GHz

	simd := NewSIMDUnit(cu, "CU.SIMD0", nil)
	simd.index = 0
	cu.SIMDUnit = []SubComponent{simd}
	wWMMA := newTestWave()
	registerTestWave(cu, wWMMA)
	wWMMA.execution().SIMDID = 0
	completion, _, ok := simd.reserveWMMA(wWMMA, makeTestWMMAInst(40, 16, 24, 40), 0)
	if !ok {
		t.Fatal("WMMA reserved")
	}

	wLDS := newTestWave()
	registerTestWave(cu, wLDS)
	wLDS.execution().SIMDID = 0
	ldsInst := testInst(testIDs.NewID(), insts.NewInst())
	ldsInst.ExeUnit = insts.ExeUnitLDS
	ldsInst.FormatType = insts.DS
	ldsInst.InstName = "ds_load_b128"
	wLDS.setTestInst(ldsInst)
	cu.beginInstruction(wLDS, ldsInst.ID)
	u := &rdna35LDSUnit{cu: cu}
	s := u.state()
	hitCycle := uint64(wmmaVGPRWindowStart)
	s.Returns = []RDNA35LDSReturn{{
		Wave:     handleOf(wLDS),
		Inst:     ldsInst.ID,
		Exec:     fullWaveExec(),
		DstBytes: 16,
		LoadData: make([]byte, 64*16),
		Ready:    hitCycle,
	}}

	// Study B1/B2 proved LDS load return writebacks have strict priority
	// (0-cycle peer deferral) and slip the active same-SIMD WMMA by +1 cycle.
	if !u.retireReturns(hitCycle) {
		t.Fatal("LDS return was erroneously deferred by active WMMA")
	}
	if len(s.Returns) != 0 {
		t.Fatalf("LDS return remained queued: %+v", s.Returns)
	}
	if got := simd.state().WMMAPipe[0].End; got != completion+1 {
		t.Fatalf("WMMA completion = %d, want %d (+1 slip)", got, completion+1)
	}
}
