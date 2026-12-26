package cu

import (
	"encoding/binary"
	"testing"

	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

func fullWaveExec() uint64 { return (uint64(1) << 32) - 1 }

func laneBases(stride, offset uint32) [64]uint32 {
	var bases [64]uint32
	for lane := 0; lane < 32; lane++ {
		bases[lane] = uint32(lane)*stride + offset
	}
	return bases
}

func TestAnalyzeRDNA35LDSSingleWave(t *testing.T) {
	access := insts.CDNA3LDSAccess{Bytes: 16, Count: 1}

	bases := laneBases(16, 0)
	rounds, phases, conflicts, unaligned, touched := analyzeRDNA35LDS(
		nil, access, fullWaveExec(), &bases, 0)
	if rounds != [2]int{4, 0} || phases != 4 || conflicts != 0 ||
		unaligned != 0 || !touched[0] || touched[1] {
		t.Fatalf("b128 stride16 = rounds%v phases%d conflicts%d unaligned%d touched%v",
			rounds, phases, conflicts, unaligned, touched)
	}

	bases = laneBases(64, 0) // 4-way conflict in every phase
	rounds, phases, conflicts, unaligned, touched = analyzeRDNA35LDS(
		nil, access, fullWaveExec(), &bases, 0)
	if rounds != [2]int{16, 0} || phases != 4 || conflicts != 12 ||
		unaligned != 0 || !touched[0] {
		t.Fatalf("b128 stride64 = rounds%v phases%d conflicts%d unaligned%d",
			rounds, phases, conflicts, unaligned)
	}

	// Broadcast: every lane reads the same word in one phase.
	bcastAccess := insts.CDNA3LDSAccess{Bytes: 4, Count: 1}
	var bcast [64]uint32
	rounds, phases, conflicts, _, _ = analyzeRDNA35LDS(
		nil, bcastAccess, fullWaveExec(), &bcast, 0)
	if rounds != [2]int{1, 0} || phases != 1 || conflicts != 0 {
		t.Fatalf("b32 broadcast = rounds%v phases%d conflicts%d", rounds, phases, conflicts)
	}

	// Duplicate half-wave lanes within one b32 phase coalesce into broadcasts.
	halfdup := insts.CDNA3LDSAccess{Bytes: 4, Count: 1}
	var dupBases [64]uint32
	for lane := 0; lane < 32; lane++ {
		dupBases[lane] = uint32(lane&15) * 4
	}
	rounds, phases, conflicts, _, _ = analyzeRDNA35LDS(
		nil, halfdup, fullWaveExec(), &dupBases, 0)
	if rounds != [2]int{1, 0} || phases != 1 || conflicts != 0 {
		t.Fatalf("b32 halfdup = rounds%v phases%d conflicts%d", rounds, phases, conflicts)
	}
}

func TestAnalyzeRDNA35LDSPartitionAndUnaligned(t *testing.T) {
	access := insts.CDNA3LDSAccess{Bytes: 16, Count: 1}

	// Physical offset in the high 64 KiB partition.
	bases := laneBases(16, 0)
	rounds, phases, conflicts, _, touched := analyzeRDNA35LDS(
		nil, access, fullWaveExec(), &bases, 64*1024)
	if rounds != [2]int{0, 4} || phases != 4 || conflicts != 0 ||
		touched[0] || !touched[1] {
		t.Fatalf("high partition = rounds%v phases%d conflicts%d touched%v",
			rounds, phases, conflicts, touched)
	}

	// A 48 KiB work-group at physical offset 48 KiB with a b128 stride-64
	// access at local offset 15616 crosses the 64 KiB partition boundary
	// inside phase 1: phases 0 is low, phases 2-3 are high, phase 1 splits.
	bases = laneBases(64, 15616)
	rounds, phases, conflicts, _, touched = analyzeRDNA35LDS(
		nil, access, fullWaveExec(), &bases, 48*1024)
	if rounds != [2]int{6, 10} || phases != 4 || conflicts != 11 ||
		!touched[0] || !touched[1] {
		t.Fatalf("straddle = rounds%v phases%d conflicts%d touched%v",
			rounds, phases, conflicts, touched)
	}

	// 4-byte-misaligned b128: serialized transfer rounds, unaligned stall 28,
	// and zero bank-conflict attribution.
	bases = laneBases(16, 4)
	var unaligned int
	rounds, phases, conflicts, unaligned, touched = analyzeRDNA35LDS(
		nil, access, fullWaveExec(), &bases, 0)
	if unaligned != 28 || conflicts != 0 || rounds != [2]int{4, 0} ||
		phases != 4 || !touched[0] {
		t.Fatalf("misaligned b128 = rounds%v phases%d conflicts%d unaligned%d",
			rounds, phases, conflicts, unaligned)
	}
}

func TestRDNA35LDSIssueHoldoffAfterWMMAAndVOPD(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	u := NewSIMDUnit(cu, "CU.SIMD0", nil)
	u.index = 0

	completion, ok := u.reserveWMMA(100, false)
	if !ok {
		t.Fatal("WMMA reservation failed")
	}
	wantWMMAReady := completion + wmmaWritebackHoldoffCycles
	wfWMMA := newTestWave()
	wfWMMA.state().WMMAWritebackNotBefore = wantWMMAReady
	if u.ldsIssueBlocked(wantWMMAReady - 1) {
		t.Fatal("VOPD holdoff unexpectedly set by WMMA")
	}
	if got := cu.ldsIssueReadyCycleForWave(wfWMMA, wantWMMAReady-1); got != wantWMMAReady {
		t.Fatalf("wave LDS ready cycle = %d, want %d", got, wantWMMAReady)
	}
	if got := cu.ldsIssueReadyCycleForWave(wfWMMA, wantWMMAReady); got != wantWMMAReady {
		t.Fatalf("wave LDS blocked at WMMA writeback completion: %d", got)
	}

	wf := newTestWave()
	registerTestWave(cu, wf)
	vopd := insts.NewInst()
	vopd.FormatType = insts.VOPD
	vopd.ExeUnit = insts.ExeUnitVALU
	vopd.InstName = "vopd"
	if _, _, ok := u.chargeVALUInstruction(wf, vopd, 200); !ok {
		t.Fatal("VOPD admission failed")
	}
	if u.state().VOPDLDSNotBefore != 200+vopdLDSWritebackHoldoffCycles {
		t.Fatalf("VOPD LDS holdoff = %d, want %d",
			u.state().VOPDLDSNotBefore, 200+vopdLDSWritebackHoldoffCycles)
	}
}

func TestRDNA35SIMDStateRoundTrip(t *testing.T) {
	st := SIMDState{VOPDLDSNotBefore: 5678}
	ws := WaveState{WMMAWritebackNotBefore: 1234, LDSVALUNotBefore: 4321}
	raw := make([]byte, 8)
	binary.LittleEndian.PutUint64(raw, st.VOPDLDSNotBefore)
	if binary.LittleEndian.Uint64(raw) != 5678 ||
		ws.WMMAWritebackNotBefore != 1234 || ws.LDSVALUNotBefore != 4321 {
		t.Fatal("plain checkpoint state fields lost")
	}
}
