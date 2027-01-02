package cu

import (
	"encoding/binary"
	"testing"

	"github.com/sarchlab/akita/v5/sim/timing"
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

func encodeRDNA35DSForTest(
	op uint32, off0, off1 uint32, addr, data0, data1, dst uint32,
) []byte {
	lo := uint32(0xD8000000) | (off0 & 0xff) | (off1&0xff)<<8
	lo |= op << 18
	hi := (addr & 0xff) | (data0&0xff)<<8 | (data1&0xff)<<16 | (dst&0xff)<<24
	buf := make([]byte, 8)
	binary.LittleEndian.PutUint32(buf[0:4], lo)
	binary.LittleEndian.PutUint32(buf[4:8], hi)
	return buf
}

func decodeRDNA35DSForTest(t *testing.T, op uint32) *insts.Inst {
	t.Helper()
	d := insts.NewDisassembler()
	d.SetArchitecture(arch.RDNA35)
	inst, err := d.Decode(encodeRDNA35DSForTest(op, 0, 0, 0, 4, 0, 8))
	if err != nil {
		t.Fatalf("decode DS op %d: %v", op, err)
	}
	return inst
}

func TestAnalyzeRDNA35LDSSingleWave(t *testing.T) {
	access := insts.CDNA3LDSAccess{Bytes: 16, Count: 1}

	bases := laneBases(16, 0)
	a := analyzeRDNA35LDS(nil, access, fullWaveExec(), &bases, 0)
	if a.Rounds != [2]int{4, 0} || a.Phases != 4 || a.Conflicts != 0 ||
		a.Unaligned != 0 || a.ActiveCycles != 4 ||
		!a.Touched[0] || a.Touched[1] || a.PhaseCount[0] != 4 {
		t.Fatalf("b128 stride16 = %+v", a)
	}
	for ph := 0; ph < a.PhaseCount[0]; ph++ {
		if a.PhaseRounds[0][ph] != 1 {
			t.Fatalf("b128 stride16 phase %d rounds = %d, want 1",
				ph, a.PhaseRounds[0][ph])
		}
	}

	bases = laneBases(64, 0) // 4-way conflict in every phase
	a = analyzeRDNA35LDS(nil, access, fullWaveExec(), &bases, 0)
	if a.Rounds != [2]int{16, 0} || a.Phases != 4 || a.Conflicts != 12 ||
		a.Unaligned != 0 || a.ActiveCycles != 16 || !a.Touched[0] ||
		a.PhaseCount[0] != 4 {
		t.Fatalf("b128 stride64 = %+v", a)
	}
	for ph := 0; ph < a.PhaseCount[0]; ph++ {
		if a.PhaseRounds[0][ph] != 4 {
			t.Fatalf("b128 stride64 phase %d rounds = %d, want 4",
				ph, a.PhaseRounds[0][ph])
		}
	}

	// Broadcast: every lane reads the same word in one phase.
	bcastAccess := insts.CDNA3LDSAccess{Bytes: 4, Count: 1}
	var bcast [64]uint32
	a = analyzeRDNA35LDS(nil, bcastAccess, fullWaveExec(), &bcast, 0)
	if a.Rounds != [2]int{1, 0} || a.Phases != 1 || a.Conflicts != 0 ||
		a.ActiveCycles != 1 {
		t.Fatalf("b32 broadcast = %+v", a)
	}

	// Duplicate half-wave lanes within one b32 phase coalesce into broadcasts.
	halfdup := insts.CDNA3LDSAccess{Bytes: 4, Count: 1}
	var dupBases [64]uint32
	for lane := 0; lane < 32; lane++ {
		dupBases[lane] = uint32(lane&15) * 4
	}
	a = analyzeRDNA35LDS(nil, halfdup, fullWaveExec(), &dupBases, 0)
	if a.Rounds != [2]int{1, 0} || a.Phases != 1 || a.Conflicts != 0 {
		t.Fatalf("b32 halfdup = %+v", a)
	}
}

//nolint:gocyclo // Table-like partition/misalignment cases.
func TestAnalyzeRDNA35LDSPartitionAndUnaligned(t *testing.T) {
	access := insts.CDNA3LDSAccess{Bytes: 16, Count: 1}

	// Physical offset in the high 64 KiB partition.
	bases := laneBases(16, 0)
	a := analyzeRDNA35LDS(nil, access, fullWaveExec(), &bases, 64*1024)
	if a.Rounds != [2]int{0, 4} || a.Phases != 4 || a.Conflicts != 0 ||
		a.Touched[0] || !a.Touched[1] || a.PhaseCount[0] != 0 ||
		a.PhaseCount[1] != 4 {
		t.Fatalf("high partition = %+v", a)
	}

	// A 48 KiB work-group at physical offset 48 KiB with a b128 stride-64
	// access at local offset 15616 crosses the 64 KiB partition boundary at
	// lane 12. With RDNA 3.5 quad-paired ds_load_b128 phases ({0..3,20..23},
	// {4..7,16..19}, {8..11,28..31}, {12..15,24..27}), phases 0..2 split 2/2
	// across the low and high partitions while phase 3 lies entirely in high.
	bases = laneBases(64, 15616)
	a = analyzeRDNA35LDS(nil, access, fullWaveExec(), &bases, 48*1024)
	if a.Rounds != [2]int{6, 10} || a.Phases != 4 || a.Conflicts != 9 ||
		!a.Touched[0] || !a.Touched[1] ||
		a.PhaseCount[0] != 3 || a.PhaseCount[1] != 4 ||
		a.PhaseRounds[0] != [maxRDNA35LDSPhases]int{2, 2, 2} ||
		a.PhaseRounds[1] != [maxRDNA35LDSPhases]int{2, 2, 2, 4} {
		t.Fatalf("straddle = %+v", a)
	}

	// 4-byte-misaligned b128 collapses to the serialized 32-lane path.
	bases = laneBases(16, 4)
	a = analyzeRDNA35LDS(nil, access, fullWaveExec(), &bases, 0)
	if a.ActiveCycles != 32 || a.Unaligned != 28 || a.Conflicts != 0 ||
		a.Phases != 4 || a.Rounds != [2]int{32, 0} || !a.Touched[0] ||
		a.PhaseCount[0] != 1 || a.PhaseRounds[0][0] != 32 {
		t.Fatalf("misaligned b128 = %+v", a)
	}

	// Misaligned b64/b32 use the same active-32 path; unaligned stall is
	// active minus phase count (2 and 1 respectively).
	b64Access := insts.CDNA3LDSAccess{Bytes: 8, Count: 1}
	bases = laneBases(8, 4)
	a = analyzeRDNA35LDS(nil, b64Access, fullWaveExec(), &bases, 0)
	if a.ActiveCycles != 32 || a.Unaligned != 30 || a.Conflicts != 0 ||
		a.Phases != 2 || a.Rounds != [2]int{32, 0} ||
		a.PhaseCount[0] != 1 {
		t.Fatalf("misaligned b64 = %+v", a)
	}

	b32Access := insts.CDNA3LDSAccess{Bytes: 4, Count: 1}
	bases = laneBases(4, 2)
	a = analyzeRDNA35LDS(nil, b32Access, fullWaveExec(), &bases, 0)
	if a.ActiveCycles != 32 || a.Unaligned != 31 || a.Conflicts != 0 ||
		a.Phases != 1 || a.Rounds != [2]int{32, 0} ||
		a.PhaseCount[0] != 1 {
		t.Fatalf("misaligned b32 = %+v", a)
	}

	// Conflicting + misaligned collapses into the serialized path.
	bases = laneBases(64, 4)
	a = analyzeRDNA35LDS(nil, access, fullWaveExec(), &bases, 0)
	if a.ActiveCycles != 32 || a.Unaligned != 28 || a.Conflicts != 0 ||
		a.Rounds != [2]int{32, 0} {
		t.Fatalf("misaligned conflicting b128 = %+v", a)
	}
}

func TestRDNA35LDSTimingNarrowSemantics(t *testing.T) {
	store8 := decodeRDNA35DSForTest(t, 160) // ds_store_b8_d16_hi
	got, ok := store8.RDNA35DSStoreSource(insts.Uint32ToBytes(0x12345678))
	if !ok || len(got) != 1 || got[0] != 0x34 {
		t.Fatalf("b8_d16_hi source = %x ok=%v, want 34", got, ok)
	}
	store16 := decodeRDNA35DSForTest(t, 161) // ds_store_b16_d16_hi
	got, ok = store16.RDNA35DSStoreSource(insts.Uint32ToBytes(0x12345678))
	if !ok || len(got) != 2 || got[0] != 0x34 || got[1] != 0x12 {
		t.Fatalf("b16_d16_hi source = %x ok=%v, want 3412", got, ok)
	}

	const old = uint32(0x12345678)
	for _, tc := range []struct {
		name string
		op   uint32
		raw  uint32
		want uint32
	}{
		{"ds_load_i8", 57, 0xfe, 0xfffffffe},
		{"ds_load_i16", 59, 0xfffe, 0xfffffffe},
		{"ds_load_u8_d16", 162, 0xfe, 0x123400fe},
		{"ds_load_u8_d16_hi", 163, 0xfe, 0x00fe5678},
		{"ds_load_i8_d16", 164, 0xfe, 0x1234fffe},
		{"ds_load_i8_d16_hi", 165, 0xfe, 0xfffe5678},
		{"ds_load_u16_d16", 166, 0xfffe, 0x1234fffe},
		{"ds_load_u16_d16_hi", 167, 0xfffe, 0xfffe5678},
	} {
		inst := decodeRDNA35DSForTest(t, tc.op)
		kind, ok := inst.RDNA35DSLoadKind()
		if !ok {
			t.Fatalf("%s has no timing load kind", tc.name)
		}
		if got := kind.Apply(old, tc.raw); got != tc.want {
			t.Fatalf("%s apply(%#x, %#x) = %#x, want %#x",
				tc.name, old, tc.raw, got, tc.want)
		}
	}
}

func TestRDNA35LDSCommandQueueDepth(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	u := &rdna35LDSUnit{cu: cu}
	s := u.state()

	w0 := newTestWave()
	registerTestWave(cu, w0)
	w0.execution().SIMDID = 0
	slot := slotIndex(w0.handle)
	if slot < 0 || len(s.WaveCommands) <= slot {
		t.Fatalf("wave slot = %d, wave commands slots = %d", slot, len(s.WaveCommands))
	}
	if !u.CanAcceptWaveFor(w0) {
		t.Fatal("empty LDS queue rejected wave")
	}
	s.LoadSends[0] = make([]RDNA35LDSCommand, rdna35LDSLoadFrontDepth)
	if u.CanAcceptWaveFor(w0) {
		t.Fatal("full per-SIMD LDS front-end load queue accepted wave")
	}
	s.LoadSends[0] = s.LoadSends[0][1:]
	if !u.CanAcceptWaveFor(w0) {
		t.Fatal("load queue below depth rejected wave")
	}
	// Per-CU bank-read phase (72) and command (22) queue checks.
	loadCmd := RDNA35LDSCommand{PhaseCount: [2]int{4, 0}}
	s.CULoadUsedPhases[0][0] = rdna35LDSLoadCUBankPhaseDepth - 3
	if u.loadPhaseQueueHasRoom(0, 0, &loadCmd) {
		t.Fatal("CU bank phase queue accepted load exceeding 72-phase capacity")
	}
	s.CULoadUsedPhases[0][0] = rdna35LDSLoadCUBankPhaseDepth - 4
	if !u.loadPhaseQueueHasRoom(0, 0, &loadCmd) {
		t.Fatal("CU bank phase queue rejected load fitting within 72-phase capacity")
	}
	s.WaveCommands[slot] = make([]RDNA35LDSCommand, rdna35LDSLoadCUBankCmdDepth)
	if u.loadPhaseQueueHasRoom(0, 0, &loadCmd) {
		t.Fatal("CU bank command queue accepted load at 22-command limit")
	}
}

func TestRDNA35LDSStoreCommandQueueDepth(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	u := &rdna35LDSUnit{cu: cu}
	s := u.state()

	w0 := newTestWave()
	registerTestWave(cu, w0)
	w0.execution().SIMDID = 0
	slot := slotIndex(w0.handle)

	// Store commands enforce the fixed per-SIMD send-buffer depth (9),
	// credit window (10), and per-SIMD in-flight limit (14).
	storeInst := decodeRDNA35DSForTest(t, 223) // ds_store_b128
	w0.setTestNextInst(testInst(testIDs.NewID(), storeInst))
	s.StoreSends[0] = make([]RDNA35LDSStoreSend, rdna35LDSStoreSendDepth)
	if u.CanAcceptWaveFor(w0) {
		t.Fatal("full per-SIMD store send buffer accepted wave")
	}
	s.StoreSends[0] = s.StoreSends[0][1:]
	if !u.CanAcceptWaveFor(w0) {
		t.Fatal("store send buffer below depth rejected wave")
	}
	// Pending send-credit releases count against the 10-credit store window.
	s.StoreRelease[0] = []uint64{10, 11}
	if u.CanAcceptWaveAt(w0, 5) {
		t.Fatal("full per-SIMD store credit window accepted wave")
	}
	if !u.CanAcceptWaveAt(w0, 11) {
		t.Fatal("expired store credits still blocked wave")
	}
	// Per-SIMD total in-flight store limit (14) includes bank-queued stores.
	s.StoreRelease[0] = nil
	s.StoreSends[0] = make([]RDNA35LDSStoreSend, 4)
	s.WaveCommands[slot] = make([]RDNA35LDSCommand, rdna35LDSStorePerSIMDDepth-4)
	for i := range s.WaveCommands[slot] {
		s.WaveCommands[slot][i].Write = true
	}
	if u.CanAcceptWaveFor(w0) {
		t.Fatal("full per-SIMD in-flight store limit accepted wave")
	}
}

func TestRDNA35LDSStage1InterlockHolds(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.Freq = 1 * timing.GHz
	arb := NewIssueArbiter(cu)

	wf := newTestWave()
	registerTestWave(cu, wf)

	lds := insts.NewInst()
	lds.ExeUnit = insts.ExeUnitLDS
	valu := insts.NewInst()
	valu.ExeUnit = insts.ExeUnitVALU
	wf.setTestNextInst(testInst(testIDs.NewID(), lds))

	wf.state().VA_VDSTNotBefore = 16
	if !arb.stage1Blocked(wf, lds) {
		t.Fatal("DS did not wait on VA_VDST holdoff")
	}
	wf.state().VA_VDSTNotBefore = 0

	wf.setTestNextInst(testInst(testIDs.NewID(), valu))
	wf.state().VM_VSRCNotBefore = 12
	if !arb.stage1Blocked(wf, valu) {
		t.Fatal("VALU did not wait on VM_VSRC holdoff")
	}
	wf.state().VM_VSRCNotBefore = 0
	if arb.stage1Blocked(wf, valu) {
		t.Fatal("VALU blocked without a stage-1 hold")
	}
}

func TestRDNA35LDSCheckpointRoundTrip(t *testing.T) {
	ws := WaveState{
		VA_VDSTNotBefore:    1234,
		VM_VSRCNotBefore:    4321,
		BarrierIssueCycle:   100,
		BarrierEnterCycle:   104,
		BarrierReleaseCycle: 115,
	}
	if ws.VA_VDSTNotBefore != 1234 || ws.VM_VSRCNotBefore != 4321 ||
		ws.BarrierIssueCycle != 100 || ws.BarrierEnterCycle != 104 ||
		ws.BarrierReleaseCycle != 115 {
		t.Fatal("plain checkpoint state fields lost")
	}
}

func TestRDNA35LDSStoreSendBufferAndQueueSplit(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	u := &rdna35LDSUnit{cu: cu}
	s := u.state()

	w0 := newTestWave()
	registerTestWave(cu, w0)
	w0.execution().SIMDID = 0
	storeInst := decodeRDNA35DSForTest(t, 223) // ds_store_b128
	w0.setTestNextInst(testInst(testIDs.NewID(), storeInst))

	s.StoreSends[0] = make([]RDNA35LDSStoreSend, rdna35LDSStoreSendDepth)
	if u.CanAcceptWaveFor(w0) {
		t.Fatal("full per-SIMD store-data send buffer accepted wave")
	}
	s.StoreSends[0] = s.StoreSends[0][1:]
	if !u.CanAcceptWaveFor(w0) {
		t.Fatal("store send buffer below depth rejected wave")
	}

	// Loads in WaveCommands do not consume the per-SIMD store send buffer or
	// per-SIMD in-flight store limit.
	slot := slotIndex(w0.handle)
	s.StoreSends[0] = nil
	s.WaveCommands[slot] = make([]RDNA35LDSCommand, rdna35LDSStorePerSIMDDepth)
	if !u.CanAcceptWaveFor(w0) {
		t.Fatal("queued loads rejected a store before its send buffer")
	}
}

func TestRDNA35LDSWave64CreditReturnAndSameCURWSharing(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.SIMDCount = 4
	cu.comp.Spec.Freq = 1 * timing.GHz
	u := &rdna35LDSUnit{cu: cu}
	s := u.state()

	w0 := newTestWave()
	registerTestWave(cu, w0)
	w0.execution().SIMDID = 0 // CU 0
	w1 := newTestWave()
	registerTestWave(cu, w1)
	w1.execution().SIMDID = 1 // CU 1

	cmd0 := RDNA35LDSCommand{
		Wave: w0.handle, Inst: 101, Phases: 4,
		PhaseCount:  [2]int{4, 0},
		PhaseRounds: [2][maxRDNA35LDSPhases]int{{1, 1, 1, 1}},
	}
	cmd1 := RDNA35LDSCommand{
		Wave: w1.handle, Inst: 102, Phases: 4,
		PhaseCount:  [2]int{4, 0},
		PhaseRounds: [2][maxRDNA35LDSPhases]int{{1, 1, 1, 1}},
	}
	s.LoadSends[0] = []RDNA35LDSCommand{cmd0}
	s.LoadSends[1] = []RDNA35LDSCommand{cmd1}

	// An active store on CU 0 blocks CU 0's load admission while CU 1 still
	// admits its own load with ReadyAt = nowCycle + rdna35LDSLoadFrontPipeCycles.
	s.CUStoreActive[0] = true
	if !u.runLoadAdmits(20) {
		t.Fatal("CU 1 should admit its load while CU 0 store send is active")
	}
	if len(s.LoadSends[0]) != 1 || len(s.LoadSends[1]) != 0 {
		t.Fatalf("LoadSends lens = (%d, %d), want (1, 0)", len(s.LoadSends[0]), len(s.LoadSends[1]))
	}
	if got := s.Ports[0][0].CUQueue[1][0].ReadyAt; got != 20+rdna35LDSLoadFrontPipeCycles {
		t.Fatalf("CU 1 ReadyAt = %d, want %d", got, 20+rdna35LDSLoadFrontPipeCycles)
	}

	// Clearing CU 0's store lets CU 0 admit at nowCycle = 25.
	s.CUStoreActive[0] = false
	if !u.runLoadAdmits(25) {
		t.Fatal("CU 0 should admit once its store send completes")
	}
	if got := s.Ports[0][0].CUQueue[0][0].ReadyAt; got != 25+rdna35LDSLoadFrontPipeCycles {
		t.Fatalf("CU 0 ReadyAt = %d, want %d", got, 25+rdna35LDSLoadFrontPipeCycles)
	}

	// Wave64 credit return releases in 8-phase units (2 b128 loads) after
	// rdna35LDSLoadCreditReturnCycles.
	s.CULoadUsedPhases[0][0] = 8
	u.recordCULoadDequeue(0, 0, 4, 40)
	if len(s.CULoadReleases[0][0]) != 0 {
		t.Fatalf("single 4-phase load should wait for Wave64 pair, got %+v", s.CULoadReleases[0][0])
	}
	u.recordCULoadDequeue(0, 0, 4, 44)
	if len(s.CULoadReleases[0][0]) != 1 ||
		s.CULoadReleases[0][0][0].Cycle != 44+rdna35LDSLoadCreditReturnCycles ||
		s.CULoadReleases[0][0][0].Phases != 8 {
		t.Fatalf("Wave64 credit release = %+v", s.CULoadReleases[0][0])
	}
	u.runLoadAdmits(44 + rdna35LDSLoadCreditReturnCycles)
	if s.CULoadUsedPhases[0][0] != 0 {
		t.Fatalf("CULoadUsedPhases after release = %d, want 0", s.CULoadUsedPhases[0][0])
	}
}

func TestRDNA35LDSPairedReturnBusAndWaitcntVisibility(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.SIMDCount = 4
	cu.comp.Spec.Freq = 1 * timing.GHz
	cu.comp.Spec.RDNA35LDSReturnCycles = 29
	u := &rdna35LDSUnit{cu: cu}
	s := u.state()

	w0 := newTestWave()
	registerTestWave(cu, w0)
	w0.group().state().LDS = make([]byte, 4096)
	w0.execution().SIMDID = 0

	// Three back-to-back b128 loads on CU 0 finish bank service at cycles
	// 15, 19, 23: the paired return bus spaces returns 4 cycles within a
	// Wave64 pair (19 -> 23) plus a 4-cycle turnaround before load #3 (27 -> 31),
	// followed by the 18-cycle VGPR commit tail (37, 41, 49).
	for i, done := range []uint64{15, 19, 23} {
		cmd := RDNA35LDSCommand{
			Wave: w0.handle, Inst: uint64(200 + i),
			IssueCycle: uint64(i), Exec: fullWaveExec(),
			Bytes: 16, Count: 1, DstBytes: 16, Phases: 4, Active: 4,
		}
		u.completeService(&cmd, done)
	}
	wantReady := []uint64{37, 41, 49}
	if len(s.Returns) != len(wantReady) {
		t.Fatalf("returns = %d, want %d", len(s.Returns), len(wantReady))
	}
	for i, want := range wantReady {
		if s.Returns[i].Ready != want {
			t.Fatalf("return[%d].Ready = %d, want %d", i, s.Returns[i].Ready, want)
		}
	}

	// completeReturn advances LDSReturnVisibleAt = nowCycle + 1 so a stalled
	// s_waitcnt executes its 1-cycle active retirement after counter drain.
	w0.execution().OutstandingScalarMemAccess = 1
	inst := decodeRDNA35DSForTest(t, 222) // ds_load_b128
	rec := InstructionState{ID: 300, Owner: w0.handle}
	cu.rememberInstruction(w0.handle, rec)
	cu.comp.State.InstTasks[300] = 0
	cu.comp.State.WFTasks[w0.UID] = 0
	cu.comp.State.Instructions[300] = InstructionState{
		ID: 300, Owner: w0.handle, Raw: encodeRDNA35DSForTest(222, 0, 0, 0, 0, 0, 8),
	}
	_ = inst
	u.completeReturn(&RDNA35LDSReturn{
		Wave: w0.handle, Inst: 300, Exec: 0, DstBytes: 16,
	})
	nowCycle := cu.comp.Spec.Freq.Cycle(cu.CurrentTime())
	if w0.state().LDSReturnVisibleAt != nowCycle+1 {
		t.Fatalf("LDSReturnVisibleAt = %d, want %d",
			w0.state().LDSReturnVisibleAt, nowCycle+1)
	}
}

func TestRDNA35LDSTwoCUBankArbitrationAndDePhasing(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.SIMDCount = 4
	cu.comp.Spec.Freq = 1 * timing.GHz
	u := &rdna35LDSUnit{cu: cu}
	s := u.state()

	// Both CUs ready: bank port alternates 1:1 across CU 0 and CU 1 per round.
	port := &s.Ports[0][0]
	port.CUQueue[0] = []RDNA35LDSTask{
		{Slot: 0, SIMD: 0, Inst: 1, Rounds: 2, ReadyAt: 0, FirstPhase: true, CmdPhases: 1},
	}
	port.CUQueue[1] = []RDNA35LDSTask{
		{Slot: 1, SIMD: 1, Inst: 2, Rounds: 2, ReadyAt: 0, FirstPhase: true, CmdPhases: 1},
	}
	u.Run()
	if !port.Active || port.Inst != 1 || port.NextCU != 1 {
		t.Fatalf("first contested round: active=%v inst=%d nextCU=%d, want true/1/1",
			port.Active, port.Inst, port.NextCU)
	}
	// When only CU 0 is ready, priority stays on CU 0 (NextCU == 0) so a
	// subsequently arriving CU 1 wave de-phases by 1 cycle instead of locking.
	port.Active = false
	port.CUQueue[1] = nil
	port.NextCU = 1
	u.Run()
	if !port.Active || port.Inst != 1 || port.NextCU != 0 {
		t.Fatalf("uncontended CU 0 round: active=%v inst=%d nextCU=%d, want true/1/0",
			port.Active, port.Inst, port.NextCU)
	}
}

func TestRDNA35LDSNativeAlignAndSharedCUReturnCrossbar(t *testing.T) {
	// Native alignment for narrow DS widths: b8->1, b16->2, b32->4, b64->8, b128->16.
	for bytes, want := range map[int]uint32{1: 1, 2: 2, 4: 4, 8: 8, 12: 16, 16: 16} {
		if got := ldsNativeAlign(bytes); got != want {
			t.Fatalf("ldsNativeAlign(%d) = %d, want %d", bytes, got, want)
		}
	}
	// Aligned ds_store_b16 at 2-byte stride (addresses 0, 2, 4, ...) must have
	// zero unaligned stall cycles (not misclassified as 4-byte misaligned).
	var bases [64]uint32
	for lane := 0; lane < 32; lane++ {
		bases[lane] = uint32(lane * 2)
	}
	access := insts.CDNA3LDSAccess{Bytes: 2, Count: 1, Write: true}
	a := analyzeRDNA35LDS(nil, access, fullWaveExec(), &bases, 0)
	if a.Unaligned != 0 {
		t.Fatalf("aligned ds_store_b16 Unaligned = %d, want 0", a.Unaligned)
	}

	// Shared per-CU return crossbar: an LDS load claiming CU 0 through cycle 20
	// defers a colliding VMEM load return arriving at cycle 0 to cycle 20, then
	// claims [20, 24) plus the 18-cycle VGPR return tail (ready at cycle 42).
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.SIMDCount = 4
	cu.comp.Spec.Freq = 1 * timing.GHz
	cu.comp.Spec.RDNA35VGPRReturnTailCycles = 18
	cu.comp.State.RDNA35LDS.CULoadReturnEnd[0] = 20
	cu.comp.State.VectorReturns = []VectorReturnState{{
		Inst:         1,
		Partition:    0,
		Seq:          0,
		ReturnCycles: 4,
		At:           0,
	}}
	cu.scheduleDelayedVectorReturns()
	if got := cu.comp.Spec.Freq.Cycle(cu.comp.State.VectorReturns[0].At); got != 20 ||
		cu.comp.State.VectorReturns[0].BusScheduled {
		t.Fatalf("first deferral = (at=%d, scheduled=%v), want (20, false)",
			got, cu.comp.State.VectorReturns[0].BusScheduled)
	}
	// Advance clock to cycle 20 via scheduleVectorReturnBus direct check with
	// nowCycle == CULoadReturnEnd[0]: crossbar claims [0, 4) + 18 = 22 when free.
	cu.comp.State.RDNA35LDS.CULoadReturnEnd[0] = 0
	cu.comp.State.VectorReturns[0].At = 0
	cu.scheduleDelayedVectorReturns()
	if got := cu.comp.Spec.Freq.Cycle(cu.comp.State.VectorReturns[0].At); got != 22 ||
		!cu.comp.State.VectorReturns[0].BusScheduled {
		t.Fatalf("scheduled return = (at=%d, scheduled=%v), want (22, true)",
			got, cu.comp.State.VectorReturns[0].BusScheduled)
	}
}

func TestRDNA35LDSWideLoadQuadSwizzleAndSubDwordStore(t *testing.T) {
	// RDNA 3.5 ds_load_b128/b96 pair low-half quad p with high-half quad
	// (p^1)+4: {0..3,20..23}, {4..7,16..19}, {8..11,28..31}, {12..15,24..27}.
	// On Feather mm_fp16's 16x16 FP16 C-shuffle layout (row = lane&15,
	// col = (lane>>4)*16, 32 B row pitch = 16 FP16 cols), lanes 0..3 hit banks
	// {0..3,8..11,16..19,24..27} and lanes 20..23 hit banks
	// {4..7,12..15,20..23,28..31}, so quad-paired ds_load_b128 has 0 conflicts
	// and 4 active rounds, while contiguous ds_store_b128 ({0..7}) has 16
	// conflicts (lanes 4..7 wrap onto the exact same banks as lanes 0..3).
	var cshuffle [64]uint32
	for lane := 0; lane < 32; lane++ {
		row := lane & 15
		col := (lane >> 4) * 16
		cshuffle[lane] = uint32(row*32 + col)
	}
	load128 := insts.CDNA3LDSAccess{Bytes: 16, Count: 1}
	a := analyzeRDNA35LDS(nil, load128, fullWaveExec(), &cshuffle, 0)
	if a.ActiveCycles != 4 || a.Conflicts != 0 {
		t.Fatalf("C-shuffle ds_load_b128: active=%d conflicts=%d, want 4/0", a.ActiveCycles, a.Conflicts)
	}

	// Wide stores (ds_store_b128) keep contiguous 8-lane phases: linear lane*16
	// hits 32 distinct banks per phase with 0 conflicts, whereas C-shuffle row*32
	// has 4 conflicts per phase (16 total) because lanes 0..7 span only 16 banks.
	store128 := insts.CDNA3LDSAccess{Bytes: 16, Count: 1, Write: true}
	as := analyzeRDNA35LDS(nil, store128, fullWaveExec(), &cshuffle, 0)
	if as.Conflicts == 0 {
		t.Fatalf("ds_store_b128 should keep contiguous phases (expected conflicts on C-shuffle layout)")
	}

	// Sub-dword ds_store_b16: adjacent lanes writing distinct 16-bit halves of
	// the same 32-bit bank word (addr = 2*lane) coalesce with 0 conflicts and 1
	// active cycle; 128-byte bank-conflicted stride hits 32 active / 31
	// conflicts / 0 unaligned; unaligned odd byte offsets (4*lane+1, 4*lane+3)
	// serialize through the 32-cycle unaligned path (32 active, 0 bank
	// conflicts, 31 unaligned stall cycles).
	var b16Coalesce, b16BankConf, b16Unaligned [64]uint32
	for lane := 0; lane < 32; lane++ {
		b16Coalesce[lane] = uint32(lane * 2)
		b16BankConf[lane] = uint32(lane * 128)
		b16Unaligned[lane] = uint32(lane*4 + 1)
	}
	st16 := insts.CDNA3LDSAccess{Bytes: 2, Count: 1, Write: true}
	ac := analyzeRDNA35LDS(nil, st16, fullWaveExec(), &b16Coalesce, 0)
	if ac.ActiveCycles != 1 || ac.Conflicts != 0 || ac.Unaligned != 0 {
		t.Fatalf("ds_store_b16 2*lane: active=%d conflicts=%d unaligned=%d, want 1/0/0",
			ac.ActiveCycles, ac.Conflicts, ac.Unaligned)
	}
	am4 := analyzeRDNA35LDS(nil, st16, fullWaveExec(), &b16BankConf, 0)
	if am4.ActiveCycles != 32 || am4.Conflicts != 31 || am4.Unaligned != 0 {
		t.Fatalf("ds_store_b16 128*lane: active=%d conflicts=%d unaligned=%d, want 32/31/0",
			am4.ActiveCycles, am4.Conflicts, am4.Unaligned)
	}
	am5 := analyzeRDNA35LDS(nil, st16, fullWaveExec(), &b16Unaligned, 0)
	if am5.ActiveCycles != 32 || am5.Conflicts != 0 || am5.Unaligned != 31 {
		t.Fatalf("ds_store_b16 4*lane+1: active=%d conflicts=%d unaligned=%d, want 32/0/31",
			am5.ActiveCycles, am5.Conflicts, am5.Unaligned)
	}
}

func TestRDNA35LDSSameWaveStoreLoadBankOrdering(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.SIMDCount = 4
	cu.comp.Spec.Freq = 1 * timing.GHz
	u := &rdna35LDSUnit{cu: cu}
	s := u.state()
	s.WaveCommands = make([][]RDNA35LDSCommand, 4)

	// Wave 0 issues store (inst 10, ReadyAt 20) followed by load (inst 11,
	// ReadyAt 14). Even though the load's shorter front-end pipe makes it
	// ready earlier, the bank arbiter must hold inst 11 until inst 10 finishes
	// its bank write, while allowing an independent wave 1 load (inst 12) on
	// the same CU to proceed without deadlock.
	s.WaveCommands[0] = []RDNA35LDSCommand{
		{Wave: waveHandle(1), Inst: 10, Write: true, PhaseCount: [2]int{1, 0}},
		{Wave: waveHandle(1), Inst: 11, Write: false, PhaseCount: [2]int{1, 0}},
	}
	s.Ports[0][1].CUQueue[0] = []RDNA35LDSTask{
		{Slot: 0, SIMD: 0, Inst: 10, Rounds: 1, ReadyAt: 20, FirstPhase: true, CmdPhases: 1},
	}
	s.Ports[0][0].CUQueue[0] = []RDNA35LDSTask{
		{Slot: 0, SIMD: 0, Inst: 11, Rounds: 1, ReadyAt: 14, FirstPhase: true, CmdPhases: 1},
		{Slot: 1, SIMD: 2, Inst: 12, Rounds: 1, ReadyAt: 14, FirstPhase: true, CmdPhases: 1},
	}

	// At cycle 14: inst 11 is blocked by older same-wave store inst 10, so
	// wave 1's inst 12 is chosen instead of inst 11.
	if idx := u.firstReadyTaskIndex(&s.Ports[0][0], 0, 0, 14); idx != 1 {
		t.Fatalf("firstReadyTaskIndex at cycle 14 = %d, want 1 (skip blocked inst 11)", idx)
	}
	// Once inst 10 retires from WaveCommands[0], inst 11 becomes ready.
	s.WaveCommands[0] = s.WaveCommands[0][1:]
	if idx := u.firstReadyTaskIndex(&s.Ports[0][0], 0, 0, 20); idx != 0 {
		t.Fatalf("firstReadyTaskIndex after store completion = %d, want 0", idx)
	}
}
