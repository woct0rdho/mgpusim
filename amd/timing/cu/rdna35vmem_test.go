package cu

import (
	"encoding/binary"
	"testing"

	"github.com/sarchlab/akita/v5/mem"
	"github.com/sarchlab/akita/v5/mem/memcontrolprotocol"
	"github.com/sarchlab/akita/v5/mem/memprotocol"
	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/akita/v5/sim/timing"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

func makeRDNA35GlobalInst(
	opcode insts.Opcode, addrRegs int, saddr int64, dstReg int, dstCount int,
) *insts.Inst {
	inst := insts.NewInst()
	inst.Format = insts.FormatTable[insts.FLAT]
	inst.FormatType = insts.FLAT
	inst.ExeUnit = insts.ExeUnitVMem
	inst.Segment = 2 // GLOBAL
	inst.Opcode = opcode
	inst.ByteSize = 8
	inst.Addr = insts.NewVRegOperand(0, 4, addrRegs)
	inst.SAddr = insts.NewIntOperand(0, saddr)
	if isFLATStore(inst) {
		inst.Data = insts.NewVRegOperand(0, dstReg, dstCount)
		inst.InstName = "global_store_b128"
	} else {
		inst.Dst = insts.NewVRegOperand(0, dstReg, dstCount)
		inst.InstName = "global_load_b128"
	}
	return inst
}

func newTestRDNA35CU() (*ComputeUnit, *fakeEngine) {
	engine := newFakeEngine()
	cu := newTestComputeUnit("CU", engine)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.SIMDCount = 4
	cu.comp.Spec.Freq = 1 * timing.GHz
	cu.VectorMemUnit = NewVectorMemoryUnit(cu, &defaultCoalescer{log2CacheLineSize: 7})
	return cu, engine
}

func TestRDNA35VMemCntLimitBlocksStage1(t *testing.T) {
	cu, _ := newTestRDNA35CU()
	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.execution().SIMDID = 0
	wf.execution().State = wavefront.WfReady

	load := makeRDNA35GlobalInst(23, 1, 16, 16, 4)  // global_load_b128
	store := makeRDNA35GlobalInst(29, 1, 16, 16, 4) // global_store_b128
	scratch := makeRDNA35GlobalInst(23, 1, 124, 16, 4)
	scratch.Segment = 1

	wf.execution().OutstandingVectorMemAccess = rdna35MaxVMemCnt - 1
	if cu.vmemBlockedByCntLimit(wf, load) {
		t.Fatal("load blocked below 63-entry vmcnt limit")
	}

	wf.execution().OutstandingVectorMemAccess = rdna35MaxVMemCnt
	if !cu.vmemBlockedByCntLimit(wf, load) {
		t.Fatal("load not blocked at 63-entry vmcnt limit")
	}
	if cu.vmemBlockedByCntLimit(wf, scratch) {
		t.Fatal("scratch flat load should not be blocked by global vmcnt limit")
	}

	wf.setTestNextInst(testInst(testIDs.NewID(), load))
	tracker := NewWavefrontStateTracker(cu)
	if got := tracker.classifyReadyWavefront(wf); got != "stage1_wait" {
		t.Fatalf("stage1 vmcnt cap classified as %q, want stage1_wait", got)
	}

	wf.execution().OutstandingVectorMemAccess = 0
	wf.execution().OutstandingVectorMemStore = rdna35MaxVMemCnt
	if !cu.vmemBlockedByCntLimit(wf, store) {
		t.Fatal("store not blocked at 63-entry vscnt limit")
	}
}

func TestRDNA35VMemBusSendCyclesAndSIMDFIFO(t *testing.T) {
	saddrLoad := makeRDNA35GlobalInst(23, 1, 16, 16, 4)
	vaddrLoad := makeRDNA35GlobalInst(23, 2, 124, 16, 4)
	saddrStore := makeRDNA35GlobalInst(29, 1, 16, 16, 4)
	vaddrStore := makeRDNA35GlobalInst(29, 2, 124, 16, 4)

	if got := rdna35VMemBusSendCycles(saddrLoad); got != 1 {
		t.Fatalf("SAddr load bus cycles = %d, want 1", got)
	}
	if got := rdna35VMemBusSendCycles(vaddrLoad); got != 2 {
		t.Fatalf("64-bit vaddr load bus cycles = %d, want 2", got)
	}
	if got := rdna35VMemBusSendCycles(saddrStore); got != 5 {
		t.Fatalf("SAddr st128 bus cycles = %d, want 5", got)
	}
	if got := rdna35VMemBusSendCycles(vaddrStore); got != 6 {
		t.Fatalf("64-bit vaddr st128 bus cycles = %d, want 6", got)
	}

	cu, _ := newTestRDNA35CU()
	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.execution().SIMDID = 0
	wf.execution().State = wavefront.WfReady
	wf.setTestNextInst(testInst(testIDs.NewID(), saddrLoad))

	vmu := cu.VectorMemUnit.(*VectorMemoryUnit)
	vmu.ensureRDNA35State()
	for i := 0; i < rdna35VMemSIMDFIFODepth-1; i++ {
		vmu.state().RDNA35SIMDFIFO[0] = append(vmu.state().RDNA35SIMDFIFO[0], RDNA35VMemCmd{
			WF:        handleOf(wf),
			SIMD:      0,
			BusCycles: 1,
		})
	}
	if !vmu.CanAcceptWaveFor(wf) {
		t.Fatal("SIMD FIFO rejected wave at 7/8 entries")
	}

	vmu.state().RDNA35Waiting = append(vmu.state().RDNA35Waiting, RDNA35VMemCmd{
		WF:        handleOf(wf),
		SIMD:      0,
		BusCycles: 2,
	})
	if vmu.CanAcceptWaveFor(wf) {
		t.Fatal("SIMD FIFO accepted wave at 8/8 entries")
	}

	tracker := NewWavefrontStateTracker(cu)
	if got := tracker.classifyReadyWavefront(wf); got != "issue_wait_vmem" {
		t.Fatalf("full SIMD VMEM FIFO classified as %q, want issue_wait_vmem", got)
	}
	if ready := vmu.waveVMEMFIFOReady(handleOf(wf), 0, 10); ready != 13 {
		t.Fatalf("waveVMEMFIFOReady = %d, want 13", ready)
	}
}

func TestRDNA35VMemInterlocksVA_VDSTAndVM_VSRC(t *testing.T) {
	cu, _ := newTestRDNA35CU()
	wf := newTestWave()
	registerTestWave(cu, wf)
	sched := NewScheduler(cu, nil, nil)

	valu := insts.NewInst()
	valu.ExeUnit = insts.ExeUnitVALU
	valu.InstName = "v_add_nc_u32_e32"
	sched.recordRDNA35IssueInterlocks(wf, valu, 100, 100)
	if got := wf.state().VA_VDSTNotBefore; got != 100+valuToDSIssueCycles {
		t.Fatalf("VA_VDSTNotBefore after VALU = %d, want %d", got, 100+valuToDSIssueCycles)
	}
	// Queued VALU behind WMMAs drains VA_VDST after execCycle, not issue now.
	sched.recordRDNA35IssueInterlocks(wf, valu, 243, 80)
	if got := wf.state().VA_VDSTNotBefore; got != 243+valuToDSIssueCycles {
		t.Fatalf("VA_VDSTNotBefore after queued VALU = %d, want %d", got, 243+valuToDSIssueCycles)
	}

	saddrLoad := makeRDNA35GlobalInst(23, 1, 16, 16, 4)
	sched.recordRDNA35IssueInterlocks(wf, saddrLoad, 200, 200)
	if got := wf.state().VM_VSRCNotBefore; got != 207 {
		t.Fatalf("VM_VSRCNotBefore after SAddr load = %d, want 207", got)
	}

	saddrStore := makeRDNA35GlobalInst(29, 1, 16, 16, 4)
	sched.recordRDNA35IssueInterlocks(wf, saddrStore, 200, 200)
	if got := wf.state().VM_VSRCNotBefore; got != 211 {
		t.Fatalf("VM_VSRCNotBefore after SAddr st128 = %d, want 211", got)
	}

	wmma := insts.NewInst()
	wmma.ExeUnit = insts.ExeUnitVALU
	wmma.FormatType = insts.VOP3P
	wmma.InstName = "v_wmma_f32_16x16x16_f16"
	wf.state().VA_VDSTNotBefore = 0
	sched.recordRDNA35IssueInterlocks(wf, wmma, 300, 300)
	if wf.state().VA_VDSTNotBefore != 0 {
		t.Fatalf("WMMA should not arm VA_VDSTNotBefore, got %d", wf.state().VA_VDSTNotBefore)
	}
}

func TestRDNA35VMemReturnBusAndDelayedStoreAck(t *testing.T) {
	cu, engine := newTestRDNA35CU()
	cu.comp.Spec.VMemStoreAckLatency = 175
	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.execution().SIMDID = 0

	addInst := func(op insts.Opcode, dst, cnt int) uint64 {
		ti := testInst(testIDs.NewID(), makeRDNA35GlobalInst(op, 1, 16, dst, cnt))
		cu.rememberInstruction(wf.handle, ti.saved())
		cu.beginInstruction(wf, ti.ID)
		return ti.ID
	}
	id1, id2, id3 := addInst(23, 16, 4), addInst(21, 20, 2), addInst(29, 24, 4)
	wf.execution().OutstandingVectorMemAccess = 3
	wf.execution().OutstandingVectorMemStore = 1
	cu.assignVectorReturnOrder(id1, 0, 4, 4)
	cu.assignVectorReturnOrder(id2, 0, 2, 2)
	cu.comp.State.VectorUnit.RDNA35InFlightLines[0] = 6
	cu.comp.State.VectorReturns = []VectorReturnState{
		{WF: wf.handle, Inst: id1, Partition: 0, Seq: 0, At: 0, ReturnCycles: 4, LineCount: 4},
		{WF: wf.handle, Inst: id2, Partition: 0, Seq: 1, At: 0, ReturnCycles: 2, LineCount: 2},
		{WF: wf.handle, Inst: id3, Partition: 0, At: cu.comp.Spec.Freq.NCyclesLater(2, 0), IsStore: true},
	}

	// Cycle 0: schedules load1 for [0, 4) on TD return bus; load2 waits in-order.
	if !cu.completeDelayedVectorReturns() || cu.comp.State.VMemReturnBusFree[0] != 4 ||
		cu.comp.State.VectorUnit.RDNA35Metrics.ReturnBusCycles != 4 {
		t.Fatalf("cycle 0 return bus state unexpected: free=%v ret=%d",
			cu.comp.State.VMemReturnBusFree, cu.comp.State.VectorUnit.RDNA35Metrics.ReturnBusCycles)
	}

	// Cycle 2: store ack releases independently of load return sequence 0.
	engine.now = cu.comp.Spec.Freq.NCyclesLater(2, 0)
	if !cu.completeDelayedVectorReturns() ||
		wf.execution().OutstandingVectorMemStore != 0 || wf.execution().OutstandingVectorMemAccess != 2 {
		t.Fatalf("after store ack: outstanding = (%d, %d), want (2, 0)",
			wf.execution().OutstandingVectorMemAccess, wf.execution().OutstandingVectorMemStore)
	}

	// Cycle 4: load1 completes and releases 4 lines; load2 schedules [4, 6).
	engine.now = cu.comp.Spec.Freq.NCyclesLater(4, 0)
	if !cu.completeDelayedVectorReturns() || cu.comp.State.VectorUnit.RDNA35InFlightLines[0] != 2 {
		t.Fatalf("in-flight lines after load1 = %d, want 2", cu.comp.State.VectorUnit.RDNA35InFlightLines[0])
	}

	// Cycle 6: load2 completes and releases remaining 2 lines.
	engine.now = cu.comp.Spec.Freq.NCyclesLater(6, 0)
	if !cu.completeDelayedVectorReturns() || wf.execution().OutstandingVectorMemAccess != 0 ||
		cu.comp.State.VectorUnit.RDNA35InFlightLines[0] != 0 ||
		cu.comp.State.VectorUnit.RDNA35Metrics.ReturnBusCycles != 6 {
		t.Fatalf("final return state = (outstanding=%d, lines=%d, retBus=%d), want (0, 0, 6)",
			wf.execution().OutstandingVectorMemAccess,
			cu.comp.State.VectorUnit.RDNA35InFlightLines[0],
			cu.comp.State.VectorUnit.RDNA35Metrics.ReturnBusCycles)
	}
}

func TestRDNA35VMemBusStallOnlyCountsStoreBufferBackpressure(t *testing.T) {
	cu, _ := newTestRDNA35CU()
	vmu := cu.VectorMemUnit.(*VectorMemoryUnit)
	vmu.ensureRDNA35State()
	s := vmu.state()

	// Load TA-queue fullness must NOT increment SQ_VMEM_BUS_STALL.
	for i := 0; i < rdna35VMemTAQueueDepth; i++ {
		s.RDNA35TAQueue[0] = append(s.RDNA35TAQueue[0], RDNA35VMemCmd{Partition: 0})
	}
	s.RDNA35SIMDFIFO[0] = []RDNA35VMemCmd{{SIMD: 0, Partition: 0, BusCycles: 1}}
	vmu.rdna35StartBusTransfers(10)
	if s.RDNA35Metrics.BusStallCycles != 0 {
		t.Fatalf("load TA-queue backpressure incremented BusStallCycles to %d, want 0",
			s.RDNA35Metrics.BusStallCycles)
	}

	// Full 8 KiB store data buffer increments BusStallCycles once per CU cycle.
	s.RDNA35TAQueue[0] = nil
	s.RDNA35StoreQueueB[0] = rdna35VMemStoreQueueBytes
	s.RDNA35SIMDFIFO[0] = []RDNA35VMemCmd{{SIMD: 0, Partition: 0, IsStore: true, BusCycles: 5, StoreBytes: 512}}
	s.RDNA35SIMDFIFO[2] = []RDNA35VMemCmd{{SIMD: 2, Partition: 0, IsStore: true, BusCycles: 5, StoreBytes: 512}}
	vmu.rdna35StartBusTransfers(11)
	if s.RDNA35Metrics.BusStallCycles != 1 {
		t.Fatalf("store buffer backpressure BusStallCycles = %d, want 1",
			s.RDNA35Metrics.BusStallCycles)
	}
}

func TestRDNA35ScoreboardVCCFromVALUCarryForwarding(t *testing.T) {
	sb := NewScoreboard()

	// VALU sets VCC (v_add_co_u32 -> SetVCCBusy sets VCCFromVALU = true).
	sb.SetVCCBusy(17)
	carryUse := insts.NewInst()
	carryUse.ExeUnit = insts.ExeUnitVALU
	carryUse.FormatType = insts.VOP3b
	carryUse.InstName = "v_add_co_ci_u32_e64"
	carryUse.Src0 = insts.NewVRegOperand(0, 2, 1)
	carryUse.Src1 = insts.NewVRegOperand(0, 3, 1)
	carryUse.Src2 = insts.NewRegOperand(0, 106, 1)
	carryUse.Src2.Register = insts.Regs[insts.VCCLO]

	if !sb.HasHazard(carryUse) {
		t.Fatal("expected raw VCC hazard before VALU bypass check")
	}
	if !sb.hazardOnlyFromVALUVGPR(carryUse) {
		t.Fatal("VALU->VALU VCC carry should bypass via hazardOnlyFromVALUVGPR")
	}
	if !sb.AnyVCCBusy() {
		t.Fatal("VALU->SALU/branch AnyVCCBusy must still see busy VCC")
	}

	// SALU sets VCC (VCCFromVALU = false): VALU carry must NOT bypass.
	sb.VCCFromVALU = false
	if sb.hazardOnlyFromVALUVGPR(carryUse) {
		t.Fatal("SALU->VALU VCC must not bypass via hazardOnlyFromVALUVGPR")
	}
}

func TestRDNA35CoalescerSAddrZeroUsesS0S1(t *testing.T) {
	spec := SpecForArchitecture(arch.RDNA35)
	cu := checkpointCU(t, spec)
	wf := checkpointGroup(cu).waves()[0]
	wf.execution().SIMDID = 0
	wf.SetEXEC(1) // lane 0 active

	baseAddr := uint64(0x0000_0001_2345_0000)
	wf.WriteOperand(insts.NewSRegOperand(0, 0, 2), 0, baseAddr)
	wf.WriteOperand(insts.NewVRegOperand(0, 4, 1), 0, 0x80)

	// Real RDNA 3.5 encoding: global_load_b128 v[16:19], v4, s[0:1] offset:0x40
	raw := make([]byte, 8)
	binary.LittleEndian.PutUint32(raw[0:4], 0xdc000000|(2<<16)|(23<<18)|0x40)
	binary.LittleEndian.PutUint32(raw[4:8], (4<<0)|(0<<16)|(16<<24))
	decoded, err := cu.Decoder.Decode(raw)
	if err != nil {
		t.Fatal(err)
	}
	ti := newTestInstruction(cu.comp.NewID(), decoded)
	ti.Raw = raw
	wf.setTestInst(ti)

	c := &defaultCoalescer{ids: cu.comp, log2CacheLineSize: 7}
	txs, _ := c.generateMemTransactions(wf)
	if len(txs) != 1 {
		t.Fatalf("transactions = %d, want 1", len(txs))
	}
	req := txs[0].Read.Payload.(memprotocol.ReadReq)
	wantLine := (baseAddr + 0x80 + 0x40) &^ uint64((1<<7)-1)
	if req.Address != wantLine {
		t.Fatalf("coalesced ReadReq.Address = %#x, want %#x (s[0:1] + v4 + off)",
			req.Address, wantLine)
	}
}

func TestRDNA35SharedMemLDSPortAndVMemToLDSDrain(t *testing.T) {
	cu, engine := newTestRDNA35CU()
	pool := NewWavefrontPool(cu, 0, 10)
	cu.WfPools = []*WavefrontPool{pool}
	w0 := newTestWave()
	w1 := newTestWave()
	for _, w := range []*Wavefront{w0, w1} {
		registerTestWave(cu, w)
		w.execution().SIMDID = 0
		w.execution().State = wavefront.WfReady
		testAddWave(pool, w)
	}
	w0.execution().UserPriority = 3
	w1.execution().UserPriority = 0

	gld := makeRDNA35GlobalInst(23, 1, 16, 16, 4)
	dsld := insts.NewInst()
	dsld.FormatType = insts.DS
	dsld.Opcode = 255
	dsld.ExeUnit = insts.ExeUnitLDS
	dsld.InstName = "ds_load_b128"
	w0.setTestNextInst(testInst(cu.comp.NewID(), gld))
	w1.setTestNextInst(testInst(cu.comp.NewID(), dsld))

	// Shared RDNA 3.5 SIMD MEM/LDS issue port: priority-3 VMEM beats priority-0 LDS.
	arb := NewIssueArbiter(cu)
	issued := arb.Arbitrate(cu.WfPools)
	if len(issued) != 1 || issued[0].handle != w0.handle {
		t.Fatalf("shared MEM/LDS port issued %d waves (want only prio-3 VMEM wave)", len(issued))
	}

	// Same-wave VMEM->LDS drain blocks ds_load while VMEM is pending on the bus
	// and for 6 cycles after BusEndCycle.
	vu := cu.VectorMemUnit.(*VectorMemoryUnit)
	vu.ensureRDNA35State()
	vu.state().RDNA35SIMDFIFO[0] = []RDNA35VMemCmd{{
		WF: w0.handle, Inst: cu.comp.NewID(), SIMD: 0, Partition: 0, BusCycles: 1, ReturnCycles: 4,
	}}
	if !arb.stage1Blocked(w0, dsld) {
		t.Fatal("ds_load must wait in Stage 1 while same-wave VMEM is pending in SIMD FIFO")
	}
	engine.now = cu.comp.Spec.Freq.NCyclesLater(10, 0)
	vu.rdna35StartBusTransfers(10)
	if got := w0.state().VMemToLDSNotBefore; got != 17 {
		t.Fatalf("VMemToLDSNotBefore = %d, want 17 (EndCycle 11 + 6)", got)
	}
	if !arb.stage1Blocked(w0, dsld) {
		t.Fatal("ds_load must wait until VMemToLDSNotBefore")
	}
	engine.now = cu.comp.Spec.Freq.NCyclesLater(17, 0)
	if arb.stage1Blocked(w0, dsld) {
		t.Fatal("ds_load should clear Stage 1 at VMemToLDSNotBefore")
	}
}

func TestRDNA35LDSSinglePortedBankPartitionAndClauseStoreBus(t *testing.T) {
	cu, _ := newTestRDNA35CU()
	lds := &rdna35LDSUnit{cu: cu}
	s := lds.state()

	// Enqueue one read task (ReadyAt=10) and one write task (ReadyAt=12) on
	// partition 0; only one bank round may be active on partition 0 per cycle.
	s.Ports[0][0].CUQueue[0] = []RDNA35LDSTask{
		{Slot: 0, SIMD: 0, Inst: 1, Rounds: 2, ReadyAt: 10, FirstPhase: true, CmdPhases: 1},
	}
	s.Ports[0][1].CUQueue[0] = []RDNA35LDSTask{
		{Slot: 0, SIMD: 0, Inst: 2, Rounds: 2, ReadyAt: 12, FirstPhase: true, CmdPhases: 1},
	}
	lds.startBankRounds(12)
	if !s.Ports[0][0].Active || s.Ports[0][1].Active {
		t.Fatalf("single-ported partition 0 must run only older read (read=%v write=%v)",
			s.Ports[0][0].Active, s.Ports[0][1].Active)
	}

	// s_clause store burst holds per-CU store-send bus ownership on the active SIMD.
	w0 := newTestWave()
	w2 := newTestWave()
	registerTestWave(cu, w0)
	registerTestWave(cu, w2)
	w0.execution().SIMDID = 0
	w2.execution().SIMDID = 2
	s.StoreSends[0] = []RDNA35LDSStoreSend{
		{Command: RDNA35LDSCommand{Wave: w0.handle, Inst: 10, Write: true}, SendCycles: 5, ClauseCont: true},
		{Command: RDNA35LDSCommand{Wave: w0.handle, Inst: 11, Write: true}, SendCycles: 5, ClauseCont: false},
	}
	s.StoreSends[2] = []RDNA35LDSStoreSend{
		{Command: RDNA35LDSCommand{Wave: w2.handle, Inst: 12, Write: true}, SendCycles: 5, ClauseCont: false},
	}
	s.CUStoreActive[0] = true
	s.CUStoreSIMD[0] = 0
	s.CUStoreCmd[0] = s.StoreSends[0][0]
	s.StoreSends[0] = s.StoreSends[0][1:]
	s.CUStoreEnd[0] = 20
	lds.runCUStoreSend(0, 4, 20)
	if !s.CUStoreActive[0] || s.CUStoreSIMD[0] != 0 {
		t.Fatalf("clause store burst should keep CU0 store-send on SIMD0, got active=%v simd=%d",
			s.CUStoreActive[0], s.CUStoreSIMD[0])
	}
}

func TestRDNA35GL0InvHandshakeAndCheckpoint(t *testing.T) {
	spec := SpecForArchitecture(arch.RDNA35)
	spec.L1VControlPorts = [2]messaging.RemotePort{"L0V0.Control", "L0V1.Control"}
	cu := checkpointCU(t, spec)
	port := cu.comp.Ports.L1VControl[0]

	// Triggering buffer_gl0_inv on partition 0 sends CmdPause immediately.
	cu.triggerGL0Inv(0)
	if !cu.hasActiveGL0Inv() || cu.comp.State.GL0Inv[0].Phase != gl0InvWaitPause {
		t.Fatalf("after trigger: active=%v phase=%d, want true/%d",
			cu.hasActiveGL0Inv(), cu.comp.State.GL0Inv[0].Phase, gl0InvWaitPause)
	}
	if cu.gl0InvBlockingTA(0) {
		t.Fatal("gl0InvBlockingTA should clear once CmdPause leaves L1VControl[0]")
	}
	pauseMsg, ok := port.RetrieveOutgoing()
	if !ok || pauseMsg.Dst != "L0V0.Control" ||
		pauseMsg.Payload.(memcontrolprotocol.Req).Command != memcontrolprotocol.CmdPause {
		t.Fatalf("expected CmdPause to L0V0.Control, got ok=%v msg=%+v", ok, pauseMsg)
	}

	// Ack CmdPause -> transitions to WaitInvalidate and sends CmdInvalidate.
	port.Deliver(messaging.Msg{ID: cu.comp.NewID(), RspTo: pauseMsg.ID, Payload: memcontrolprotocol.Rsp{}})
	if !cu.processInputFromL1VControl() || cu.comp.State.GL0Inv[0].Phase != gl0InvWaitInvalidate {
		t.Fatalf("after pause ack: phase=%d, want %d", cu.comp.State.GL0Inv[0].Phase, gl0InvWaitInvalidate)
	}
	invMsg, ok := port.RetrieveOutgoing()
	if !ok || invMsg.Payload.(memcontrolprotocol.Req).Command != memcontrolprotocol.CmdInvalidate {
		t.Fatalf("expected CmdInvalidate, got ok=%v msg=%+v", ok, invMsg)
	}

	// Checkpoint mid-handshake while waiting on CmdInvalidate, then restore.
	restored := roundTripCUState(t, cu)
	if restored.comp.State.GL0Inv[0].Phase != gl0InvWaitInvalidate ||
		restored.comp.State.GL0Inv[0].CtrlReqID != invMsg.ID {
		t.Fatalf("restored GL0Inv = %+v, want phase=%d reqID=%d",
			restored.comp.State.GL0Inv[0], gl0InvWaitInvalidate, invMsg.ID)
	}

	// Ack CmdInvalidate -> sends CmdEnable; re-triggering during WaitEnable
	// arms PendingAgain and starts a second CmdPause upon enable completion.
	rPort := restored.comp.Ports.L1VControl[0]
	rPort.Deliver(messaging.Msg{ID: restored.comp.NewID(), RspTo: invMsg.ID, Payload: memcontrolprotocol.Rsp{}})
	restored.processInputFromL1VControl()
	enMsg, ok := rPort.RetrieveOutgoing()
	if !ok || enMsg.Payload.(memcontrolprotocol.Req).Command != memcontrolprotocol.CmdEnable {
		t.Fatalf("expected CmdEnable, got ok=%v msg=%+v", ok, enMsg)
	}

	restored.triggerGL0Inv(0)
	if !restored.comp.State.GL0Inv[0].PendingAgain {
		t.Fatal("trigger during WaitEnable should arm PendingAgain")
	}
	rPort.Deliver(messaging.Msg{ID: restored.comp.NewID(), RspTo: enMsg.ID, Payload: memcontrolprotocol.Rsp{}})
	restored.processInputFromL1VControl()
	if restored.comp.State.GL0Inv[0].Phase != gl0InvWaitPause || restored.comp.State.GL0Inv[0].PendingAgain {
		t.Fatalf("after enable ack with PendingAgain: state=%+v", restored.comp.State.GL0Inv[0])
	}
	pause2, ok := rPort.RetrieveOutgoing()
	if !ok || pause2.Payload.(memcontrolprotocol.Req).Command != memcontrolprotocol.CmdPause {
		t.Fatalf("expected re-triggered CmdPause, got ok=%v msg=%+v", ok, pause2)
	}
}

func TestRDNA35ScratchSVE0BusSendCycles(t *testing.T) {
	// SVE=0 scratch carries 0 SQ->TA address beats; SVE=1 carries 1 beat.
	makeScratch := func(op insts.Opcode, regs int, sve bool) *insts.Inst {
		inst := makeRDNA35GlobalInst(op, 1, 124, 16, regs)
		inst.Segment = 1
		inst.ScratchVGPREnabled = sve
		return inst
	}
	for _, tc := range []struct {
		name string
		inst *insts.Inst
		want uint64
	}{
		{"load_b128_sve0", makeScratch(23, 4, false), 0},
		{"load_b128_sve1", makeScratch(23, 4, true), 1},
		{"store_b32_sve0", makeScratch(26, 1, false), 1},
		{"store_b128_sve0", makeScratch(29, 4, false), 4},
	} {
		if got := rdna35VMemBusSendCycles(tc.inst); got != tc.want {
			t.Fatalf("%s bus cycles = %d, want %d", tc.name, got, tc.want)
		}
	}
}

func TestRDNA35CachedScratchCoalescing(t *testing.T) {
	// With ScratchBase != 0, scratch_load_b128 uses 128 B dword-interleaved
	// stride across 32 active lanes (4 contiguous 128 B cache lines) and is
	// subject to the 63-entry vmcnt ceiling.
	spec := SpecForArchitecture(arch.RDNA35)
	cu := checkpointCU(t, spec)
	wf := checkpointGroup(cu).waves()[0]
	wf.raw().WavefrontSize = 32
	wf.execution().SIMDID = 0
	wf.execution().ScratchBase = 0x1000_0000
	wf.SetEXEC(0xffff_ffff)

	scratchLd := makeRDNA35GlobalInst(23, 1, 124, 16, 4)
	scratchLd.Segment = 1
	wf.execution().OutstandingVectorMemAccess = rdna35MaxVMemCnt
	if !cu.vmemBlockedByCntLimit(wf, scratchLd) {
		t.Fatal("cached scratch load (ScratchBase != 0) must obey 63-entry vmcnt limit")
	}

	raw := make([]byte, 8)
	// RDNA 3.5 scratch_load_b128 v[16:19], off, off offset:0 (SVE=0, SADDR=0x7c).
	binary.LittleEndian.PutUint32(raw[0:4], 0xdc000000|(1<<16)|(23<<18))
	binary.LittleEndian.PutUint32(raw[4:8], (0x7c<<16)|(16<<24))
	decoded, err := cu.Decoder.Decode(raw)
	if err != nil {
		t.Fatal(err)
	}
	ti := newTestInstruction(cu.comp.NewID(), decoded)
	ti.Raw = raw
	wf.setTestInst(ti)

	c := &defaultCoalescer{ids: cu.comp, log2CacheLineSize: 7}
	txs, _ := c.generateMemTransactions(wf)
	if len(txs) != 4 {
		t.Fatalf("scratch_load_b128 transactions = %d, want 4 coalesced 128 B lines", len(txs))
	}
	for i, tx := range txs {
		req := tx.Read.Payload.(memprotocol.ReadReq)
		want := uint64(0x1000_0000) + uint64(i)*128
		if req.Address != want {
			t.Fatalf("tx[%d].Address = %#x, want %#x", i, req.Address, want)
		}
	}
}

func TestRDNA35GLCAndDLCRouting(t *testing.T) {
	spec := SpecForArchitecture(arch.RDNA35)
	spec.VectorMemModules = mem.AddressMapper{Destinations: []messaging.RemotePort{"L0V.Top"}}
	spec.VectorMemGLCModules = mem.AddressMapper{Destinations: []messaging.RemotePort{"GLCBypass.Top"}}
	spec.VectorMemGLCNTModules = mem.AddressMapper{Destinations: []messaging.RemotePort{"GLCBypassNT.Top"}}
	cu := checkpointCU(t, spec)
	vmu := cu.VectorMemUnit.(*VectorMemoryUnit)
	wf := checkpointGroup(cu).waves()[0]

	for _, tc := range []struct {
		name             string
		isStore, glc, dlc bool
		wantDst          messaging.RemotePort
		wantNT           bool
	}{
		{"load_default", false, false, false, "L0V.Top", false},
		{"load_dlc", false, false, true, "L0V.Top", true},
		{"load_glc", false, true, false, "GLCBypass.Top", false},
		{"load_glc_dlc", false, true, true, "GLCBypassNT.Top", true},
		{"store_glc_dlc", true, true, true, "L0V.Top", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			inst := makeRDNA35GlobalInst(23, 1, 16, 16, 4)
			tx := VectorMemAccessInfo{
				Read:      messaging.Msg{ID: 1, Payload: memprotocol.ReadReq{Address: 0x100, AccessByteSize: 128}},
				Wavefront: wf,
			}
			if tc.isStore {
				inst = makeRDNA35GlobalInst(29, 1, 16, 16, 4)
				tx = VectorMemAccessInfo{
					Write:     messaging.Msg{ID: 1, Payload: memprotocol.WriteReq{Address: 0x100, Data: make([]byte, 128)}},
					Wavefront: wf,
				}
			}
			inst.GlobalLevelCoherent = tc.glc
			inst.DeviceLevelCoherent = tc.dlc

			acc := vmu.rdna35BuildAccesses(wf, inst, tc.isStore, 0, []VectorMemAccessInfo{tx})
			if tc.isStore {
				if acc[0].Write.Dst != tc.wantDst {
					t.Fatalf("store dst = %q, want %q", acc[0].Write.Dst, tc.wantDst)
				}
				return
			}
			if acc[0].Read.Dst != tc.wantDst ||
				acc[0].Read.Payload.(memprotocol.ReadReq).NonTemporal != tc.wantNT {
				t.Fatalf("load dst=%q NT=%v, want %q %v",
					acc[0].Read.Dst, acc[0].Read.Payload.(memprotocol.ReadReq).NonTemporal, tc.wantDst, tc.wantNT)
			}
		})
	}
}

func TestRDNA35ScoreboardSCCRead(t *testing.T) {
	sb := NewScoreboard()

	// SALU s_add_u32 marks SCC busy; carry/select consumers must observe it.
	add := insts.NewInst()
	add.ExeUnit = insts.ExeUnitScalar
	add.FormatType = insts.SOP2
	add.InstName = "s_add_u32"
	add.Dst = insts.NewSRegOperand(0, 2, 1)
	sb.MarkBusy(add, 4)

	for _, name := range []string{"s_addc_u32", "s_subb_u32", "s_cselect_b64"} {
		consumer := insts.NewInst()
		consumer.ExeUnit = insts.ExeUnitScalar
		consumer.FormatType = insts.SOP2
		consumer.InstName = name
		consumer.Src0 = insts.NewSRegOperand(0, 4, 1)
		consumer.Src1 = insts.NewSRegOperand(0, 5, 1)
		if !sb.HasHazard(consumer) {
			t.Fatalf("%s failed to detect SCC hazard while SCCBusyUntil=%d", name, sb.SCCBusyUntil)
		}
	}
}

func TestRDNA35ScoreboardSMEMHazards(t *testing.T) {
	sb := NewScoreboard()

	// RDNA 3.5 SALU->SMEM structural drain (+8) and SGPR-file read (+9).
	salu := insts.NewInst()
	salu.Dst = insts.NewSRegOperand(0, 8, 2)
	sb.MarkSALUSMEMHazard(salu, 0)

	indepSMEM := insts.NewInst()
	indepSMEM.ExeUnit = insts.ExeUnitScalar
	indepSMEM.Format = insts.FormatTable[insts.SMEM]
	indepSMEM.Base = insts.NewSRegOperand(0, 4, 2)

	depSMEM := insts.NewInst()
	depSMEM.ExeUnit = insts.ExeUnitScalar
	depSMEM.Format = insts.FormatTable[insts.SMEM]
	depSMEM.Base = insts.NewSRegOperand(0, 8, 2)

	for range 8 {
		if !sb.HasHazard(indepSMEM) || !sb.HasHazard(depSMEM) {
			t.Fatal("SMEM should stall during 8-cycle SALU->SMEM structural drain")
		}
		sb.Tick()
	}
	if sb.HasHazard(indepSMEM) {
		t.Fatal("independent SMEM should clear after 8 cycles")
	}
	if !sb.HasHazard(depSMEM) {
		t.Fatal("SGPR-dependent SMEM should still stall at cycle 8 (needs 9 cycles)")
	}
	sb.Tick()
	if sb.HasHazard(depSMEM) {
		t.Fatal("SGPR-dependent SMEM should clear after 9 cycles")
	}

	// SMEM->SALU SGPR writeback marks destination SGPR busy with SALU forwarding.
	sb.Clear()
	sb.MarkSMEMReturnBusy(insts.NewSRegOperand(0, 20, 1), 3)
	if sb.SGPRBusyUntil[20] != 3 || !sb.SGPRFromSALU[20] {
		t.Fatalf("MarkSMEMReturnBusy got busy=%d fromSALU=%v, want 3 true",
			sb.SGPRBusyUntil[20], sb.SGPRFromSALU[20])
	}
}

func TestRDNA35WGPLFSRSeed(t *testing.T) {
	// WGP 0 preserves the base SQG reset seed; distinct physical WGPs get
	// distinct non-zero seeds.
	s0 := SpecForArchitecture(arch.RDNA35)
	if got := rdna35WGPLFSRSeed(s0); got != rdna35ArbLFSRResetSeed {
		t.Fatalf("WGP 0 seed = %#x, want %#x", got, rdna35ArbLFSRResetSeed)
	}
	seen := map[uint32]bool{rdna35ArbLFSRResetSeed: true}
	for se := range 2 {
		for sa := range 2 {
			for wgp := range 5 {
				if se == 0 && sa == 0 && wgp == 0 {
					continue
				}
				sp := s0
				sp.HardwareShaderEngineID = se
				sp.HardwareShaderArrayID = sa
				sp.HardwareWGPID = wgp
				seed := rdna35WGPLFSRSeed(sp)
				if seed == 0 || seen[seed] {
					t.Fatalf("non-unique or zero seed %#x for se=%d sa=%d wgp=%d", seed, se, sa, wgp)
				}
				seen[seed] = true
			}
		}
	}
}

func TestRDNA35MultiScalarReturn(t *testing.T) {
	// A 4-SIMD RDNA 3.5 WGP drains up to ScalarUnitCount=4 scalar memory
	// responses in one cycle so 4-SIMD smem_burst4-0x0f does not serialize.
	spec := SpecForArchitecture(arch.RDNA35)
	spec.ScalarUnitCount = 4
	cu := checkpointCU(t, spec)
	toScalarMem := newFakePort("CU.ScalarMem")
	cu.ToScalarMem = toScalarMem
	cu.comp.Ports.ScalarMem = toScalarMem
	wf := checkpointGroup(cu).waves()[0]
	wf.execution().OutstandingScalarMemAccess = 4

	for i := range 4 {
		raw := make([]byte, 8)
		// RDNA 3.5 s_load_b32 s(10+i), s[0:1], 0x0 (SMEM op=0, sbase=0, soffset=NULL).
		binary.LittleEndian.PutUint32(raw[0:4], 0xf4000000|uint32(10+i)<<6)
		binary.LittleEndian.PutUint32(raw[4:8], 0xf8000000)
		decoded, err := cu.Decoder.Decode(raw)
		if err != nil {
			t.Fatal(err)
		}
		reqID := cu.comp.NewID()
		instID := cu.comp.NewID()
		ti := newTestInstruction(instID, decoded)
		ti.Raw = raw
		cu.rememberInstruction(wf.handle, ti.saved())
		cu.comp.State.Scalar = append(cu.comp.State.Scalar, ScalarAccessState{
			Req:      messaging.Msg{ID: reqID},
			WF:       wf.handle,
			Inst:     instID,
			Register: insts.SReg(10 + i).RegType,
		})
		toScalarMem.incoming = append(toScalarMem.incoming, messaging.Msg{
			ID:      cu.comp.NewID(),
			RspTo:   reqID,
			Payload: memprotocol.DataReadyRsp{Data: []byte{byte(i + 1), 0, 0, 0}},
		})
	}
	if !cu.processInputFromScalarMem() {
		t.Fatal("processInputFromScalarMem returned false with 4 pending responses")
	}
	if wf.execution().OutstandingScalarMemAccess != 0 || len(cu.comp.State.Scalar) != 0 {
		t.Fatalf("expected all 4 scalar responses drained in 1 cycle; outstanding=%d remaining=%d",
			wf.execution().OutstandingScalarMemAccess, len(cu.comp.State.Scalar))
	}
}

func makeTestStore128Inst() *insts.Inst {
	st128 := insts.NewInst()
	st128.ExeUnit = insts.ExeUnitVMem
	st128.FormatType = insts.FLAT
	st128.Opcode = 29 // flat_store_b128
	st128.Addr = insts.NewVRegOperand(10, 10, 1)
	st128.Data = insts.NewVRegOperand(16, 16, 4)
	return st128
}

func TestRDNA35StoreSectorCadence(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.SetEXEC(0xffffffff)
	st128 := makeTestStore128Inst()

	makeAccesses := func(count, dirtyBytes int) []VectorAccessState {
		out := make([]VectorAccessState, count)
		for i := range out {
			mask := make([]bool, 128)
			for b := 0; b < dirtyBytes; b++ {
				mask[b] = true
			}
			out[i] = VectorAccessState{
				Write: messaging.Msg{
					Payload: memprotocol.WriteReq{Data: make([]byte, 128), DirtyMask: mask},
				},
			}
		}
		return out
	}

	// 64 B sector store timing: full64_8L=16, part32_16L=32, stride128_32L=64.
	for _, tc := range []struct {
		name       string
		lines      int
		dirtyBytes int
		wantCycles uint64
	}{
		{"full64_8L", 8, 64, 16},
		{"part32_16L", 16, 32, 32},
		{"stride128_32L", 32, 16, 64},
	} {
		if _, cy := rdna35AnnotateStoreAccesses(wf, st128, makeAccesses(tc.lines, tc.dirtyBytes)); cy != tc.wantCycles {
			t.Fatalf("%s store cycles = %d, want %d", tc.name, cy, tc.wantCycles)
		}
	}
}

func TestRDNA35PendingBusWAR(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.execution().SIMDID = 0

	u := NewVectorMemoryUnit(cu, nil)
	cu.VectorMemUnit = u
	u.ensureRDNA35State()
	u.state().RDNA35SIMDFIFO[0] = []RDNA35VMemCmd{{
		WF:          wf.handle,
		SrcVGPRMask: vmemCmdSrcVGPRMask(makeTestStore128Inst(), true),
	}}
	if !u.waveHasPendingBusWAR(wf.handle, 0, makeTestVAddInst(17, 17)) {
		t.Fatal("waveHasPendingBusWAR missed VGPR data overwrite (v17)")
	}
	if !u.waveHasPendingBusWAR(wf.handle, 0, makeTestVAddInst(10, 10)) {
		t.Fatal("waveHasPendingBusWAR missed VGPR addr overwrite (v10)")
	}
	if u.waveHasPendingBusWAR(wf.handle, 0, makeTestVAddInst(30, 30)) {
		t.Fatal("waveHasPendingBusWAR falsely blocked unrelated VGPR (v30)")
	}
}
