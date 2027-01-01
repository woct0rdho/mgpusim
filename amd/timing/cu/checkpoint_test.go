package cu

import (
	"bytes"
	"testing"

	"github.com/sarchlab/akita/v5/mem"
	"github.com/sarchlab/akita/v5/mem/memprotocol"
	"github.com/sarchlab/akita/v5/sim"
	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/akita/v5/sim/messaging/direct"
	"github.com/sarchlab/akita/v5/sim/messaging/twowaybuffered"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/emu/cdna3"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/kernels"
	"github.com/sarchlab/mgpusim/v5/amd/protocol"
	"github.com/sarchlab/mgpusim/v5/amd/timing/scalaratomic"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

func TestCheckpointPreservesBarrierAndLDSIdentity(t *testing.T) {
	original := checkpointCU(t)
	grid := kernels.NewGridBuilder(original.comp)
	grid.SetKernel(kernels.KernelLaunchInfo{
		CodeObject: &insts.KernelCodeObject{KernelCodeObjectMeta: &insts.KernelCodeObjectMeta{}},
		Packet: &kernels.HsaKernelDispatchPacket{GridSizeX: 128, GridSizeY: 1, GridSizeZ: 1,
			WorkgroupSizeX: 128, WorkgroupSizeY: 1, WorkgroupSizeZ: 1},
	})
	raw := grid.NextWG()
	wg := original.wrapWG(raw, messaging.Msg{ID: original.comp.NewID(), Payload: protocol.MapWGReq{}})
	g := original.comp.State.Groups[wg.slot]
	g.LDS = []byte{11, 13, 17, 19}
	original.comp.State.Groups[wg.slot] = g
	for _, wf := range wg.waves() {
		wf.execution().State = wavefront.WfAtBarrier
		wf.execution().SampleIssueTime = 123
		wf.execution().SampleFinishTime = 456
		original.WfPools[0].AddWf(wf)
	}
	original.comp.State.Scheduler.Barrier = []waveHandle{handleOf(wg.waves()[0])}
	original.comp.State.Scheduler.NoProgress = 27
	original.comp.State.LDS.Exec = handleOf(wg.waves()[1])
	original.comp.State.LDS.Cycles = 3
	restored := roundTripCUState(t, original)
	restoredWG := &WorkGroup{cu: restored, UID: wg.UID}
	if restoredWG == wg || !bytes.Equal(restoredWG.state().LDS, wg.state().LDS) {
		t.Fatal("LDS not restored independently")
	}
	rs := restored.Scheduler.(*SchedulerImpl)
	if restored.wave(rs.state().Barrier[0]).state() != restoredWG.waves()[0].state() ||
		restored.WfPools[0].waves()[0].state() != restoredWG.waves()[0].state() {
		t.Fatal("barrier and pool do not share the restored wavefront")
	}
	lds := restored.LDSUnit.(*LDSUnit)
	if restored.wave(lds.state().Exec).state() != restoredWG.waves()[1].state() || lds.state().Cycles != 3 ||
		rs.state().NoProgress != 27 {
		t.Fatal("pipeline progress was not restored")
	}
	if restoredWG.waves()[0].execution().SampleIssueTime != 123 ||
		restoredWG.waves()[0].execution().SampleFinishTime != 456 {
		t.Fatal("sampling timestamps lost")
	}
	if &restoredWG.waves()[0].group().state().LDS[0] != &restoredWG.waves()[1].group().state().LDS[0] {
		t.Fatal("restored waves do not resolve shared canonical LDS")
	}
	restoredWG.state().LDS[0] = 23
	if wg.state().LDS[0] != 11 {
		t.Fatal("restored LDS still aliases source")
	}
}

func checkpointCU(t *testing.T, specs ...Spec) *ComputeUnit {
	t.Helper()
	return checkpointCUWithTracking(t, false, specs...)
}

func checkpointCUWithTracking(t *testing.T, tracking bool, specs ...Spec) *ComputeUnit {
	t.Helper()
	c, _ := checkpointCUAndSimulation(t, tracking, specs...)
	return c
}

func checkpointCUAndSimulation(t *testing.T, tracking bool, specs ...Spec) (*ComputeUnit, *sim.Simulation) {
	t.Helper()
	builder := sim.MakeBuilder()
	if tracking {
		builder = builder.WithTaskTracking()
	}
	simulation := builder.Build()
	t.Cleanup(func() {
		if err := simulation.Terminate(); err != nil {
			t.Error(err)
		}
	})
	spec := DefaultSpec()
	spec.VectorMemModules = mem.AddressMapper{Destinations: []messaging.RemotePort{"VectorMem"}}
	if len(specs) > 0 {
		spec = specs[0]
		if len(spec.VectorMemModules.Destinations) == 0 {
			spec.VectorMemModules = mem.AddressMapper{Destinations: []messaging.RemotePort{"VectorMem"}}
		}
	}
	builderCU := MakeBuilder().WithSimulation(simulation).WithSpec(spec)
	if spec.IsCDNA3 {
		decoder := insts.NewDisassembler()
		decoder.IsCDNA3 = true
		resources := Resources{Decoder: decoder, ALU: cdna3.NewALU(nil)}
		if spec.AtomicWindow > 0 {
			resources.AtomicDirectory = scalaratomic.NewDirectory(simulation, "Sectors", 64)
		}
		builderCU = builderCU.WithResources(resources)
	}
	comp := builderCU.Build("CU")
	names := []string{DispatchPortName, InstMemPortName, ScalarMemPortName, VectorMemPortName}
	if spec.CoherentScalar != "" {
		names = append(names, "CoherentScalar[0]")
	}
	if spec.Texture.enabled() {
		names = append(names, VectorBatchPortName)
	}
	if spec.InstPrefetchLines > 0 {
		names = append(names, InstPrefetchPortName)
	}
	if spec.L1VControlPorts[0] != "" || spec.L1VControlPorts[1] != "" {
		names = append(names, "L1VControl[0]")
	}
	for _, name := range names {
		comp.BindPort(name, twowaybuffered.MakeBuilder().WithSimulation(simulation).
			WithSpec(twowaybuffered.Spec{IncomingCapacity: 4, OutgoingCapacity: 4}).Build())
	}
	if spec.CoherentScalar != "" {
		direct.NewConnection("Coherent", simulation, spec.Freq).BindPort(comp.Ports.CoherentScalar[0])
	}
	if spec.L1VControlPorts[0] != "" || spec.L1VControlPorts[1] != "" {
		direct.NewConnection("L1VControl", simulation, spec.Freq).BindPort(comp.Ports.L1VControl[0])
	}
	simulation.Initialize()
	return MiddlewareOf(comp), simulation
}

func checkpointGroup(c *ComputeUnit) *WorkGroup {
	grid := kernels.NewGridBuilder(c.comp)
	grid.SetKernel(kernels.KernelLaunchInfo{
		CodeObject: &insts.KernelCodeObject{KernelCodeObjectMeta: &insts.KernelCodeObjectMeta{}},
		Packet: &kernels.HsaKernelDispatchPacket{
			GridSizeX: 64, GridSizeY: 1, GridSizeZ: 1, WorkgroupSizeX: 64, WorkgroupSizeY: 1, WorkgroupSizeZ: 1,
		},
	})
	return c.wrapWG(grid.NextWG(), messaging.Msg{ID: c.comp.NewID(), Payload: protocol.MapWGReq{}})
}

func checkpointInstruction(t *testing.T, c *ComputeUnit) *testInstruction {
	t.Helper()
	raw := []byte{0, 0, 0x80, 0xbf} // s_nop 0
	decoded, err := c.Decoder.Decode(raw)
	if err != nil {
		t.Fatal(err)
	}
	i := newTestInstruction(c.comp.NewID(), decoded)
	i.Raw = raw
	return i
}

func TestCheckpointRegistersAndSIMDResumeFromCanonicalState(t *testing.T) {
	original := checkpointCU(t)
	wg := checkpointGroup(original)
	wf := wg.waves()[0]
	wf.setTestInst(checkpointInstruction(t, original))
	wf.execution().InstBuffer = make([]byte, 64)
	wf.execution().State = wavefront.WfRunning
	wf.execution().InFlightInsts = 1
	original.comp.State.InstTasks[wf.execution().InstID] = 0
	original.comp.State.SIMDs[0] = SIMDState{Exec: handleOf(wf), Cycles: 2}
	original.comp.State.SRegisters[8] = 37
	original.comp.State.VRegisters[0][12] = 41
	var archive bytes.Buffer
	if err := original.comp.SaveCheckpoint(&archive); err != nil {
		t.Fatal(err)
	}
	restored := checkpointCU(t)
	scalar, vector := restored.SRegFile, restored.VRegFile[0]
	if err := restored.comp.LoadCheckpoint(&archive); err != nil {
		t.Fatal(err)
	}
	// Previously acquired register wrappers must resolve the replaced State
	// before any MiddlewareOf call or simulated event.
	data := make([]byte, 4)
	scalar.Read(RegisterAccess{Reg: insts.SReg(2), Data: data})
	if data[0] != 37 {
		t.Fatalf("stale scalar storage: %v", data)
	}
	vector.Read(RegisterAccess{Reg: insts.VReg(3), Data: data})
	if data[0] != 41 {
		t.Fatalf("stale vector storage: %v", data)
	}
	unit := restored.SIMDUnit[0].(*SIMDUnit)
	unit.alu = &mockALU{}
	unit.Run()
	if restored.comp.State.SIMDs[0].Cycles != 1 {
		t.Fatal("SIMD did not resume its saved cycle")
	}
	unit.Run()
	view := restored.wave(handleOf(wf))
	if view.PC() != 4 || view.execution().State != wavefront.WfReady || restored.comp.State.SIMDs[0].Exec != 0 {
		t.Fatal("SIMD completion did not update canonical wave")
	}
	if restored.comp.State.Waves[slotIndex(wg.state().Waves[0])].Execution.PC != 4 {
		t.Fatal("wave view is a shadow copy")
	}
}

func TestInstructionRegistryBoundedWithinLongLivedGroup(t *testing.T) {
	c := checkpointCU(t)
	wf := checkpointGroup(c).waves()[0]
	for i := 0; i < 2000; i++ {
		next := checkpointInstruction(t, c)
		wf.setTestNextInst(next)
		wf.SetInstID(wf.execution().ToIssueID)
		wf.setTestNextInst(nil)
		if len(c.comp.State.Instructions) != 1 {
			t.Fatalf("instruction registry grows at iteration %d", i)
		}
	}
}

func TestCheckpointRetainsDifferentMemoryDestinations(t *testing.T) {
	c := checkpointCU(t)
	var archive bytes.Buffer
	if err := c.comp.SaveCheckpoint(&archive); err != nil {
		t.Fatal(err)
	}
	c.comp.Spec.InstMem = "DifferentROB.Top"
	if err := c.comp.LoadCheckpoint(&archive); err != nil {
		t.Fatal(err)
	}
	if c.comp.Spec.InstMem != "DifferentROB.Top" {
		t.Fatal("restore replaced configured destination")
	}
}

func TestCheckpointScoreboardAndPipelinedSIMDIdentity(t *testing.T) {
	spec := DefaultSpec()
	spec.RegisterScoreboard = true
	original := checkpointCU(t, spec)
	wf := checkpointGroup(original).waves()[0]
	wf.setTestInst(checkpointInstruction(t, original))
	wf.execution().InstBuffer = make([]byte, 64)
	wf.execution().State = wavefront.WfRunning
	wf.execution().InFlightInsts = 1
	markRegBusy(wf.scoreboard(), vReg(7), 9)
	original.comp.State.InstTasks[wf.execution().InstID] = 0
	original.comp.State.SIMDs[0].Slots = []SIMDSlotState{
		{WF: handleOf(wf), Cycles: 2, Inst: wf.execution().InstID},
	}
	var archive bytes.Buffer
	if err := original.comp.SaveCheckpoint(&archive); err != nil {
		t.Fatal(err)
	}
	restored := checkpointCU(t, spec)
	if err := restored.comp.LoadCheckpoint(&archive); err != nil {
		t.Fatal(err)
	}
	restored = MiddlewareOf(restored.comp)
	view := restored.wave(handleOf(wf))
	canonical := restored.comp.State.Groups[wf.group().slot]
	if view.scoreboard() != &restored.comp.State.Waves[slotIndex(canonical.Waves[0])].Scoreboard {
		t.Fatal("scoreboard is not canonical")
	}
	if view.scoreboard().VGPRBusyUntil[7] != 9 || view.scoreboard().MaxBusy != 9 {
		t.Fatal("scoreboard progress was lost")
	}
	unit := restored.SIMDUnit[0].(*SIMDUnit)
	unit.alu = &mockALU{}
	unit.Run()
	if restored.comp.State.SIMDs[0].Slots[0].Cycles != 1 {
		t.Fatal("pipeline slot latency lost")
	}
	unit.Run()
	if len(restored.comp.State.SIMDs[0].Slots) != 0 || view.PC() != 4 {
		t.Fatal("pipeline slot did not complete")
	}
}

func TestCheckpointKeepsOverlappedSIMDSlot(t *testing.T) {
	spec := DefaultSpec()
	spec.RegisterScoreboard = true
	spec.VALUIssueOverlap = true
	original := checkpointCU(t, spec)
	wf := checkpointGroup(original).waves()[0]

	// The VALU instruction is in its last execute cycle: its wavefront was
	// released and has already issued the next instruction.
	executing := checkpointInstruction(t, original)
	wf.setTestInst(executing)
	original.beginInstruction(wf, executing.ID)
	next := checkpointInstruction(t, original)
	wf.setTestInst(next)
	original.beginInstruction(wf, next.ID)
	wf.execution().State = wavefront.WfRunning
	original.comp.State.BranchTaken = true
	original.comp.State.SIMDs[0].Slots = []SIMDSlotState{
		{WF: handleOf(wf), Cycles: 1, Inst: executing.ID, Released: true},
	}

	restored := roundTripCUState(t, original)

	view := restored.wave(handleOf(wf))
	if !restored.comp.State.BranchTaken {
		t.Fatal("branch outcome was lost")
	}
	slot := restored.comp.State.SIMDs[0].Slots[0]
	if slot.Inst != executing.ID || !slot.Released {
		t.Fatalf("overlapped slot was restored as %+v", slot)
	}

	alu := &mockALU{}
	unit := restored.SIMDUnit[0].(*SIMDUnit)
	unit.alu = alu
	unit.Run()
	if len(restored.comp.State.SIMDs[0].Slots) != 0 {
		t.Fatal("overlapped slot did not complete")
	}
	if alu.wfExecuted != nil || view.PC() != 0 {
		t.Fatal("a released instruction executed again")
	}
	if view.execution().InstID != next.ID || view.execution().InFlightInsts != 1 {
		t.Fatal("completing the overlapped instruction disturbed the next one")
	}
	if _, pending := restored.comp.State.Instructions[executing.ID]; pending {
		t.Fatal("the completed instruction is still registered")
	}
}

func TestCompletedGroupRetiresAfterFetchAheadResponse(t *testing.T) {
	c := checkpointCU(t)
	wg := checkpointGroup(c)
	wf := wg.waves()[0]
	wf.setTestInst(checkpointInstruction(t, c))
	c.WfPools[0].AddWf(wf)
	req := messaging.Msg{ID: c.comp.NewID(), Payload: memprotocol.ReadReq{AccessByteSize: 4}}
	c.comp.State.InstFetch = []FetchState{{Req: req, WF: handleOf(wf)}}
	wf.execution().State = wavefront.WfDraining
	wf.execution().IsFetching = true
	port := newFakePort("CU.ACE")
	c.ToACE = port
	c.retireGroups()
	if c.wave(handleOf(wf)).state() != wf.state() || liveTestGroups(&c.comp.State) != 1 {
		t.Fatal("fetch-ahead wave retired early")
	}
	if len(port.sent) != 0 || c.WfPools[0].Availability() != c.comp.Spec.WfPoolSize-1 {
		t.Fatal("CP resources released before late fetch")
	}
	c.handleFetchReturn(messaging.Msg{RspTo: req.ID, Payload: memprotocol.DataReadyRsp{Data: []byte{0, 0, 0, 0}}})
	c.retireGroups()
	if liveTestGroups(&c.comp.State) != 0 || liveTestWaves(&c.comp.State) != 0 || len(c.comp.State.Instructions) != 0 {
		t.Fatal("completed graph was retained")
	}
}

func TestBlockRepliesAreOrderedPerWaveAndEpoch(t *testing.T) {
	spec := DefaultSpec()
	spec.InstBlockByteSize = 4
	c := checkpointCU(t, spec)
	first := checkpointGroup(c).waves()[0]
	other := checkpointGroup(c).waves()[0]
	send := func(w *Wavefront, address uint64) uint64 {
		req := messaging.Msg{ID: c.comp.NewID(), Payload: memprotocol.ReadReq{Address: address, AccessByteSize: 4}}
		c.comp.State.InstFetch = append(c.comp.State.InstFetch, FetchState{
			Req: req, WF: w.handle, Address: address, Epoch: w.execution().FetchEpoch})
		c.startRequest(req, 0)
		w.execution().IsFetching = true
		return req.ID
	}
	reply := func(id uint64, data byte) {
		c.instMemPort().Deliver(messaging.Msg{ID: c.comp.NewID(), RspTo: id,
			Payload: memprotocol.DataReadyRsp{Data: []byte{data, 0, 0, 0}}})
		if !c.processInputFromInstMem() {
			t.Fatalf("missing fetch %d", id)
		}
	}
	front, second := send(first, 0), send(first, 4)
	reply(second, 2)
	reply(send(other, 0), 3)
	if len(first.execution().InstBuffer) != 0 || !bytes.Equal(other.execution().InstBuffer, []byte{3, 0, 0, 0}) {
		t.Fatal("unrelated wave blocked or younger block retired too soon")
	}
	c = roundTripCUState(t, c)
	first = c.wave(first.handle)
	reply(front, 1)
	if !bytes.Equal(first.execution().InstBuffer, []byte{1, 0, 0, 0, 2, 0, 0, 0}) {
		t.Fatal("checkpoint lost reordered bytes")
	}
	stale := send(first, 8)
	first.SetPC(32)
	c.redirectFetch(first)
	reply(send(first, 32), 4)
	if !bytes.Equal(first.execution().InstBuffer, []byte{4, 0, 0, 0}) || !first.execution().IsFetching {
		t.Fatal("redirect waited for obsolete fetch or released the old wave")
	}
	first.execution().State = wavefront.WfDraining
	reply(stale, 5)
	if !bytes.Equal(first.execution().InstBuffer, []byte{4, 0, 0, 0}) ||
		first.execution().State != wavefront.WfCompleted || first.execution().IsFetching ||
		len(c.comp.State.InstFetch) != 0 || len(c.comp.State.RequestTasks) != 0 {
		t.Fatal("bad stale reply or leaked fetch")
	}
}

func TestCheckpointKeepsBlockFetchState(t *testing.T) {
	spec := DefaultSpec()
	spec.RegisterScoreboard = true
	original := checkpointCU(t, spec)
	wf := checkpointGroup(original).waves()[0]
	wf.execution().IssuedEnd = 0x1028
	wf.execution().BlockFetchNotBefore = 12345
	wf.execution().PrefetchPC = 0x10c0
	wf.execution().SCCBranchNotBefore = 6789
	original.comp.State.InstFetch = append(original.comp.State.InstFetch, FetchState{
		Req: messaging.Msg{ID: 77, Payload: memprotocol.ReadReq{Address: 0x1080, AccessByteSize: 64}},
		WF:  handleOf(wf), Address: 0x1080, Epoch: 3, Prefetch: true})

	restored := roundTripCUState(t, original)

	view := restored.wave(handleOf(wf))
	if view.execution().IssuedEnd != 0x1028 || view.execution().BlockFetchNotBefore != 12345 ||
		view.execution().PrefetchPC != 0x10c0 {
		t.Fatalf("block fetch state was restored as %+v", *view.execution())
	}
	if view.execution().SCCBranchNotBefore != 6789 {
		t.Fatal("SCC branch wait was lost")
	}
	fetch := restored.comp.State.InstFetch[len(restored.comp.State.InstFetch)-1]
	if !fetch.Prefetch || fetch.Epoch != 3 || fetch.Address != 0x1080 {
		t.Fatalf("prefetch was restored as %+v", fetch)
	}
}

//nolint:funlen // Round-trips scheduler, LDS, and SIMD VGPR-port state together.
func TestCheckpointKeepsRDNA35LDSAndSchedulerState(t *testing.T) {
	spec := DefaultSpec()
	spec.ArchitectureType = arch.RDNA35
	spec.RegisterScoreboard = true
	spec.SIMDCount = 4
	spec.RDNA35VGPRReturnTailCycles = 18
	original := checkpointCU(t, spec)
	wf := checkpointGroup(original).waves()[0]
	wf.state().LDSReturnVisibleAt = 412
	wf.state().BranchResolveNotBefore = 9876
	wf.state().VA_VDSTNotBefore = 515
	wf.state().VM_VSRCNotBefore = 626
	wf.state().VMemToLDSNotBefore = 737
	wf.state().HasScoreboard = true
	wf.state().Scoreboard.SGPRSALUForwardUntil[1] = 4
	wf.state().Scoreboard.SGPRFromVALU[6] = true
	wf.state().Scoreboard.EXECVALUUntil = 7
	wf.state().Scoreboard.MaxBusy = 7
	wf.execution().RecentTransReadyCycles = [3]uint64{120, 110, 0}
	wf.execution().RecentTransIssueCount = 2
	wf.execution().HardwareWaveSlot = 5
	wf.execution().LaunchReadyAt = 888
	wf.execution().VGPRDeallocated = true

	original.comp.State.Scheduler.BarrierCtrlFreeUntil = 777
	original.comp.State.Scheduler.BarrierWindowCycle = []uint64{10, 0, 20, 0}
	original.comp.State.SIMDs[0].WMMAPipe = []WMMAPipeEntry{
		{WF: handleOf(wf), Start: 67, End: 100, Collision: true},
		{WF: handleOf(wf), Start: 100, End: 134, Collision: false},
	}
	original.comp.State.SIMDs[0].VALUCredits = []VALUCreditEntry{
		{WF: handleOf(wf), FreeCycle: 101},
		{WF: handleOf(wf), FreeCycle: 135},
	}
	original.comp.State.SIMDs[0].TransFIFO = []VALUFIFOEntry{
		{WF: handleOf(wf), Inst: 55, ExecCycle: 204, ReadyCycle: 211},
	}
	original.comp.State.SIMDs[0].VALUIssueFreeAt = 150
	original.comp.State.SIMDs[0].TransIssueFreeAt = 205
	original.comp.State.SIMDs[0].LastWMMAWF = handleOf(wf)
	original.comp.State.SIMDs[0].LastWMMADstReg = 40
	original.comp.State.SIMDs[0].LastWMMADstRegCount = 8
	original.comp.State.SIMDs[0].LastOpWasVALU = true

	lds := &original.comp.State.RDNA35LDS
	lds.CUReturnFree = [2]uint64{300, 310}
	lds.CULoadReturnEnd = [2]uint64{304, 318}
	lds.CUReturnPairPhases = [2]int{4, 0}
	lds.CULoadBusEnd = [2]uint64{123, 124}
	lds.CULoadUsedPhases = [2][2]int{{16, 8}, {0, 4}}
	lds.CULoadDonePhases = [2][2]int{{4, 0}, {0, 0}}
	lds.CULoadReleases[0][0] = []RDNA35LDSCreditRelease{{Cycle: 350, Phases: 8}}
	lds.Ports[0][0].NextCU = 1
	lds.Ports[0][0].CUQueue[0] = []RDNA35LDSTask{
		{Slot: 0, SIMD: 0, Inst: 99, Rounds: 4, ReadyAt: 220, FirstPhase: true, CmdPhases: 4},
	}

	restored := roundTripCUState(t, original)
	view := restored.wave(handleOf(wf))
	if view.state().LDSReturnVisibleAt != 412 ||
		view.state().BranchResolveNotBefore != 9876 ||
		view.state().VA_VDSTNotBefore != 515 ||
		view.state().VM_VSRCNotBefore != 626 ||
		view.state().VMemToLDSNotBefore != 737 ||
		view.state().Scoreboard.SGPRSALUForwardUntil[1] != 4 ||
		!view.state().Scoreboard.SGPRFromVALU[6] ||
		view.state().Scoreboard.EXECVALUUntil != 7 ||
		view.execution().RecentTransIssueCount != 2 ||
		view.execution().RecentTransReadyCycles[0] != 120 ||
		view.execution().HardwareWaveSlot != 5 ||
		view.execution().LaunchReadyAt != 888 ||
		!view.execution().VGPRDeallocated {
		t.Fatalf("wave RDNA35 state lost across checkpoint: %+v exec=%+v", *view.state(), *view.execution())
	}
	if restored.comp.State.Scheduler.BarrierCtrlFreeUntil != 777 ||
		len(restored.comp.State.Scheduler.BarrierWindowCycle) != 4 ||
		restored.comp.State.Scheduler.BarrierWindowCycle[2] != 20 {
		t.Fatalf("scheduler barrier state lost: %+v", restored.comp.State.Scheduler)
	}
	assertRestoredRDNA35SIMDWMMACredits(t, restored.comp.State.SIMDs[0], handleOf(wf))
	rlds := &restored.comp.State.RDNA35LDS
	if rlds.CUReturnFree != [2]uint64{300, 310} ||
		rlds.CULoadReturnEnd != [2]uint64{304, 318} ||
		rlds.CUReturnPairPhases != [2]int{4, 0} ||
		rlds.CULoadBusEnd != [2]uint64{123, 124} ||
		rlds.CULoadUsedPhases != [2][2]int{{16, 8}, {0, 4}} ||
		rlds.CULoadDonePhases != [2][2]int{{4, 0}, {0, 0}} ||
		len(rlds.CULoadReleases[0][0]) != 1 ||
		rlds.CULoadReleases[0][0][0].Cycle != 350 ||
		rlds.Ports[0][0].NextCU != 1 ||
		len(rlds.Ports[0][0].CUQueue[0]) != 1 ||
		rlds.Ports[0][0].CUQueue[0][0].ReadyAt != 220 {
		t.Fatalf("RDNA35LDS state lost across checkpoint: %+v", *rlds)
	}
}

func assertRestoredRDNA35SIMDWMMACredits(t *testing.T, rsimd SIMDState, wf waveHandle) {
	t.Helper()
	if len(rsimd.WMMAPipe) != 2 || rsimd.WMMAPipe[0].Start != 67 ||
		rsimd.WMMAPipe[0].End != 100 || !rsimd.WMMAPipe[0].Collision ||
		rsimd.WMMAPipe[1].Start != 100 || rsimd.WMMAPipe[1].End != 134 ||
		rsimd.WMMAPipe[1].Collision {
		t.Fatalf("SIMD WMMAPipe state lost across checkpoint: %+v", rsimd.WMMAPipe)
	}
	if len(rsimd.VALUCredits) != 2 || rsimd.VALUCredits[0].FreeCycle != 101 ||
		rsimd.VALUCredits[1].FreeCycle != 135 ||
		len(rsimd.TransFIFO) != 1 || rsimd.TransFIFO[0].ReadyCycle != 211 ||
		rsimd.VALUIssueFreeAt != 150 || rsimd.TransIssueFreeAt != 205 ||
		rsimd.LastWMMAWF != wf || rsimd.LastWMMADstReg != 40 ||
		rsimd.LastWMMADstRegCount != 8 || !rsimd.LastOpWasVALU {
		t.Fatalf("SIMD credit/WMMA/TRANS32 state lost across checkpoint: %+v", rsimd)
	}
}

func TestCheckpointKeepsRDNA35VMemAndVCCState(t *testing.T) {
	spec := SpecForArchitecture(arch.RDNA35)
	spec.VMemStoreAckLatency = 175
	original := checkpointCU(t, spec)
	wf := checkpointGroup(original).waves()[0]
	wf.state().HasScoreboard = true
	wf.state().Scoreboard.SetVCCBusy(17)

	vu := &original.comp.State.VectorUnit
	vu.RDNA35Waiting = []RDNA35VMemCmd{{WF: handleOf(wf), Inst: 41, BusCycles: 1, ReturnCycles: 4, ClauseCont: true}}
	vu.RDNA35SIMDFIFO = [][]RDNA35VMemCmd{
		{{WF: handleOf(wf), Inst: 42, BusCycles: 5, StoreBytes: 512, IsStore: true}}, nil, nil, nil,
	}
	vu.RDNA35BusActive[0] = RDNA35VMemBusActive{
		Active: true, AdmitCycle: 14, EndCycle: 15, Cmd: RDNA35VMemCmd{Inst: 43, BusCycles: 5},
	}
	vu.RDNA35TAQueue[1] = []RDNA35VMemCmd{{WF: handleOf(wf), Inst: 44, SIMD: 1, Partition: 1, ReturnCycles: 2}}
	vu.RDNA35TANextSIMD = [vmemIssuePartitions]int{1, 0}
	vu.RDNA35StoreBusFree = [vmemIssuePartitions]uint64{99, 0}
	vu.RDNA35InFlightLines = [vmemIssuePartitions]int{12, 4}
	vu.RDNA35StoreQueueB = [vmemIssuePartitions]int{1024, 0}
	vu.RDNA35Metrics = RDNA35VMemMetrics{80, 176, 80, 64, 256}
	original.comp.State.VMemReturnBusFree = []uint64{120, 128}
	original.comp.State.VMemReturnSeq = map[uint64]VMemReturnOrder{41: {Seq: 7, ReturnCycles: 4, LineCount: 4}}
	original.comp.State.VectorReturns = []VectorReturnState{
		{WF: handleOf(wf), Inst: 41, Seq: 7, ReturnCycles: 4, LineCount: 4, BusScheduled: true},
		{WF: handleOf(wf), Inst: 42, IsStore: true, At: 500},
	}

	restored := roundTripCUState(t, original)
	view := restored.wave(handleOf(wf))
	if !view.state().Scoreboard.VCCFromVALU || view.state().Scoreboard.VCCBusyUntil != 17 {
		t.Fatalf("VCCFromVALU scoreboard state lost: %+v", view.state().Scoreboard)
	}
	assertRestoredRDNA35VMemState(t, restored, vu.RDNA35Metrics)
}

func assertRestoredRDNA35VMemState(t *testing.T, restored *ComputeUnit, wantMetrics RDNA35VMemMetrics) {
	t.Helper()
	rvu := &restored.comp.State.VectorUnit
	if len(rvu.RDNA35Waiting) != 1 || rvu.RDNA35Waiting[0].Inst != 41 || !rvu.RDNA35Waiting[0].ClauseCont ||
		len(rvu.RDNA35SIMDFIFO) != 4 || len(rvu.RDNA35SIMDFIFO[0]) != 1 || !rvu.RDNA35SIMDFIFO[0][0].IsStore ||
		!rvu.RDNA35BusActive[0].Active || rvu.RDNA35BusActive[0].AdmitCycle != 14 || rvu.RDNA35BusActive[0].EndCycle != 15 ||
		len(rvu.RDNA35TAQueue[1]) != 1 || rvu.RDNA35TAQueue[1][0].Inst != 44 ||
		rvu.RDNA35TANextSIMD != [vmemIssuePartitions]int{1, 0} ||
		rvu.RDNA35StoreBusFree != [vmemIssuePartitions]uint64{99, 0} ||
		rvu.RDNA35InFlightLines != [vmemIssuePartitions]int{12, 4} ||
		rvu.RDNA35StoreQueueB != [vmemIssuePartitions]int{1024, 0} ||
		rvu.RDNA35Metrics != wantMetrics {
		t.Fatalf("RDNA35 VectorUnit state lost across checkpoint: %+v", *rvu)
	}
	if len(restored.comp.State.VMemReturnBusFree) != 2 ||
		restored.comp.State.VMemReturnBusFree[0] != 120 ||
		restored.comp.State.VMemReturnSeq[41].LineCount != 4 ||
		len(restored.comp.State.VectorReturns) != 2 ||
		!restored.comp.State.VectorReturns[0].BusScheduled ||
		!restored.comp.State.VectorReturns[1].IsStore {
		t.Fatalf("VMemReturn state lost across checkpoint: %+v %+v",
			restored.comp.State.VMemReturnBusFree, restored.comp.State.VectorReturns)
	}
}

func roundTripCUState(t *testing.T, original *ComputeUnit) *ComputeUnit {
	t.Helper()
	var archive bytes.Buffer
	if err := original.comp.SaveCheckpoint(&archive); err != nil {
		t.Fatal(err)
	}
	restored := checkpointCU(t, original.comp.Spec)
	if err := restored.comp.LoadCheckpoint(&archive); err != nil {
		t.Fatal(err)
	}
	return MiddlewareOf(restored.comp)
}

func TestSampledCompletionRetiresGroupWithoutAnotherTick(t *testing.T) {
	c := checkpointCU(t)
	wg := checkpointGroup(c)
	wf := wg.waves()[0]
	wf.execution().State = wavefront.WfSampledWaiting
	wf.setTestInst(checkpointInstruction(t, c))
	c.WfPools[0].AddWf(wf)
	c.comp.State.WFTimes[wf.UID] = 100
	c.comp.State.WFTasks[wf.UID] = 0
	c.comp.State.WGTasks[wg.state().Request.ID] = 0
	port := newFakePort("CU.Top")
	c.ToACE = port
	c.scheduleSampledCompletion(0, handleOf(wf))
	c.Tick()
	if len(port.sent) != 1 {
		t.Fatal("sampled completion response was not sent")
	}
	if liveTestGroups(&c.comp.State) != 0 || liveTestWaves(&c.comp.State) != 0 ||
		len(c.comp.State.Instructions) != 0 {
		t.Fatal("sampled completion retained its canonical execution graph")
	}
	if len(c.comp.State.WFTimes) != 0 || len(c.comp.State.WFTasks) != 0 || len(c.comp.State.WGTasks) != 0 {
		t.Fatal("sampled completion retained timing or task state")
	}
}

func TestWavefrontLookupUsesCurrentStateAfterLoad(t *testing.T) {
	original := checkpointCU(t)
	wf := checkpointGroup(original).waves()[0]
	var archive bytes.Buffer
	if err := original.comp.SaveCheckpoint(&archive); err != nil {
		t.Fatal(err)
	}
	restored := checkpointCU(t)
	if err := restored.comp.LoadCheckpoint(&archive); err != nil {
		t.Fatal(err)
	}
	// Lookup resolves current State; neither Tick nor MiddlewareOf runs after load.
	got := restored.wavefrontByID(wf.UID)
	if got == wf || got.state() != restored.findWavefront(wf.UID).state() ||
		got.state() != restored.wave(handleOf(wf)).state() {
		t.Fatal("wavefront lookup does not share the canonical restored view")
	}
	for _, id := range []uint64{0, ^uint64(0)} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("unknown wavefront %d did not panic", id)
				}
			}()
			restored.wavefrontByID(id)
		}()
	}
}
