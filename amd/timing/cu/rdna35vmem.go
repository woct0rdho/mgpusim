package cu

import (
	"math/bits"

	"github.com/sarchlab/akita/v5/mem/memprotocol"
	"github.com/sarchlab/akita/v5/sim/tasks"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

// Silicon-measured RDNA 3.5 (gfx1151) vector-memory hardware primitive
// parameters from vmem-burst-port-probe PMCs and ATT captures:
//   - rdna35MaxVMemCnt (63): per-wave 6-bit VMCNT/VSCNT hardware ceiling
//     (Stage-1 SQ_WAIT_ANY hold in nowait_mall_0x01 ATT at load #64).
//   - rdna35VMemSIMDFIFODepth (8): per-SIMD VMEM issue FIFO depth (st128 ATT
//     issues #1..#10 at dt=1 while 2 drain at 5 cy each, then stalls #11 by 5 cy).
//   - rdna35VMemTAQueueDepth (48): per-CU TA command queue entries feeding L0V.
//   - rdna35VMemStoreQueueBytes (8192): per-CU 8 KiB TA/TCP store data buffer
//     (16 st128 stores; triggers SQ_WAIT_INST_VMEM on iter 2 of st128_nowait).
//   - rdna35VMemL0VInFlightLines (320): per-CU L0V/TCP in-flight cache-line
//     slots (256 resident 128 B lines + 64 MSHR/miss-buffer slots per CU).
//   - rdna35VMemStoreCyclesPerSector (2): per-CU TCP-to-GL2 store transfer
//     cadence: one 64 B half-line sector every 2 SCLK cycles (32 B/cy at 64 B
//     sector granularity; verified on gfx1151 across contig_4L=16 cy,
//     full64_8L=16 cy, part32_16L=32 cy, stride128_32L=64 cy, st64=8 cy, st32=4 cy).
const (
	rdna35MaxVMemCnt               = 63
	rdna35VMemSIMDFIFODepth        = 8
	rdna35VMemTAQueueDepth         = 48
	rdna35VMemStoreQueueBytes      = 8192
	rdna35VMemL0VInFlightLines     = 320
	rdna35VMemStoreBytesPerCycle   = 32
	rdna35VMemStoreSectorBytes     = 64
	rdna35VMemStoreCyclesPerSector = 2
)

// RDNA35VMemMetrics mirrors hardware VMEM front-end, TA, and return-bus
// counters used by the vmem-burst-port-probe comparator. Values are cumulative
// per logical WGP (two physical CUs).
type RDNA35VMemMetrics struct {
	BusActiveCycles uint64
	BusStallCycles  uint64
	TAFlatCycles    uint64
	ReturnBusCycles uint64
	StoreBusCycles  uint64
}

// RDNA35VMemCmd is one issued RDNA 3.5 vector-memory instruction snapshotted
// at issue time while traversing the per-SIMD issue FIFO and per-CU TA queue.
type RDNA35VMemCmd struct {
	WF           waveHandle
	Inst         uint64
	SIMD         int
	Partition    int
	IsStore      bool
	ClauseCont   bool
	IssueCycle   uint64
	BusCycles    uint64
	ReturnCycles uint64
	StoreCycles  uint64
	StoreBytes   int
	SrcVGPRMask  [4]uint64
	Transactions []VectorAccessState
}

// RDNA35VMemBusActive tracks one command currently transferring across a
// physical CU's SQ-to-TA command/data bus before releasing its SIMD FIFO slot.
type RDNA35VMemBusActive struct {
	Active     bool
	SIMD       int
	AdmitCycle uint64
	EndCycle   uint64
	Admitted   bool
	Cmd        RDNA35VMemCmd
}

func (u *VectorMemoryUnit) isRDNA35() bool {
	return u.cu != nil && u.cu.comp != nil &&
		u.cu.comp.Spec.ArchitectureType == arch.RDNA35
}

func (u *VectorMemoryUnit) ensureRDNA35State() {
	s := u.state()
	simdCount := max(1, u.cu.comp.Spec.SIMDCount)
	if len(s.RDNA35SIMDFIFO) < simdCount {
		next := make([][]RDNA35VMemCmd, simdCount)
		copy(next, s.RDNA35SIMDFIFO)
		s.RDNA35SIMDFIFO = next
	}
}

// CanAcceptWaveFor reports whether the wave's per-SIMD VMEM issue FIFO has
// room for another instruction on RDNA 3.5.
func (u *VectorMemoryUnit) CanAcceptWaveFor(wave *Wavefront) bool {
	if !u.isRDNA35() {
		return u.CanAcceptWave()
	}
	if wave == nil {
		return true
	}
	if next := wave.NextInst(); next != nil &&
		next.FormatType == insts.FLAT && next.Segment == 1 &&
		wave.execution().ScratchBase == 0 {
		return true
	}
	return u.rdna35SIMDFIFOUsed(wave.execution().SIMDID) < rdna35VMemSIMDFIFODepth
}

func (u *VectorMemoryUnit) rdna35SIMDFIFOUsed(simd int) int {
	s := u.state()
	used := 0
	if simd >= 0 && simd < len(s.RDNA35SIMDFIFO) {
		used += len(s.RDNA35SIMDFIFO[simd])
	}
	for i := range s.RDNA35Waiting {
		if s.RDNA35Waiting[i].SIMD == simd {
			used++
		}
	}
	p := u.cu.vectorIssuePartition(simd)
	if p >= 0 && p < vmemIssuePartitions &&
		s.RDNA35BusActive[p].Active && s.RDNA35BusActive[p].SIMD == simd {
		used++
	}
	return used
}

// waveHasPendingBus reports whether wf still has a vector-memory command in
// the per-SIMD issue FIFO or actively traversing the per-CU SQ->TA operand bus.
func (u *VectorMemoryUnit) waveHasPendingBus(wf waveHandle, simd int) bool {
	if !u.isRDNA35() {
		return false
	}
	s := u.state()
	for i := range s.RDNA35Waiting {
		if s.RDNA35Waiting[i].WF == wf {
			return true
		}
	}
	if simd >= 0 && simd < len(s.RDNA35SIMDFIFO) {
		for i := range s.RDNA35SIMDFIFO[simd] {
			if s.RDNA35SIMDFIFO[simd][i].WF == wf {
				return true
			}
		}
	}
	p := u.cu.vectorIssuePartition(simd)
	if p >= 0 && p < vmemIssuePartitions &&
		s.RDNA35BusActive[p].Active && s.RDNA35BusActive[p].Cmd.WF == wf {
		return true
	}
	return false
}

func setVGPRMask(mask *[4]uint64, op *insts.Operand) {
	if op == nil || op.OperandType != insts.RegOperand || op.Register == nil || !op.Register.IsVReg() {
		return
	}
	base := op.Register.RegIndex()
	count := max(1, op.RegCount)
	for i := 0; i < count; i++ {
		idx := base + i
		if idx >= 0 && idx < 256 {
			mask[idx/64] |= 1 << uint(idx%64)
		}
	}
}

func vmemCmdSrcVGPRMask(inst *insts.Inst, isStore bool) [4]uint64 {
	var mask [4]uint64
	if inst == nil {
		return mask
	}
	setVGPRMask(&mask, inst.Addr)
	if isStore {
		setVGPRMask(&mask, inst.Data)
	}
	return mask
}

func operandOverlapsVGPRMask(op *insts.Operand, mask [4]uint64) bool {
	if op == nil || op.OperandType != insts.RegOperand || op.Register == nil || !op.Register.IsVReg() {
		return false
	}
	base := op.Register.RegIndex()
	count := max(1, op.RegCount)
	for i := 0; i < count; i++ {
		idx := base + i
		if idx >= 0 && idx < 256 && (mask[idx/64]&(1<<uint(idx%64))) != 0 {
			return true
		}
	}
	return false
}

func instWritesVGPRMask(inst *insts.Inst, mask [4]uint64) bool {
	if inst == nil || (mask[0]|mask[1]|mask[2]|mask[3]) == 0 {
		return false
	}
	return operandOverlapsVGPRMask(inst.Dst, mask) ||
		operandOverlapsVGPRMask(inst.VOPDDstX, mask) ||
		operandOverlapsVGPRMask(inst.VOPDDstY, mask)
}

// waveHasPendingBusWAR reports whether next writes a VGPR still unread by a
// pending vector-memory command of wf in the per-SIMD FIFO or on the SQ->TA bus
// (VM_VSRC write-after-read hazard).
func (u *VectorMemoryUnit) waveHasPendingBusWAR(
	wf waveHandle, simd int, next *insts.Inst,
) bool {
	if !u.isRDNA35() || next == nil {
		return false
	}
	s := u.state()
	for i := range s.RDNA35Waiting {
		if s.RDNA35Waiting[i].WF == wf &&
			instWritesVGPRMask(next, s.RDNA35Waiting[i].SrcVGPRMask) {
			return true
		}
	}
	if simd >= 0 && simd < len(s.RDNA35SIMDFIFO) {
		for i := range s.RDNA35SIMDFIFO[simd] {
			if s.RDNA35SIMDFIFO[simd][i].WF == wf &&
				instWritesVGPRMask(next, s.RDNA35SIMDFIFO[simd][i].SrcVGPRMask) {
				return true
			}
		}
	}
	p := u.cu.vectorIssuePartition(simd)
	if p >= 0 && p < vmemIssuePartitions &&
		s.RDNA35BusActive[p].Active && s.RDNA35BusActive[p].Cmd.WF == wf &&
		instWritesVGPRMask(next, s.RDNA35BusActive[p].Cmd.SrcVGPRMask) {
		return true
	}
	return false
}

// rdna35VMemBusBusy reports whether CU cu's shared SQ->TA/LDS operand bus is
// currently occupied by a vector-memory transfer at nowCycle.
func (cu *ComputeUnit) rdna35VMemBusBusy(cuIdx int, nowCycle uint64) bool {
	if cuIdx < 0 || cuIdx >= vmemIssuePartitions {
		return false
	}
	bus := &cu.comp.State.VectorUnit.RDNA35BusActive[cuIdx]
	return bus.Active && (!bus.Admitted || nowCycle < bus.EndCycle)
}

// rdna35LDSBusBusy reports whether CU cu's shared SQ->TA/LDS operand bus is
// currently occupied by an LDS load or store transfer at nowCycle.
func (cu *ComputeUnit) rdna35LDSBusBusy(cuIdx int, nowCycle uint64) bool {
	if cuIdx < 0 || cuIdx >= 2 {
		return false
	}
	lds := &cu.comp.State.RDNA35LDS
	return lds.CUStoreActive[cuIdx] || nowCycle < lds.CULoadBusEnd[cuIdx]
}

// waveVMEMFIFOReady returns the earliest cycle at which all prior vector-memory
// instructions of wf have drained out of the per-SIMD VMEM issue FIFO onto the
// SQ->TA bus (mirroring waveVALUFIFOReady and waveSALUFIFOReady for s_getreg_b32).
func (u *VectorMemoryUnit) waveVMEMFIFOReady(
	wf waveHandle, simd int, nowCycle uint64,
) uint64 {
	if !u.isRDNA35() {
		return nowCycle
	}
	s := u.state()
	ready := nowCycle
	for i := range s.RDNA35Waiting {
		if s.RDNA35Waiting[i].WF == wf {
			cand := nowCycle + 1 + s.RDNA35Waiting[i].BusCycles
			if cand > ready {
				ready = cand
			}
		}
	}
	if simd >= 0 && simd < len(s.RDNA35SIMDFIFO) {
		for i := range s.RDNA35SIMDFIFO[simd] {
			if s.RDNA35SIMDFIFO[simd][i].WF == wf {
				cand := nowCycle + s.RDNA35SIMDFIFO[simd][i].BusCycles
				if cand > ready {
					ready = cand
				}
			}
		}
	}
	p := u.cu.vectorIssuePartition(simd)
	if p >= 0 && p < vmemIssuePartitions &&
		s.RDNA35BusActive[p].Active && s.RDNA35BusActive[p].Cmd.WF == wf &&
		s.RDNA35BusActive[p].EndCycle > ready {
		ready = s.RDNA35BusActive[p].EndCycle
	}
	return ready
}

func (cu *ComputeUnit) vmemCanAcceptWaveFor(wf *Wavefront, next *insts.Inst) bool {
	if next != nil && next.FormatType == insts.FLAT && next.Segment == 1 &&
		(wf == nil || wf.execution().ScratchBase == 0) {
		return true
	}
	if u, ok := cu.VectorMemUnit.(*VectorMemoryUnit); ok {
		return u.CanAcceptWaveFor(wf)
	}
	return true
}

func (cu *ComputeUnit) vmemBlockedByCntLimit(wf *Wavefront, next *insts.Inst) bool {
	if cu.comp.Spec.ArchitectureType != arch.RDNA35 ||
		next == nil || next.ExeUnit != insts.ExeUnitVMem {
		return false
	}
	if next.FormatType == insts.FLAT && next.Segment == 1 && wf.execution().ScratchBase == 0 {
		return false
	}
	exec := wf.execution()
	if isFLATStore(next) || (next.FormatType == insts.MUBUF && next.Data != nil) {
		return exec.OutstandingVectorMemStore >= rdna35MaxVMemCnt ||
			exec.OutstandingVectorMemAccess >= rdna35MaxVMemCnt
	}
	return exec.OutstandingVectorMemAccess >= rdna35MaxVMemCnt
}

func rdna35VMemDwords(inst *insts.Inst) int {
	if inst == nil {
		return 1
	}
	if inst.FormatType == insts.FLAT {
		switch inst.Opcode {
		case 21, 27:
			return 2
		case 22, 28:
			return 3
		case 23, 29:
			return 4
		default:
			return 1
		}
	}
	if inst.FormatType == insts.MUBUF {
		if inst.Data != nil && inst.Data.RegCount > 0 {
			return inst.Data.RegCount
		}
		if inst.Dst != nil && inst.Dst.RegCount > 0 {
			return inst.Dst.RegCount
		}
	}
	return 1
}

func rdna35VMemStoreByteSize(inst *insts.Inst) int {
	if inst == nil {
		return 4
	}
	if inst.FormatType == insts.FLAT {
		switch inst.Opcode {
		case 24, 36:
			return 1
		case 25, 37:
			return 2
		case 26:
			return 4
		case 27:
			return 8
		case 28:
			return 12
		case 29:
			return 16
		}
	}
	return rdna35VMemDwords(inst) * 4
}

func rdna35VMemIsStore(inst *insts.Inst) bool {
	if inst == nil {
		return false
	}
	if inst.FormatType == insts.MUBUF {
		return inst.Data != nil
	}
	return isFLATStore(inst)
}

func rdna35VMemBusSendCycles(inst *insts.Inst) uint64 {
	addrCycles := uint64(1)
	if inst != nil && inst.FormatType == insts.FLAT {
		if inst.Segment == 1 {
			// RDNA 3.5 SVE=0 scratch instructions carry no VGPR address beats
			// on the SQ->TA operand bus (measured SQ_VMEM_BUS_ACTIVE = 0 for
			// scratch_load_b32/b128, 1 for scratch_store_b32, 4 for b128).
			if !inst.ScratchVGPREnabled {
				addrCycles = 0
			}
		} else if inst.Addr != nil && inst.Addr.RegCount >= 2 {
			// 64-bit VGPR-pair address takes 2 SQ->TA address beats (ATT dur=2 on
			// global_load_b128 v[5:8], v[5:6], off vs dur=1 for SAddr + 32-bit vaddr).
			addrCycles = 2
		}
	}
	if !rdna35VMemIsStore(inst) {
		return addrCycles
	}
	return addrCycles + uint64(rdna35VMemDwords(inst))
}

func (u *VectorMemoryUnit) rdna35BuildAccesses(
	wave *Wavefront, inst *insts.Inst, isStore bool, partition int,
	transactions []VectorMemAccessInfo,
) []VectorAccessState {
	nonTemporal := !isStore && inst != nil &&
		(inst.DeviceLevelCoherent || inst.NonTemporal)
	modules := u.vectorMemModules(partition)
	if !isStore && inst != nil && inst.GlobalLevelCoherent {
		if nonTemporal {
			if glcnt := u.vectorMemGLCNTModules(partition); len(glcnt.Destinations) > 0 {
				modules = glcnt
			} else if glc := u.vectorMemGLCModules(partition); len(glc.Destinations) > 0 {
				modules = glc
			}
		} else if glc := u.vectorMemGLCModules(partition); len(glc.Destinations) > 0 {
			modules = glc
		}
	}
	useL1TagTiming := !isStore && u.cu.comp.Spec.DwordCoalescingAtL1 && inst.Opcode == 20
	accesses := make([]VectorAccessState, 0, len(transactions))
	for _, t := range transactions {
		if isStore {
			payload := t.Write.Payload.(memprotocol.WriteReq)
			t.Write.Dst = modules.Find(payload.Address)
			t.Write.Src = u.cu.vectorMemPort(partition).AsRemote()
			payload.PID = wave.PID()
			t.Write.Payload = payload
		} else {
			payload := t.Read.Payload.(memprotocol.ReadReq)
			t.Read.Dst = modules.Find(payload.Address)
			t.Read.Src = u.cu.vectorMemPort(partition).AsRemote()
			payload.PID = wave.PID()
			payload.NonTemporal = nonTemporal
			t.Read.Payload = payload
		}
		access := u.cu.vectorState(t)
		if !isStore && inst.BufferLDS {
			access.LDSBase = wave.execution().M0
		}
		access.L1TagTiming = useL1TagTiming
		access.Partition = partition
		accesses = append(accesses, access)
	}
	return accesses
}

func rdna35AccessStoreSectors(access VectorAccessState) int {
	w, ok := access.Write.Payload.(memprotocol.WriteReq)
	if !ok {
		return 1
	}
	if w.DirtyMask == nil {
		return max(1, (len(w.Data)+rdna35VMemStoreSectorBytes-1)/rdna35VMemStoreSectorBytes)
	}
	var lo, hi bool
	for i, dirty := range w.DirtyMask {
		if !dirty {
			continue
		}
		if i < rdna35VMemStoreSectorBytes {
			lo = true
		} else {
			hi = true
		}
	}
	sectors := 0
	if lo {
		sectors++
	}
	if hi {
		sectors++
	}
	return max(1, sectors)
}

func rdna35AnnotateStoreAccesses(
	wave *Wavefront, inst *insts.Inst, accesses []VectorAccessState,
) (int, uint64) {
	laneBytes := rdna35VMemStoreByteSize(inst)
	activeLanes := bits.OnesCount64(wave.EXEC())
	if activeLanes == 0 {
		activeLanes = wave.LaneCount()
	}
	totalDataBytes := activeLanes * laneBytes
	totalSectors := 0
	for i := range accesses {
		sectors := rdna35AccessStoreSectors(accesses[i])
		accesses[i].StoreCycles = uint64(sectors * rdna35VMemStoreCyclesPerSector)
		totalSectors += sectors
	}
	if totalSectors == 0 {
		return totalDataBytes, uint64(max(1, (totalDataBytes+rdna35VMemStoreBytesPerCycle-1)/rdna35VMemStoreBytesPerCycle))
	}
	// Distribute the store's TA/TCP store-buffer byte occupancy across its
	// coalesced transactions so RDNA35StoreQueueB returns to zero exactly when
	// all transactions complete at GL2.
	remBytes := totalDataBytes
	remSectors := totalSectors
	for i := range accesses {
		sectors := int(accesses[i].StoreCycles / rdna35VMemStoreCyclesPerSector)
		share := remBytes
		if remSectors > sectors {
			share = (remBytes * sectors) / remSectors
		}
		accesses[i].StoreBytes = share
		remBytes -= share
		remSectors -= sectors
	}
	return totalDataBytes, uint64(totalSectors * rdna35VMemStoreCyclesPerSector)
}

func (u *VectorMemoryUnit) rdna35AcceptWave(wave *Wavefront) {
	u.ensureRDNA35State()
	inst := wave.Inst()
	if inst.FormatType == insts.FLAT &&
		((inst.Segment == 1 && wave.execution().ScratchBase == 0) || u.cu.orderedGlobal(wave)) {
		u.state().InstructionsPipeline.Push(vectorMemInst{Handle: handleOf(wave)})
		u.state().Instructions++
		u.scheduleNextReady()
		return
	}

	isStore := rdna35VMemIsStore(inst)
	transactions, zeroLanes := u.coalescer.generateMemTransactions(wave)
	if !isStore {
		u.zeroInactiveLanes(wave, inst, zeroLanes)
	}
	if len(transactions) == 0 {
		u.cu.completeInstruction(wave, wave.InstID())
		u.cu.UpdatePCAndSetReady(wave)
		return
	}

	u.rdna35EnqueueWave(wave, inst, isStore, transactions)
}

func (u *VectorMemoryUnit) rdna35EnqueueWave(
	wave *Wavefront, inst *insts.Inst, isStore bool, transactions []VectorMemAccessInfo,
) {
	u.cu.comp.TaskTracker().AddMilestone(tasks.Milestone{
		TaskID: u.cu.comp.State.InstTasks[wave.InstID()],
		Kind:   tasks.MilestoneKindHardwareResource,
		What:   u.cu.comp.Name() + ".vmem-inflight-reg",
	})
	u.startIssueSubtask(wave.InstID())

	wave.execution().OutstandingVectorMemAccess++
	if isStore {
		wave.execution().OutstandingVectorMemStore++
	}
	if flatUsesLGKMCnt(inst) {
		wave.execution().OutstandingScalarMemAccess++
	}

	simd := wave.execution().SIMDID
	partition := u.cu.vectorIssuePartition(simd)
	accesses := u.rdna35BuildAccesses(wave, inst, isStore, partition, transactions)

	var storeBytes int
	var storeCycles uint64
	if isStore {
		storeBytes, storeCycles = rdna35AnnotateStoreAccesses(wave, inst, accesses)
	}
	u.state().RDNA35Waiting = append(u.state().RDNA35Waiting, RDNA35VMemCmd{
		WF:           handleOf(wave),
		Inst:         wave.InstID(),
		SIMD:         simd,
		Partition:    partition,
		IsStore:      isStore,
		ClauseCont:   wave.execution().ActiveClauseLength > 0,
		IssueCycle:   u.cu.comp.Spec.Freq.Cycle(u.cu.CurrentTime()),
		BusCycles:    rdna35VMemBusSendCycles(inst),
		ReturnCycles: uint64(max(1, rdna35VMemDwords(inst))),
		StoreCycles:  storeCycles,
		StoreBytes:   storeBytes,
		SrcVGPRMask:  vmemCmdSrcVGPRMask(inst, isStore),
		Transactions: accesses,
	})
	u.cu.comp.TickLater()
}

func (u *VectorMemoryUnit) zeroInactiveLanes(
	wave *Wavefront, inst *insts.Inst, zeroLanes [4]uint64,
) {
	for word, lanes := range zeroLanes {
		for ; lanes != 0; lanes &= lanes - 1 {
			lane := bits.TrailingZeros64(lanes)
			if inst.BufferLDS {
				insts.WriteBufferLDS(wave.group().state().LDS, wave.execution().M0, lane, []byte{0, 0, 0, 0})
				continue
			}
			idx := inst.Dst.Register.RegIndex() + word
			wave.WriteOperand(insts.NewVRegOperand(idx, idx, 1), lane, 0)
		}
	}
}

func (u *VectorMemoryUnit) rdna35Run() bool {
	u.ensureRDNA35State()
	nowCycle := u.cu.comp.Spec.Freq.Cycle(u.cu.CurrentTime())
	madeProgress := false

	madeProgress = u.state().TransactionsPipeline.DrainReady(
		&u.state().TransactionsOutput) || madeProgress
	madeProgress = u.state().TransactionsPipeline1.DrainReady(
		&u.state().TransactionsOutput1) || madeProgress
	madeProgress = u.sendRequest() || madeProgress

	// Handle any fallback ordered-global instructions in the legacy pipeline.
	if u.state().Instructions > 0 {
		madeProgress = u.state().InstructionsPipeline.DrainReady(
			&u.state().InstructionsOutput) || madeProgress
		madeProgress = u.instToTransaction() || madeProgress
	}

	// 1. Move newly issued commands from the 1-cycle issue latch into the
	// per-SIMD VMEM FIFO and mark their waves ready for the next instruction.
	madeProgress = u.rdna35DrainWaiting() || madeProgress

	// 2. Complete any active SQ-to-TA bus transfers whose last cycle ended,
	// releasing the SIMD FIFO slot and inserting into the per-CU TA queue.
	madeProgress = u.rdna35CompleteBusTransfers(nowCycle) || madeProgress

	// 3. Start the next SQ-to-TA transfer per CU if the bus and TA queue are free.
	madeProgress = u.rdna35StartBusTransfers(nowCycle) || madeProgress

	// 4. Expand head-of-line TA commands into per-CU L0V transactions when L0V
	// in-flight cache-line slots (and the 32 B/cy store bus for stores) allow.
	madeProgress = u.rdna35DispatchTAQueue(nowCycle) || madeProgress

	// 5. Push queued cache-line transactions into each CU's L0V issue pipeline.
	madeProgress = u.insertTransactionToPipeline() || madeProgress

	u.rdna35ScheduleNext(nowCycle)
	return madeProgress
}

func (u *VectorMemoryUnit) rdna35DrainWaiting() bool {
	s := u.state()
	if len(s.RDNA35Waiting) == 0 {
		return false
	}
	for _, cmd := range s.RDNA35Waiting {
		s.RDNA35SIMDFIFO[cmd.SIMD] = append(s.RDNA35SIMDFIFO[cmd.SIMD], cmd)
		u.cu.UpdatePCAndSetReady(u.cu.wave(cmd.WF))
	}
	s.RDNA35Waiting = s.RDNA35Waiting[:0]
	return true
}

func (u *VectorMemoryUnit) rdna35StoreBufferBlocked(
	partition int, cmd RDNA35VMemCmd,
) bool {
	s := u.state()
	return cmd.IsStore && s.RDNA35StoreQueueB[partition] > 0 &&
		s.RDNA35StoreQueueB[partition]+cmd.StoreBytes > rdna35VMemStoreQueueBytes
}

func (u *VectorMemoryUnit) rdna35CanAdmitToTA(partition int, cmd RDNA35VMemCmd) bool {
	s := u.state()
	if len(s.RDNA35TAQueue[partition]) >= rdna35VMemTAQueueDepth {
		return false
	}
	if u.rdna35StoreBufferBlocked(partition, cmd) {
		return false
	}
	return true
}

func (u *VectorMemoryUnit) rdna35AdmitToTA(partition int, cmd RDNA35VMemCmd) {
	s := u.state()
	if !cmd.IsStore {
		u.cu.assignVectorReturnOrder(
			cmd.Inst, partition, cmd.ReturnCycles, len(cmd.Transactions))
	} else {
		s.RDNA35StoreQueueB[partition] += cmd.StoreBytes
	}
	s.RDNA35TAQueue[partition] = append(s.RDNA35TAQueue[partition], cmd)
}

func (u *VectorMemoryUnit) rdna35CompleteBusTransfers(nowCycle uint64) bool {
	s := u.state()
	madeProgress := false
	for p := 0; p < vmemIssuePartitions; p++ {
		bus := &s.RDNA35BusActive[p]
		if !bus.Active {
			continue
		}
		if !bus.Admitted && nowCycle >= bus.AdmitCycle {
			if !u.rdna35CanAdmitToTA(p, bus.Cmd) {
				if u.rdna35StoreBufferBlocked(p, bus.Cmd) {
					s.RDNA35Metrics.BusStallCycles++
				}
				continue
			}
			u.rdna35AdmitToTA(p, bus.Cmd)
			bus.Admitted = true
			madeProgress = true
		}
		if bus.Admitted && nowCycle >= bus.EndCycle {
			u.rdna35NoteVMemBusComplete(bus.Cmd.WF, nowCycle)
			*bus = RDNA35VMemBusActive{}
			madeProgress = true
		}
	}
	return madeProgress
}

func (u *VectorMemoryUnit) rdna35NoteVMemBusComplete(wfHandle waveHandle, endCycle uint64) {
	if wfHandle == 0 {
		return
	}
	wf := u.cu.wave(wfHandle)
	if ready := endCycle + dsToVALUBaseCycles; ready > wf.state().VMemToLDSNotBefore {
		wf.state().VMemToLDSNotBefore = ready
	}
	if ready := endCycle + dsToVALUBaseCycles - 1; ready > wf.state().VM_VSRCNotBefore {
		wf.state().VM_VSRCNotBefore = ready
	}
}

func (u *VectorMemoryUnit) rdna35BeginBusTransfer(
	p, simd, turn int, cmd RDNA35VMemCmd, nowCycle uint64,
) {
	s := u.state()
	if cmd.ClauseCont {
		// Preserve CU bus ownership across consecutive ops of an s_clause
		// burst instead of interleaving with the sibling SIMD.
		s.RDNA35TANextSIMD[p] = turn
	} else {
		s.RDNA35TANextSIMD[p] = turn ^ 1
	}
	s.RDNA35Metrics.BusActiveCycles += cmd.BusCycles
	if cmd.IsStore {
		s.RDNA35Metrics.TAFlatCycles += cmd.BusCycles
	} else {
		// TA processes a flat/global load address in 1 cycle even when a
		// 64-bit VGPR address pair consumes 2 SQ->TA operand beats.
		s.RDNA35Metrics.TAFlatCycles++
	}
	if cmd.BusCycles <= 1 {
		// 1-cycle load command transfers immediately into the CU TA queue and
		// occupies the SQ->TA bus for this single cycle.
		u.rdna35AdmitToTA(p, cmd)
		u.rdna35NoteVMemBusComplete(cmd.WF, nowCycle+1)
		s.RDNA35BusActive[p] = RDNA35VMemBusActive{
			Active:     true,
			SIMD:       -1, // FIFO slot already released for 1-cy load.
			AdmitCycle: nowCycle,
			EndCycle:   nowCycle + 1,
			Admitted:   true,
		}
		return
	}
	// Multi-cycle command (2-cycle 64-bit addr load or 5-cycle store) transfers
	// beats across [nowCycle, nowCycle+BusCycles-1], admits to TA when its
	// final beat arrives, and holds its SIMD FIFO slot until EndCycle.
	s.RDNA35BusActive[p] = RDNA35VMemBusActive{
		Active:     true,
		SIMD:       simd,
		AdmitCycle: nowCycle + cmd.BusCycles - 1,
		EndCycle:   nowCycle + cmd.BusCycles,
		Admitted:   false,
		Cmd:        cmd,
	}
}

func (u *VectorMemoryUnit) rdna35StartBusTransfers(nowCycle uint64) bool {
	s := u.state()
	simdCount := len(s.RDNA35SIMDFIFO)
	madeProgress := false
	for p := 0; p < vmemIssuePartitions; p++ {
		if s.RDNA35BusActive[p].Active || u.cu.rdna35LDSBusBusy(p, nowCycle) {
			continue
		}
		startTurn := s.RDNA35TANextSIMD[p] & 1
		storeStalled := false
		started := false
		for attempt := 0; attempt < 2; attempt++ {
			turn := (startTurn + attempt) & 1
			simd := p + turn*vmemIssuePartitions
			if simd >= simdCount || len(s.RDNA35SIMDFIFO[simd]) == 0 {
				continue
			}
			cmd := s.RDNA35SIMDFIFO[simd][0]
			if !u.rdna35CanAdmitToTA(p, cmd) {
				if u.rdna35StoreBufferBlocked(p, cmd) {
					storeStalled = true
				}
				continue
			}
			s.RDNA35SIMDFIFO[simd] = s.RDNA35SIMDFIFO[simd][1:]
			u.rdna35BeginBusTransfer(p, simd, turn, cmd, nowCycle)
			madeProgress = true
			started = true
			break
		}
		if !started && storeStalled {
			s.RDNA35Metrics.BusStallCycles++
		}
	}
	return madeProgress
}

func (u *VectorMemoryUnit) rdna35DispatchTAQueue(nowCycle uint64) bool {
	s := u.state()
	madeProgress := false
	for p := 0; p < vmemIssuePartitions; p++ {
		if u.cu.gl0InvBlockingTA(p) {
			continue
		}
		for len(s.RDNA35TAQueue[p]) > 0 {
			cmd := &s.RDNA35TAQueue[p][0]
			if cmd.IsStore {
				dispatched, stop := u.rdna35DispatchStoreLine(p, cmd, nowCycle)
				if dispatched {
					madeProgress = true
				}
				if stop {
					break
				}
				continue
			}
			if !u.rdna35DispatchLoadCmd(p) {
				break
			}
			madeProgress = true
		}
	}
	return madeProgress
}

func (u *VectorMemoryUnit) rdna35CanAdmitLines(p, nLines int) bool {
	s := u.state()
	if s.RDNA35InFlightLines[p] > 0 &&
		s.RDNA35InFlightLines[p]+nLines > rdna35VMemL0VInFlightLines {
		return false
	}
	return len(u.cu.comp.State.Vector)+nLines <= u.cu.InFlightVectorMemAccessLimit
}

func (u *VectorMemoryUnit) rdna35DispatchStoreLine(
	p int, cmd *RDNA35VMemCmd, nowCycle uint64,
) (dispatched, stop bool) {
	s := u.state()
	if nowCycle < s.RDNA35StoreBusFree[p] || !u.rdna35CanAdmitLines(p, 1) {
		return false, true
	}
	rem := len(cmd.Transactions)
	access := cmd.Transactions[0]
	stepCycles := access.StoreCycles
	if stepCycles == 0 {
		stepCycles = cmd.StoreCycles / uint64(rem)
	}
	stepBytes := access.StoreBytes
	if stepBytes == 0 && rem > 0 {
		stepBytes = cmd.StoreBytes / rem
		access.StoreBytes = stepBytes
	}
	cmd.Transactions = cmd.Transactions[1:]
	if cmd.StoreCycles >= stepCycles {
		cmd.StoreCycles -= stepCycles
	} else {
		cmd.StoreCycles = 0
	}
	cmd.StoreBytes = max(0, cmd.StoreBytes-stepBytes)
	s.RDNA35Metrics.StoreBusCycles += stepCycles
	if access.Write.ID != 0 {
		access.Write.ID = u.cu.comp.NewID()
	}
	s.RDNA35InFlightLines[p]++
	u.cu.admitVector(access)
	s.Waiting = append(s.Waiting, access)
	if len(cmd.Transactions) == 0 {
		s.RDNA35TAQueue[p] = s.RDNA35TAQueue[p][1:]
	}
	if stepCycles > 0 {
		s.RDNA35StoreBusFree[p] = nowCycle + stepCycles
		return true, true
	}
	return true, false
}

func (u *VectorMemoryUnit) rdna35DispatchLoadCmd(p int) bool {
	s := u.state()
	cmd := &s.RDNA35TAQueue[p][0]
	nLines := len(cmd.Transactions)
	if !u.rdna35CanAdmitLines(p, nLines) {
		return false
	}
	popped := *cmd
	s.RDNA35TAQueue[p] = s.RDNA35TAQueue[p][1:]
	s.RDNA35InFlightLines[p] += nLines
	for _, access := range popped.Transactions {
		if access.Read.ID != 0 {
			access.Read.ID = u.cu.comp.NewID()
		}
		u.cu.admitVector(access)
		s.Waiting = append(s.Waiting, access)
	}
	return true
}

func (u *VectorMemoryUnit) rdna35IsIdle() bool {
	s := u.state()
	if len(s.RDNA35Waiting) > 0 || len(s.Waiting) > 0 ||
		s.Instructions != 0 || s.Transactions != 0 {
		return false
	}
	for _, q := range s.RDNA35SIMDFIFO {
		if len(q) > 0 {
			return false
		}
	}
	for p := 0; p < vmemIssuePartitions; p++ {
		if len(s.RDNA35TAQueue[p]) > 0 || s.RDNA35BusActive[p].Active {
			return false
		}
	}
	return true
}

func (u *VectorMemoryUnit) rdna35PartitionHasQueuedFIFO(p int) bool {
	s := u.state()
	for turn := 0; turn < 2; turn++ {
		simd := p + turn*vmemIssuePartitions
		if simd < len(s.RDNA35SIMDFIFO) && len(s.RDNA35SIMDFIFO[simd]) > 0 {
			return true
		}
	}
	return false
}

func (u *VectorMemoryUnit) rdna35ScheduleNext(nowCycle uint64) {
	u.scheduleNextReady()
	s := u.state()
	freq := u.cu.comp.Spec.Freq
	now := u.cu.CurrentTime()

	var earliest uint64
	consider := func(c uint64) {
		if c > nowCycle && (earliest == 0 || c < earliest) {
			earliest = c
		}
	}

	if len(s.RDNA35Waiting) > 0 {
		consider(nowCycle + 1)
	}
	for p := 0; p < vmemIssuePartitions; p++ {
		if s.RDNA35BusActive[p].Active {
			if !s.RDNA35BusActive[p].Admitted {
				consider(s.RDNA35BusActive[p].AdmitCycle)
			}
			consider(s.RDNA35BusActive[p].EndCycle)
		} else if u.cu.rdna35LDSBusBusy(p, nowCycle) && u.rdna35PartitionHasQueuedFIFO(p) {
			lds := &u.cu.comp.State.RDNA35LDS
			if lds.CUStoreActive[p] {
				consider(lds.CUStoreEnd[p])
			}
			if lds.CULoadBusEnd[p] > nowCycle {
				consider(lds.CULoadBusEnd[p])
			}
		}
		if len(s.RDNA35TAQueue[p]) > 0 && s.RDNA35TAQueue[p][0].IsStore {
			consider(s.RDNA35StoreBusFree[p])
		}
	}
	if earliest > nowCycle {
		u.cu.comp.TickAt(freq.NCyclesLater(int(earliest-nowCycle), now))
	}
}
