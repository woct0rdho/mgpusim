package cu

import (
	"log"
	"math/bits"

	"github.com/sarchlab/akita/v5/mem"
	"github.com/sarchlab/akita/v5/sim/queueing"

	"github.com/sarchlab/akita/v5/mem/memprotocol"
	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/akita/v5/sim/tasks"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

type vectorMemInst struct {
	Handle waveHandle
}

// A VectorMemoryUnit is the block in a compute unit that can performs vector
// memory operations.
type VectorMemoryUnit struct {
	cu *ComputeUnit

	coalescer coalescer

	maxCoalescingPenalty int
	sharedAperture       bool
}

// NewVectorMemoryUnit creates a new Vector Memory Unit.
func NewVectorMemoryUnit(
	cu *ComputeUnit,
	coalescer coalescer,
) *VectorMemoryUnit {
	u := new(VectorMemoryUnit)
	u.cu = cu
	u.coalescer = coalescer

	return u
}

// startIssueSubtask opens the "pipeline" subtask that spans an instruction's
// coalescing / transaction-issue work (from the in-flight admission to the
// first transaction send), parented to the instruction's task. It is the child
// subtask that backs the "work" milestone emitted at first send.
func (u *VectorMemoryUnit) startIssueSubtask(inst uint64) {
	taskID := u.cu.comp.TaskTracker().StartTask(u.cu.comp, tasks.StartInfo{
		ParentID: u.cu.comp.State.InstTasks[inst],
		Kind:     "pipeline",
		What:     u.cu.names.coalesce,
	})
	u.state().IssueTasks[inst] = taskID
}

// endIssueSubtask closes an instruction's issue subtask (if still open) when
// its first transaction reaches the head of the send buffer (the issue work is
// done), and emits the "work" milestone the subtask backs. Later transactions
// of the same instruction — and port-full retries on the same one — find no
// open subtask and are no-ops, so the milestone lands once, at the moment the
// transaction is ready to send rather than when it actually leaves.
func (u *VectorMemoryUnit) endIssueSubtask(inst uint64) {
	taskID, ok := u.state().IssueTasks[inst]
	if !ok {
		return
	}

	u.cu.comp.TaskTracker().EndTask(taskID)
	u.cu.comp.TaskTracker().AddMilestone(tasks.Milestone{
		TaskID: u.cu.comp.State.InstTasks[inst],
		Kind:   tasks.MilestoneKindWork,
		What:   u.cu.names.coalesce,
	})
	delete(u.state().IssueTasks, inst)
}

// CanAcceptWave checks if the buffer of the read stage is occupied or not
func (u *VectorMemoryUnit) CanAcceptWave() bool {
	return u.state().InstructionsPipeline.CanPush()
}

// AcceptWave moves one wavefront into the read buffer of the vector memory unit
func (u *VectorMemoryUnit) AcceptWave(
	wave *Wavefront,
) {
	if u.isRDNA35() {
		u.rdna35AcceptWave(wave)
		return
	}
	u.state().InstructionsPipeline.Push(vectorMemInst{Handle: handleOf(wave)})
	u.state().Instructions++
	// The decoder runs after this unit, so Run cannot see this item this cycle.
	u.scheduleNextReady()
}

// IsIdle reports whether the vector memory unit has no pending work.
func (u *VectorMemoryUnit) IsIdle() bool {
	if u.isRDNA35() {
		u.state().Idle = u.rdna35IsIdle()
		return u.state().Idle
	}
	u.state().Idle = (u.state().Instructions == 0) && (u.state().Transactions == 0)
	return u.state().Idle
}

// Run executes three pipeline stages that are controlled by the
// VectorMemoryUnit
func (u *VectorMemoryUnit) Run() bool {
	if u.isRDNA35() {
		return u.rdna35Run()
	}
	madeProgress := false
	madeProgress = u.sendRequest() || madeProgress
	madeProgress = u.state().TransactionsPipeline.DrainReady(
		&u.state().TransactionsOutput) || madeProgress
	madeProgress = u.instToTransaction() || madeProgress
	madeProgress = u.state().InstructionsPipeline.DrainReady(
		&u.state().InstructionsOutput) || madeProgress
	u.scheduleNextReady()
	return madeProgress
}

func (u *VectorMemoryUnit) transactionPipeline(
	partition int,
) (*queueing.FastPipeline[uint64], *queueing.Buffer[uint64]) {
	state := u.state()
	if partition <= 0 {
		return &state.TransactionsPipeline, &state.TransactionsOutput
	}

	return &state.TransactionsPipeline1, &state.TransactionsOutput1
}

// scheduleNextReady wakes the CU on the next edge a pipeline head becomes
// ready, so it can sleep while items travel. A ready head blocked on a full
// output needs no timer: the send port or a memory response wakes the CU.
func (u *VectorMemoryUnit) scheduleNextReady() {
	due, ok := u.state().InstructionsPipeline.NextReadyTime()
	for partition := 0; partition < vmemReturnPartitions; partition++ {
		pipeline, _ := u.transactionPipeline(partition)
		if transactionDue, found := pipeline.NextReadyTime(); found && (!ok || transactionDue < due) {
			due, ok = transactionDue, true
		}
	}
	if ok {
		u.cu.comp.TickAt(due)
	}
}

func (u *VectorMemoryUnit) instToTransaction() bool {
	madeProgress := false

	madeProgress = u.insertTransactionToPipeline() || madeProgress

	// Process up to 4 instructions per cycle (matching simdCount / inst
	// pipeline width)
	for i := 0; i < 4; i++ {
		progress := u.execute()
		madeProgress = progress || madeProgress
		if !progress {
			break
		}
	}

	return madeProgress
}

func (u *VectorMemoryUnit) insertTransactionToPipeline() bool {
	madeProgress := false

	if u.state().Stall > 0 {
		u.state().Stall--
		// The penalty counts consecutive cycles, and no timer covers them.
		return u.state().Stall > 0 || len(u.state().Waiting) > 0
	}

	for len(u.state().Waiting) > 0 {
		idx := -1
		for i, candidate := range u.state().Waiting {
			pipeline, _ := u.transactionPipeline(candidate.Partition)
			if pipeline.CanPush() {
				idx = i
				break
			}
		}
		if idx < 0 {
			break
		}

		txn := u.state().Waiting[idx]
		pipeline, _ := u.transactionPipeline(txn.Partition)
		pipeline.Push(txn.requestID())
		u.state().Waiting = append(
			u.state().Waiting[:idx], u.state().Waiting[idx+1:]...)
		madeProgress = true

		penalty := u.computeCoalescingPenalty(txn)
		if penalty > 0 {
			u.state().Stall = penalty
			break
		}
	}

	return madeProgress
}

func (u *VectorMemoryUnit) computeCoalescingPenalty(
	txn VectorAccessState,
) int {
	if txn.Read.ID == 0 || txn.L1TagTiming {
		return 0
	}

	const maxLanes = 16 // Fixed legacy penalty threshold, independent of the configured line size.
	usedLanes := len(txn.Lanes)

	if usedLanes >= maxLanes {
		return 0
	}

	wastedFraction := float64(maxLanes-usedLanes) / float64(maxLanes)
	penalty := int(wastedFraction * float64(u.maxCoalescingPenalty))

	return penalty
}

func (u *VectorMemoryUnit) execute() (madeProgress bool) {
	if u.state().InstructionsOutput.Size() == 0 {
		return false
	}

	item, _ := u.state().InstructionsOutput.Peek()

	wave := u.cu.wave(item.Handle)
	inst := wave.Inst()
	if u.sharedAperture && inst.FormatType == insts.FLAT && inst.Segment == 0 && flatTargetsLDS(wave) {
		if !u.cu.LDSUnit.CanAcceptWave() {
			return false
		}
		u.cu.LDSUnit.AcceptWave(wave)
		u.state().InstructionsOutput.Pop()
		u.state().Instructions--
		return true
	}
	switch inst.FormatType {
	case insts.MUBUF:
		if inst.Data != nil {
			if !u.executeVectorStore(wave) {
				return false
			}
		} else if !u.executeVectorLoad(wave) {
			return false
		}
	case insts.FLAT:
		if u.cu.orderedGlobal(wave) {
			if !u.cu.issueGlobalLane(wave) {
				return false
			}
			if wave.state().CoherentIssue.Remaining != 0 {
				return true
			}
			break
		}
		ok := u.executeFlatInsts(wave)
		if !ok {
			return false
		}
	default:
		log.Panicf("running inst %s in vector memory unit is not supported",
			insts.NewInstPrinter(nil).Print(inst))
	}

	u.state().InstructionsOutput.Pop()
	u.cu.UpdatePCAndSetReady(wave)
	u.state().Instructions--

	return true
}

// A generic CDNA3 FLAT instruction can address LDS through the shared
// aperture. Route uniform LDS waves to the same pipeline as DS instructions.
func flatTargetsLDS(wave *Wavefront) bool {
	state := wave.emulation()
	inst := state.Inst()
	exec := state.EXEC()
	var sharedLanes uint64
	for lane := 0; lane < 64; lane++ {
		mask := uint64(1) << lane
		if exec&mask == 0 {
			continue
		}
		address := state.ReadOperand(inst.Addr, lane) + uint64(int64(int32(inst.Offset0)))
		if _, shared := insts.CDNA3SharedOffset(address); shared {
			sharedLanes |= mask
		}
	}
	if sharedLanes != 0 && sharedLanes != exec {
		log.Panic("mixed LDS and global addresses in one CDNA3 FLAT wave are unsupported")
	}
	return sharedLanes != 0
}

func (u *VectorMemoryUnit) executeFlatInsts(
	wavefront *Wavefront,
) bool {
	inst := wavefront.Inst()
	if inst.Segment == 1 {
		return u.executeScratchInsts(wavefront)
	}

	switch inst.Opcode {
	case 16, 17, 18, 19, 20, 21, 22, 23: // FLAT_LOAD_BYTE
		return u.executeVectorLoad(wavefront)
	case 24, 25, 26, 27, 28, 29, 30, 31:
		return u.executeVectorStore(wavefront)
	default:
		log.Panicf("Opcode %d for format FLAT is not supported.", inst.Opcode)
	}

	panic("never")
}

func (u *VectorMemoryUnit) vectorMemModules(partition int) mem.AddressMapper {
	if partition == 1 && len(u.cu.comp.Spec.VectorMemModules1.Destinations) > 0 {
		return u.cu.comp.Spec.VectorMemModules1
	}

	return u.cu.comp.Spec.VectorMemModules
}

func (u *VectorMemoryUnit) vectorMemGLCModules(partition int) mem.AddressMapper {
	if partition == 1 && len(u.cu.comp.Spec.VectorMemGLCModules1.Destinations) > 0 {
		return u.cu.comp.Spec.VectorMemGLCModules1
	}

	return u.cu.comp.Spec.VectorMemGLCModules
}

func (u *VectorMemoryUnit) vectorMemGLCNTModules(partition int) mem.AddressMapper {
	if partition == 1 && len(u.cu.comp.Spec.VectorMemGLCNTModules1.Destinations) > 0 {
		return u.cu.comp.Spec.VectorMemGLCNTModules1
	}

	return u.cu.comp.Spec.VectorMemGLCNTModules
}

func (u *VectorMemoryUnit) executeVectorLoad(
	wave *Wavefront,
) bool {
	transactions, zeroLanes := u.coalescer.generateMemTransactions(wave)

	if len(transactions)+len(u.cu.comp.State.Vector) > u.cu.InFlightVectorMemAccessLimit {
		return false
	}
	for word, lanes := range zeroLanes {
		for ; lanes != 0; lanes &= lanes - 1 {
			lane := bits.TrailingZeros64(lanes)
			if wave.Inst().BufferLDS {
				insts.WriteBufferLDS(wave.group().state().LDS, wave.execution().M0, lane, []byte{0, 0, 0, 0})
				continue
			}
			idx := wave.Inst().Dst.Register.RegIndex() + word
			wave.WriteOperand(insts.NewVRegOperand(idx, idx, 1), lane, 0)
		}
	}
	if len(transactions) == 0 {
		u.cu.completeInstruction(wave, wave.InstID())
		return true
	}
	// The in-flight vector-memory-access budget admitted this instruction's
	// transactions: mark the resolution of any wait for a free slot, then open
	// the subtask that records the coalescing / transaction-issue work until
	// the first transaction is sent.
	u.cu.comp.TaskTracker().AddMilestone(tasks.Milestone{
		TaskID: u.cu.comp.State.InstTasks[wave.InstID()],
		Kind:   tasks.MilestoneKindHardwareResource,
		What:   u.cu.names.vectorInFlight,
	})
	u.startIssueSubtask(wave.InstID())

	partition := u.cu.vectorIssuePartition(wave.execution().SIMDID)
	u.cu.assignVectorReturnSeq(wave.InstID(), u.cu.vectorReturnPartition(wave.execution().SIMDID))

	wave.execution().OutstandingVectorMemAccess++
	if flatUsesLGKMCnt(wave.Inst()) {
		wave.execution().OutstandingScalarMemAccess++
	}

	modules := u.vectorMemModules(partition)
	// Opcode 20 is a single-dword read for both FLAT/GLOBAL and indexed BUFFER.
	useL1TagTiming := u.cu.comp.Spec.DwordCoalescingAtL1 && wave.Inst().Opcode == 20
	for _, t := range transactions {
		payload := t.Read.Payload.(memprotocol.ReadReq)

		lowModule := modules.Find(payload.Address)
		t.Read.Dst = lowModule
		t.Read.Src = u.cu.vectorMemPort(partition).AsRemote()
		payload.PID = wave.PID()
		t.Read.Payload = payload
		// The coalescer allocates IDs in slice order. If the capacity check
		// above rejects a batch, a retry allocates newer IDs; admitted IDs
		// therefore increase monotonically.
		access := u.cu.vectorState(t)
		if wave.Inst().BufferLDS {
			access.LDSBase = wave.execution().M0
		}
		access.L1TagTiming = useL1TagTiming
		access.Partition = partition
		u.cu.admitVector(access)
		u.state().Waiting = append(u.state().Waiting, access)
	}

	return true
}

func (u *VectorMemoryUnit) executeVectorStore(
	wave *Wavefront,
) bool {
	transactions, _ := u.coalescer.generateMemTransactions(wave)

	if len(transactions) == 0 {
		u.cu.completeInstruction(wave,
			wave.InstID())
		return true
	}

	if len(transactions)+len(u.cu.comp.State.Vector) >
		u.cu.InFlightVectorMemAccessLimit {
		return false
	}

	// The in-flight vector-memory-access budget admitted this instruction's
	// transactions: mark the resolution of any wait for a free slot, then open
	// the subtask that records the coalescing / transaction-issue work until
	// the first transaction is sent.
	u.cu.comp.TaskTracker().AddMilestone(tasks.Milestone{
		TaskID: u.cu.comp.State.InstTasks[wave.InstID()],
		Kind:   tasks.MilestoneKindHardwareResource,
		What:   u.cu.names.vectorInFlight,
	})
	u.startIssueSubtask(wave.InstID())

	wave.execution().OutstandingVectorMemAccess++
	wave.execution().OutstandingVectorMemStore++
	if flatUsesLGKMCnt(wave.Inst()) {
		wave.execution().OutstandingScalarMemAccess++
	}

	partition := u.cu.vectorIssuePartition(wave.execution().SIMDID)
	modules := u.vectorMemModules(partition)
	for _, t := range transactions {
		payload := t.Write.Payload.(memprotocol.WriteReq)
		lowModule := modules.Find(payload.Address)
		t.Write.Dst = lowModule
		t.Write.Src = u.cu.vectorMemPort(partition).AsRemote()
		payload.PID = wave.PID()
		t.Write.Payload = payload
		// The coalescer allocates IDs in slice order. If the capacity check
		// above rejects a batch, a retry allocates newer IDs; admitted IDs
		// therefore increase monotonically.
		access := u.cu.vectorState(t)
		access.Partition = partition
		u.cu.admitVector(access)
		u.state().Waiting = append(u.state().Waiting, access)
	}

	return true
}

func (u *VectorMemoryUnit) sendRequest() bool {
	madeProgress := false
	for partition := 0; partition < vmemReturnPartitions; partition++ {
		if partition > 0 && len(u.cu.comp.Ports.VectorMemExtra) == 0 {
			continue
		}
		_, output := u.transactionPipeline(partition)
		port := u.cu.vectorMemPort(partition)
		for i := 0; i < 16; i++ {
			if output.Size() == 0 {
				break
			}

			id, _ := output.Peek()
			info := u.cu.vectorTransactionByID(id)

			// The transaction has reached the head of the send buffer: the
			// coalescing / transaction-issue work is done. Close the issue subtask
			// and emit the "coalesce" work milestone now — before the CanSend check
			// below — so that port backpressure (cycles spent waiting to send) is
			// not counted as coalescing work. It is idempotent (only the first
			// transaction per instruction finds an open subtask), so a port-full
			// retry on the same transaction does not re-emit it.
			u.endIssueSubtask(info.Inst)

			var req messaging.Msg
			if info.Read.ID != 0 {
				req = info.Read
			} else {
				req = info.Write
			}

			if u.cu.waitForPublication(req) || !port.CanSend() {
				break
			}

			u.cu.startRequest(req, u.cu.comp.State.InstTasks[info.Inst])
			port.Send(req)
			if info.Read.ID == 0 && u.isRDNA35() && info.StoreBytes > 0 &&
				info.Partition >= 0 && info.Partition < vmemIssuePartitions {
				u.state().RDNA35StoreQueueB[info.Partition] = max(
					0, u.state().RDNA35StoreQueueB[info.Partition]-info.StoreBytes)
			}
			output.Pop()
			u.state().Transactions--

			madeProgress = true
		}
	}
	return madeProgress
}

func (u *VectorMemoryUnit) state() *VectorUnitState { return &u.cu.comp.State.VectorUnit }

// executeScratchInsts performs a private-segment (scratch) access. Scratch
// memory is CU-local in this model, so the access completes without a memory
// transaction.
func (u *VectorMemoryUnit) executeScratchInsts(wave *Wavefront) bool {
	inst := wave.Inst()
	byteSize, ok := scratchOpcodeByteSize(int(inst.Opcode))
	if !ok {
		log.Panicf(
			"Opcode %d for scratch FLAT format is not supported.",
			inst.Opcode,
		)
	}

	if inst.Opcode >= 24 {
		u.executeScratchStore(wave, byteSize)
	} else {
		u.executeScratchLoad(wave, byteSize)
	}

	u.cu.completeInstruction(wave, wave.InstID())
	wave.cu.UpdatePCAndSetReady(wave)

	return true
}

func (u *VectorMemoryUnit) executeScratchLoad(
	wave *Wavefront,
	byteSize int,
) {
	exec := wave.EXEC()
	scratch := wave.execution().Scratch
	for laneID := 0; laneID < wave.LaneCount(); laneID++ {
		if exec&(1<<uint(laneID)) == 0 {
			continue
		}

		addr := scratchAddr(wave, laneID, wave.Inst().Offset0, byteSize)
		wave.WriteOperandBytes(
			wave.Inst().Dst,
			laneID,
			scratch[addr:addr+uint32(byteSize)],
		)
	}
}

func (u *VectorMemoryUnit) executeScratchStore(
	wave *Wavefront,
	byteSize int,
) {
	exec := wave.EXEC()
	scratch := wave.execution().Scratch
	for laneID := 0; laneID < wave.LaneCount(); laneID++ {
		if exec&(1<<uint(laneID)) == 0 {
			continue
		}

		addr := scratchAddr(wave, laneID, wave.Inst().Offset0, byteSize)
		data := wave.ReadOperandBytes(wave.Inst().Data, laneID, byteSize)
		copy(scratch[addr:addr+uint32(byteSize)], data)
	}
}

func scratchOpcodeByteSize(opcode int) (int, bool) {
	switch opcode {
	case 20, 26:
		return 4, true
	case 21, 27:
		return 8, true
	case 22, 28:
		return 12, true
	case 23, 29:
		return 16, true
	case 24:
		return 1, true
	case 25:
		return 2, true
	default:
		return 0, false
	}
}

func scratchAddr(
	wave *Wavefront,
	laneID int,
	offset uint32,
	byteSize int,
) uint32 {
	scratch := wave.execution().Scratch
	laneCount := wave.LaneCount()
	if laneCount == 0 || len(scratch)%laneCount != 0 {
		log.Panicf("invalid scratch layout for wavefront %d", wave.UID)
	}

	perLaneBytes := len(scratch) / laneCount
	addr := laneID*perLaneBytes + int(offset)
	laneBase := laneID * perLaneBytes
	if addr < laneBase || addr+byteSize > laneBase+perLaneBytes {
		log.Panicf(
			"scratch access out of range for wavefront %d: lane=%d offset=%d size=%d per-lane=%d scratch=%d",
			wave.UID,
			laneID,
			offset,
			byteSize,
			perLaneBytes,
			len(scratch),
		)
	}

	return uint32(addr)
}
