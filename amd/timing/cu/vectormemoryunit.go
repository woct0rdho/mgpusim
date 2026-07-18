package cu

import (
	"hash/fnv"
	"log"

	"github.com/sarchlab/akita/v5/messaging"
	"github.com/sarchlab/akita/v5/queueing"
	"github.com/sarchlab/akita/v5/timing"
	"github.com/sarchlab/akita/v5/tracing"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

type vectorMemInst struct {
	wavefront *wavefront.Wavefront
}

// A VectorMemoryUnit is the block in a compute unit that can performs vector
// memory operations.
type VectorMemoryUnit struct {
	cu *ComputeUnit

	coalescer coalescer

	numInstInFlight         uint64
	numTransactionInFlight  uint64
	maxInstructionsInFlight uint64

	coalescingStallRemaining int

	instructionPipeline           queueing.Pipeline[vectorMemInst]
	postInstructionPipelineBuffer queueing.Buffer[vectorMemInst]
	transactionsWaiting           []VectorMemAccessInfo
	transactionPipeline           queueing.Pipeline[VectorMemAccessInfo]
	postTransactionPipelineBuffer queueing.Buffer[VectorMemAccessInfo]

	// issueTaskIDs maps an instruction's task ID to the "pipeline" subtask
	// that records its coalescing / transaction-issue work — opened when its
	// transactions are admitted and closed when the first one is sent.
	issueTaskIDs map[uint64]uint64

	isIdle bool
}

// NewVectorMemoryUnit creates a new Vector Memory Unit.
func NewVectorMemoryUnit(
	cu *ComputeUnit,
	coalescer coalescer,
) *VectorMemoryUnit {
	u := new(VectorMemoryUnit)
	u.cu = cu
	u.coalescer = coalescer
	u.issueTaskIDs = make(map[uint64]uint64)

	return u
}

// startIssueSubtask opens the "pipeline" subtask that spans an instruction's
// coalescing / transaction-issue work (from the in-flight admission to the
// first transaction send), parented to the instruction's task. It is the child
// subtask that backs the "work" milestone emitted at first send.
func (u *VectorMemoryUnit) startIssueSubtask(inst *wavefront.Inst) {
	taskID := timing.GetIDGenerator().Generate()
	tracing.StartTask(u.cu.comp, tracing.TaskStart{
		ID:       taskID,
		ParentID: inst.ID,
		Kind:     "pipeline",
		What:     u.cu.comp.Name() + ".coalesce",
	})
	u.issueTaskIDs[inst.ID] = taskID
}

// endIssueSubtask closes an instruction's issue subtask (if still open) when
// its first transaction reaches the head of the send buffer (the issue work is
// done), and emits the "work" milestone the subtask backs. Later transactions
// of the same instruction — and port-full retries on the same one — find no
// open subtask and are no-ops, so the milestone lands once, at the moment the
// transaction is ready to send rather than when it actually leaves.
func (u *VectorMemoryUnit) endIssueSubtask(inst *wavefront.Inst) {
	taskID, ok := u.issueTaskIDs[inst.ID]
	if !ok {
		return
	}

	tracing.EndTask(u.cu.comp, tracing.TaskEnd{ID: taskID})
	tracing.AddMilestone(u.cu.comp, tracing.Milestone{
		TaskID: inst.ID,
		Kind:   tracing.MilestoneKindWork,
		What:   u.cu.comp.Name() + ".coalesce",
	})
	delete(u.issueTaskIDs, inst.ID)
}

// CanAcceptWave checks if the buffer of the read stage is occupied or not
func (u *VectorMemoryUnit) CanAcceptWave() bool {
	return u.instructionPipeline.CanAccept()
}

// AcceptWave moves one wavefront into the read buffer of the Scalar unit
func (u *VectorMemoryUnit) AcceptWave(
	wave *wavefront.Wavefront,
) {
	u.instructionPipeline.Accept(vectorMemInst{wavefront: wave})
	u.numInstInFlight++
}

// IsIdle moves one wavefront into the read buffer of the Scalar unit
func (u *VectorMemoryUnit) IsIdle() bool {
	u.isIdle = (u.numInstInFlight == 0) && (u.numTransactionInFlight == 0)
	return u.isIdle
}

// Run executes three pipeline stages that are controlled by the
// VectorMemoryUnit
func (u *VectorMemoryUnit) Run() bool {
	madeProgress := false
	madeProgress = u.sendRequest() || madeProgress
	madeProgress = u.transactionPipeline.Tick(
		&u.postTransactionPipelineBuffer) || madeProgress
	madeProgress = u.instToTransaction() || madeProgress
	madeProgress = u.instructionPipeline.Tick(
		&u.postInstructionPipelineBuffer) || madeProgress
	return madeProgress
}

func (u *VectorMemoryUnit) instToTransaction() bool {
	madeProgress := false

	madeProgress = u.insertTransactionToPipeline() || madeProgress

	for i := 0; i < u.executionWidth(); i++ {
		progress := u.execute()
		madeProgress = progress || madeProgress
		if !progress {
			break
		}
	}

	return madeProgress
}

func (u *VectorMemoryUnit) executionWidth() int {
	if len(u.cu.SIMDUnit) == 0 {
		return 4
	}

	return len(u.cu.SIMDUnit)
}

func (u *VectorMemoryUnit) insertTransactionToPipeline() bool {
	madeProgress := false

	if u.coalescingStallRemaining > 0 {
		u.coalescingStallRemaining--
		return false
	}

	for len(u.transactionsWaiting) > 0 {
		if !u.transactionPipeline.CanAccept() {
			break
		}

		txn := u.transactionsWaiting[0]
		u.transactionPipeline.Accept(txn)
		u.transactionsWaiting = u.transactionsWaiting[1:]
		madeProgress = true

		penalty := u.computeCoalescingPenalty(txn)
		if penalty > 0 {
			u.coalescingStallRemaining = penalty
			break
		}
	}

	return madeProgress
}

func (u *VectorMemoryUnit) computeCoalescingPenalty(
	txn VectorMemAccessInfo,
) int {
	spec := u.cu.comp.Spec()
	cacheLineBytes := 1 << spec.Log2CachelineSize
	return computeVMemTransactionPenalty(
		spec.Timing.VectorMemory,
		cacheLineBytes,
		txn,
	)
}

func (u *VectorMemoryUnit) execute() (madeProgress bool) {
	if u.postInstructionPipelineBuffer.Size() == 0 {
		return false
	}

	item := u.postInstructionPipelineBuffer.Peek()

	wave := item.wavefront
	inst := wave.Inst()
	switch inst.FormatType {
	case insts.FLAT:
		ok := u.executeFlatInsts(wave)
		if !ok {
			return false
		}
	default:
		log.Panicf("running inst %s in vector memory unit is not supported",
			insts.NewInstPrinter(nil).Print(inst))
	}

	u.postInstructionPipelineBuffer.Pop()

	return true
}

func (u *VectorMemoryUnit) executeFlatInsts(
	wavefront *wavefront.Wavefront,
) bool {
	inst := wavefront.DynamicInst()
	if inst.Inst.Segment == 1 {
		return u.executeScratchInsts(wavefront)
	}

	switch inst.Opcode {
	case 16, 17, 18, 19, 20, 21, 22, 23: // FLAT_LOAD_BYTE
		return u.executeFlatLoad(wavefront)
	case 24, 25, 26, 27, 28, 29, 30, 31:
		return u.executeFlatStore(wavefront)
	default:
		log.Panicf("Opcode %d for format FLAT is not supported.", inst.Opcode)
	}

	panic("never")
}

func (u *VectorMemoryUnit) executeScratchInsts(
	wave *wavefront.Wavefront,
) bool {
	byteSize, ok := scratchOpcodeByteSize(int(wave.Inst().Opcode))
	if !ok {
		log.Panicf(
			"Opcode %d for scratch FLAT format is not supported.",
			wave.Inst().Opcode,
		)
	}

	if wave.Inst().Opcode >= 24 {
		u.executeScratchStore(wave, byteSize)
	} else {
		u.executeScratchLoad(wave, byteSize)
	}

	u.cu.logInstTask(wave, wave.DynamicInst(), true)
	u.cu.UpdatePCAndSetReady(wave)
	u.numInstInFlight--
	return true
}

func (u *VectorMemoryUnit) executeScratchLoad(
	wave *wavefront.Wavefront,
	byteSize int,
) {
	exec := wave.EXEC()
	for laneID := 0; laneID < wave.LaneCount(); laneID++ {
		if exec&(1<<uint(laneID)) == 0 {
			continue
		}

		addr := scratchAddr(wave, laneID, wave.Inst().Offset0, byteSize)
		wave.WriteOperandBytes(
			wave.Inst().Dst,
			laneID,
			wave.Scratch[addr:addr+uint32(byteSize)],
		)
	}
}

func (u *VectorMemoryUnit) executeScratchStore(
	wave *wavefront.Wavefront,
	byteSize int,
) {
	exec := wave.EXEC()
	for laneID := 0; laneID < wave.LaneCount(); laneID++ {
		if exec&(1<<uint(laneID)) == 0 {
			continue
		}

		addr := scratchAddr(wave, laneID, wave.Inst().Offset0, byteSize)
		data := wave.ReadOperandBytes(wave.Inst().Data, laneID, byteSize)
		copy(wave.Scratch[addr:addr+uint32(byteSize)], data)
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
	wave *wavefront.Wavefront,
	laneID int,
	offset uint32,
	byteSize int,
) uint32 {
	if wave.LaneCount() == 0 || len(wave.Scratch)%wave.LaneCount() != 0 {
		log.Panicf("invalid scratch layout for wavefront %d", wave.UID)
	}

	perLaneBytes := len(wave.Scratch) / wave.LaneCount()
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
			len(wave.Scratch),
		)
	}

	return uint32(addr)
}

func (u *VectorMemoryUnit) executeFlatLoad(
	wave *wavefront.Wavefront,
) bool {
	transactions := u.coalescer.generateMemTransactions(wave)
	asyncIssue := u.cu.shouldIssueVectorLoadAsynchronously(wave, wave.Inst())
	reloadSig := u.globalLoadB128Signature(transactions)
	hotReload := u.isHotGlobalLoadB128Reload(wave, transactions, reloadSig)

	if len(transactions) == 0 {
		u.cu.logInstTask(
			wave,
			wave.DynamicInst(),
			true,
		)
		u.cu.UpdatePCAndSetReady(wave)
		u.numInstInFlight--
		return true
	}

	if hotReload {
		return u.completeHotReloadGlobalLoadB128(wave, reloadSig)
	}

	if len(transactions)+len(u.cu.InFlightVectorMemAccess) >
		u.cu.comp.Spec().Timing.VectorMemory.InFlightTransactionLimit {
		return false
	}

	u.admitFlatLoadTransactions(wave, transactions, asyncIssue, reloadSig)
	return true
}

func (u *VectorMemoryUnit) admitFlatLoadTransactions(
	wave *wavefront.Wavefront,
	transactions []VectorMemAccessInfo,
	asyncIssue bool,
	reloadSig uint64,
) {
	if isGlobalLoadB128Inst(wave.Inst()) {
		wave.LastGlobalLoadB128Signature = reloadSig
		wave.HasLastGlobalLoadB128Sig = true
	}

	// The in-flight vector-memory-access budget admitted this instruction's
	// transactions: mark the resolution of any wait for a free slot, then open
	// the subtask that records the coalescing / transaction-issue work until
	// the first transaction is sent.
	tracing.AddMilestone(u.cu.comp, tracing.Milestone{
		TaskID: wave.DynamicInst().ID,
		Kind:   tracing.MilestoneKindHardwareResource,
		What:   u.cu.comp.Name() + ".vmem-inflight-reg",
	})
	u.startIssueSubtask(wave.DynamicInst())

	wave.OutstandingVectorMemAccess++
	wave.OutstandingScalarMemAccess++
	u.cu.observeGlobalLoadB128Activity(wave)
	if asyncIssue {
		u.cu.markVectorLoadPending(wave, wave.Inst())
	}
	pending := len(transactions)

	for i, t := range transactions {
		t.pending = &pending
		t.IssuedAsync = asyncIssue
		u.cu.InFlightVectorMemAccess = append(u.cu.InFlightVectorMemAccess, t)
		if i != len(transactions)-1 {
			t.Read.CanWaitForCoalesce = true
		}

		lowModule := u.cu.comp.Resources().VectorMemModules.Find(t.Read.Address)
		t.Read.Dst = lowModule
		t.Read.Src = u.cu.vectorMemPort().AsRemote()
		t.Read.PID = wave.PID()
		u.transactionsWaiting = append(u.transactionsWaiting, t)
	}

	if asyncIssue {
		u.cu.UpdatePCAndSetReady(wave)
	}
}

func (u *VectorMemoryUnit) completeHotReloadGlobalLoadB128(
	wave *wavefront.Wavefront,
	reloadSig uint64,
) bool {
	readyLatency := u.hotGlobalLoadB128ReloadReadyLatency(wave)
	wave.LastGlobalLoadB128Signature = reloadSig
	wave.HasLastGlobalLoadB128Sig = true
	u.cu.observeGlobalLoadB128Activity(wave)
	u.cu.applyVectorLoadResultLatencyWithBase(
		wave,
		wave.Inst(),
		readyLatency,
	)
	u.cu.logInstTask(wave, wave.DynamicInst(), true)
	u.cu.UpdatePCAndSetReady(wave)
	u.numInstInFlight--
	return true
}

func (u *VectorMemoryUnit) hotGlobalLoadB128ReloadReadyLatency(
	wave *wavefront.Wavefront,
) int {
	timingSpec := u.cu.comp.Spec().Timing.VectorMemory
	if wave != nil && wave.HasLastGlobalLoadB128IssueGap &&
		wave.LastGlobalLoadB128IssueGap <=
			timingSpec.GlobalLoadB128RecentReloadMaxInsts {
		return timingSpec.GlobalLoadB128RecentReloadLatency
	}

	return timingSpec.GlobalLoadB128HotReloadLatency
}

func (u *VectorMemoryUnit) isHotGlobalLoadB128Reload(
	wave *wavefront.Wavefront,
	transactions []VectorMemAccessInfo,
	signature uint64,
) bool {
	if !u.cu.comp.Spec().Timing.VectorMemory.EnableGlobalLoadB128HotReload ||
		wave == nil || !isGlobalLoadB128Inst(wave.Inst()) || len(transactions) == 0 {
		return false
	}

	if wave.OutstandingVectorMemAccess > 0 || wave.OutstandingScalarMemAccess > 0 {
		return false
	}

	dstBase, ok := vregOperandBase(wave.Inst().Dst)
	if !ok || !wave.HasLastVectorLoadDst || dstBase != wave.LastVectorLoadDstBase {
		return false
	}

	dstCount := wave.Inst().Dst.RegCount
	if dstCount < 1 {
		dstCount = 1
	}

	return dstCount == wave.LastVectorLoadDstCount &&
		wave.HasLastGlobalLoadB128Sig &&
		wave.LastGlobalLoadB128Signature == signature
}

func (u *VectorMemoryUnit) globalLoadB128Signature(
	transactions []VectorMemAccessInfo,
) uint64 {
	hasher := fnv.New64a()
	_, _ = hasher.Write([]byte{byte(len(transactions))})
	for _, txn := range transactions {
		if txn.Read == nil {
			continue
		}
		_, _ = hasher.Write(insts.Uint64ToBytes(txn.Read.Address))
		_, _ = hasher.Write(insts.Uint64ToBytes(txn.Read.GetByteSize()))
	}

	return hasher.Sum64()
}

func (u *VectorMemoryUnit) executeFlatStore(
	wave *wavefront.Wavefront,
) bool {
	transactions := u.coalescer.generateMemTransactions(wave)

	if len(transactions) == 0 {
		u.cu.logInstTask(
			wave,
			wave.DynamicInst(),
			true,
		)
		u.cu.UpdatePCAndSetReady(wave)
		u.numInstInFlight--
		return true
	}

	if len(transactions)+len(u.cu.InFlightVectorMemAccess) >
		u.cu.comp.Spec().Timing.VectorMemory.InFlightTransactionLimit {
		return false
	}

	// The in-flight vector-memory-access budget admitted this instruction's
	// transactions: mark the resolution of any wait for a free slot, then open
	// the subtask that records the coalescing / transaction-issue work until
	// the first transaction is sent.
	tracing.AddMilestone(u.cu.comp, tracing.Milestone{
		TaskID: wave.DynamicInst().ID,
		Kind:   tracing.MilestoneKindHardwareResource,
		What:   u.cu.comp.Name() + ".vmem-inflight-reg",
	})
	u.startIssueSubtask(wave.DynamicInst())

	wave.OutstandingVectorMemAccess++
	wave.OutstandingScalarMemAccess++
	pending := len(transactions)

	for i, t := range transactions {
		t.pending = &pending
		u.cu.InFlightVectorMemAccess = append(u.cu.InFlightVectorMemAccess, t)
		if i != len(transactions)-1 {
			t.Write.CanWaitForCoalesce = true
		}
		lowModule := u.cu.comp.Resources().VectorMemModules.Find(
			t.Write.Address)
		t.Write.Dst = lowModule
		t.Write.Src = u.cu.vectorMemPort().AsRemote()
		t.Write.PID = wave.PID()
		u.transactionsWaiting = append(u.transactionsWaiting, t)
	}

	return true
}

func (u *VectorMemoryUnit) sendRequest() bool {
	madeProgress := false
	requestWidth := u.cu.comp.Spec().Timing.VectorMemory.RequestIssueWidth
	for i := 0; i < requestWidth; i++ {
		if u.postTransactionPipelineBuffer.Size() == 0 {
			break
		}

		info := u.postTransactionPipelineBuffer.Peek()

		// The transaction has reached the head of the send buffer: the
		// coalescing / transaction-issue work is done. Close the issue subtask
		// and emit the "coalesce" work milestone now — before the CanSend check
		// below — so that port backpressure (cycles spent waiting to send) is
		// not counted as coalescing work. It is idempotent (only the first
		// transaction per instruction finds an open subtask), so a port-full
		// retry on the same transaction does not re-emit it.
		u.endIssueSubtask(info.Inst)

		var req messaging.Msg
		if info.Read != nil {
			req = *info.Read
		} else {
			req = *info.Write
		}

		if !u.cu.vectorMemPort().CanSend() {
			break
		}

		u.cu.vectorMemPort().Send(req)
		u.postTransactionPipelineBuffer.Pop()
		u.numTransactionInFlight--

		tracing.TraceReqInitiate(u.cu.comp, req, info.Inst.ID)
		madeProgress = true
	}
	return madeProgress
}

// Flush flushes
func (u *VectorMemoryUnit) Flush() {
	// An instruction flushed between admission and its first send keeps its
	// parent inst task — it is WfReady, so endInflightTracingTasks leaves it
	// open for the shadow response — but the shadow resend bypasses this unit
	// and never calls endIssueSubtask. Emit the coalesce work milestone and end
	// its subtask here, so the issue work is still attributed (and the subtask
	// does not leak) rather than folding into the post-flush data wait.
	for instID, id := range u.issueTaskIDs {
		tracing.AddMilestone(u.cu.comp, tracing.Milestone{
			TaskID: instID,
			Kind:   tracing.MilestoneKindWork,
			What:   u.cu.comp.Name() + ".coalesce",
		})
		tracing.EndTaskOnReset(u.cu.comp, id)
	}
	u.issueTaskIDs = make(map[uint64]uint64)

	u.instructionPipeline.Clear()
	u.transactionPipeline.Clear()
	u.postInstructionPipelineBuffer.Clear()
	u.postTransactionPipelineBuffer.Clear()
	u.transactionsWaiting = nil
	u.numInstInFlight = 0
	u.numTransactionInFlight = 0
	u.coalescingStallRemaining = 0
}
