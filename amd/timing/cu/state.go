package cu

import (
	"github.com/sarchlab/akita/v5/mem/vm"
	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/akita/v5/sim/queueing"
	"github.com/sarchlab/akita/v5/sim/timing"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/kernels"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

type InstructionState struct {
	ID, PC uint64
	Raw    []byte
	// Owner is the generation-bearing local wave slot. ExecutionPending spans
	// issue through execution completion, including the final memory response.
	Owner            waveHandle
	ExecutionPending bool
}
type WaveState struct {
	BarrierEnterCycle   uint64
	BarrierReleaseCycle uint64
	// BarrierWakeNotBefore is the cycle after a multi-wave barrier release
	// before the wave may resume issuing, accounting for the post-release
	// wake/issue fanout across co-resident waves on the same SIMD.
	BarrierWakeNotBefore uint64
	// WMMAWritebackNotBefore is the earliest cycle at which this wave may
	// issue an LDS instruction after its last WMMA result writeback burst.
	WMMAWritebackNotBefore uint64
	// LDSVALUNotBefore is the earliest cycle at which this wave may issue a
	// VALU instruction after its own LDS load issue. ATT shows a 7-cycle
	// ds_load_b32 -> VALU issue spacing.
	LDSVALUNotBefore    uint64
	AtomicPackets       []atomicPacket
	CoherentIssue       struct{ Inst, Remaining uint64 } // active through the final ordered VMEM reply
	SleepUntil          timing.VTimeInPicoSec            // wake time of an issued S_SLEEP
	VectorReadVisibleAt timing.VTimeInPicoSec            // zero-count wait must observe all completed reads
	VectorIssuedAt      timing.VTimeInPicoSec            // issue of its latest vector memory instruction
	ID                  uint64
	Generation          uint32
	Group, Index        int
	StopFetch           bool
	Execution           wavefront.ExecutionState
	HasScoreboard       bool
	Scoreboard          Scoreboard
	Issue               IssueTimingState
}
type WorkGroupState struct {
	Occupied     bool
	BarrierCount uint32
	Raw          kernels.WorkGroupValue
	Request      messaging.Msg
	LDS          []byte
	Waves        []waveHandle
}

// FrontBufferLine is one cached 128 B L1I line in a SIMD front buffer.
type FrontBufferLine struct {
	PID     vm.PID
	Address uint64
	Data    []byte
}

// FrontBufferState is one SIMD's shared instruction front buffer.
type FrontBufferState struct {
	Lines []FrontBufferLine
}

type FetchState struct {
	Req           messaging.Msg
	WF            waveHandle
	Address, Task uint64
	// Line is the 128 B L1I line this block request belongs to.
	Line uint64
	// PID is the address-space id of the requesting wavefront.
	PID vm.PID
	// SIMD is the requesting wavefront's SIMD index.
	SIMD int
	// Coalesced marks a waiter attached to another wave's in-flight line fill.
	Coalesced bool
	// Returned instruction bytes waiting for an earlier block of this stream.
	Data []byte
	// Epoch is the wavefront's fetch stream this request belongs to.
	Epoch uint64
	// Prefetch marks a line read ahead into the instruction cache; its data
	// is dropped when it returns. A prefetch has no WF: it keeps no
	// wavefront waiting.
	Prefetch bool
}
type ScalarAccessState struct {
	Req          messaging.Msg
	WF           waveHandle
	Inst         uint64
	Register     insts.RegType
	VectorLane   int  // lane + 1 for individual coherent vector accesses
	ScalarPacket bool // a one-dword SMEM packet, including posted operations
}
type LaneState struct {
	Lane     int
	Register insts.RegType
	Count    int
	Offset   uint64
}
type VectorAccessState struct {
	LDSBase     uint32 // M0 captured at issue for direct LDS reads
	Read, Write messaging.Msg
	WF          waveHandle
	Inst        uint64
	Lanes       []LaneState
	// L1TagTiming charges this read at the tag banks instead of the CU.
	L1TagTiming bool
	Partition   int
}

// VectorReturnState is a load whose data has arrived but whose result-ready
// time is still in the future.
type VectorReturnState struct {
	WF        waveHandle
	Inst      uint64
	Partition int
	// Seq is the load's position in its CU's in-order vector-memory return
	// order. RDNA 3.5 does not let a later vector-memory access return past an
	// earlier one from another wave in the same CU.
	Seq uint64
	At  timing.VTimeInPicoSec
}

// VMemReturnOrder is a vector load's issue-order position in one CU's VMEM
// return queue. The two partitions correspond to the two hardware CUs of a
// gfx1151 WGP: SIMD 0/2 and SIMD 1/3.
type VMemReturnOrder struct {
	Partition int
	Seq       uint64
}

type DecoderState struct {
	ToDecode      []waveHandle
	Decoded, Idle bool
	Tasks         map[uint64]uint64
	Done          map[uint64]bool
}
type StageState struct {
	Read, Exec, Write waveHandle
	Cycles            int
	Idle              bool
	BranchTaken       bool
}

// SALUFIFOEntry is one scalar ALU instruction in the per-SIMD post-issue
// execution FIFO. ExecCycle is the in-order pipe execution cycle; ReadyCycle
// is when its scalar result is ready for same-wave forwarding.
type SALUFIFOEntry struct {
	WF         waveHandle
	ExecCycle  uint64
	ReadyCycle uint64
}

type ScalarUnitState struct {
	Stages StageState
	Reads  []messaging.Msg
	// ReadReadyAt is aligned with Reads and holds the earliest time each
	// queued request may be sent. Entries are zero for immediate sends.
	ReadReadyAt []timing.VTimeInPicoSec
	// Tasks holds scalar address/read-request issue subtasks until admission.
	Tasks map[uint64]uint64
	// SALUFIFO holds RDNA 3.5 scalar ALU instructions buffered between issue
	// and in-order execution (capacity saluFIFODepth).
	SALUFIFO []SALUFIFOEntry
}
type SchedulerState struct {
	Internal, Barrier    []waveHandle
	NoProgress, LastSIMD int
	// RDNA 3.5 equal-priority 4-cycle arbitration state per SIMD and unit.
	UnitOwner        [][7]waveHandle
	UnitQuantumUntil [][7]uint64
	ArbitrationLFSR  []uint32
}
type VectorUnitState struct {
	Instructions, Transactions uint64
	Stall                      int
	Idle                       bool
	// IssueTasks holds coalescing subtasks until the first transaction is sent.
	IssueTasks            map[uint64]uint64
	Waiting               []VectorAccessState
	InstructionsPipeline  queueing.FastPipeline[vectorMemInst]
	InstructionsOutput    queueing.Buffer[vectorMemInst]
	TransactionsPipeline  queueing.FastPipeline[uint64]
	TransactionsOutput    queueing.Buffer[uint64]
	TransactionsPipeline1 queueing.FastPipeline[uint64]
	TransactionsOutput1   queueing.Buffer[uint64]
}
type SIMDSlotState struct {
	WF     waveHandle
	Cycles int
	Task   uint64
	// Inst is the instruction in the slot. Its wavefront may already have
	// issued the next one once Released is set.
	Inst     uint64
	Released bool
}

// VALUFIFOEntry is one ordinary VALU/VOPD instruction in the per-SIMD
// post-issue execution FIFO. ExecCycle is the in-order pipe execution cycle;
// ReadyCycle is when the result is available and the entry releases its slot.
type VALUFIFOEntry struct {
	WF         waveHandle
	Inst       uint64
	ExecCycle  uint64
	ReadyCycle uint64
}

type SIMDState struct {
	Exec   waveHandle
	Cycles int
	Task   uint64
	Idle   bool
	Slots  []SIMDSlotState
	Matrix MatrixCoreState

	// VALUFIFO holds ordinary VALU and VOPD instructions after issue until
	// their fixed-latency results are ready. Its capacity is five entries.
	VALUFIFO []VALUFIFOEntry

	// WMMACompletions is the FIFO of completion cycles assigned to WMMAs
	// accepted by this SIMD's WMMA pipe. The slice is kept in completion
	// order and holds at most wmmaPipeDepth entries. A WMMA's result is
	// available at its completion cycle; an entry is removed once that cycle
	// has passed.
	WMMACompletions []uint64

	// WMMAPipeReady is the completion of the last admitted WMMA. Non-WMMA
	// VALU instructions share the pipe and push the next admission later by
	// one cycle each.
	WMMAPipeReady uint64
	// WMMAPipeSequence lets the pipe use a 33-cycle interval with one extra
	// cycle every third WMMA, an average of 33.33 cycles, without a
	// sub-cycle clock.
	WMMAPipeSequence uint64
	// VOPDLDSNotBefore is the earliest cycle at which an LDS instruction may
	// issue after a VOPD. A dual-VALU result burst occupies the same SIMD
	// writeback path before an LDS destination can reserve its writeback
	// slots.
	VOPDLDSNotBefore uint64

	// VALUCreditFree holds the cycles at which in-flight SIMD vector
	// instructions (WMMA, VOPD, and ordinary VALU) return their post-issue
	// FIFO credits. Its length is bounded by valuPostIssueDepth.
	VALUCreditFree []uint64
}

// MatrixCoreState is the latest MFMA of a SIMD's matrix core.
type MatrixCoreState struct {
	// FreeAt is when the matrix core finishes the MFMA.
	FreeAt timing.VTimeInPicoSec
	// Inst is the MFMA until it completes, and Wave is its wavefront.
	Inst uint64
	Wave waveHandle
	// First and Count are the physical vector registers the MFMA writes.
	First, Count int
}

func (s *State) Initialize(c *Comp) {
	*s = State{
		InstTasks: make(map[uint64]uint64), WFTasks: make(map[uint64]uint64),
		WGTasks: make(map[uint64]uint64), RequestTasks: make(map[uint64]uint64),
		VMemReturnSeq:             make(map[uint64]VMemReturnOrder),
		NextVectorReturnSeq:       make([]uint64, vmemReturnPartitions),
		NextVectorReturnToRelease: make([]uint64, vmemReturnPartitions),
		Groups:                    make([]WorkGroupState, numWfPools*c.Spec.WfPoolSize),
		Waves:                     make([]WaveState, numWfPools*c.Spec.WfPoolSize),
		BranchUnits:               make([]StageState, max(1, c.Spec.SIMDCount)),
		Scheduler: SchedulerState{
			UnitOwner:        make([][7]waveHandle, max(1, c.Spec.SIMDCount)),
			UnitQuantumUntil: make([][7]uint64, max(1, c.Spec.SIMDCount)),
			ArbitrationLFSR:  make([]uint32, max(1, c.Spec.SIMDCount)),
		},
		Instructions: make(map[uint64]InstructionState),
		WFTimes:      make(map[uint64]timing.VTimeInPicoSec), Pools: make([][]waveHandle, numWfPools),
		SRegisters: make([]byte, c.Spec.SGPRCount*4), VRegisters: make([][]byte, c.Spec.SIMDCount),
		Decoders: make([]DecoderState, 4), SIMDs: make([]SIMDState, c.Spec.SIMDCount),
		RDNA35LDS: RDNA35LDSState{
			WaveFree: make([]uint64, numWfPools*c.Spec.WfPoolSize),
		},
	}
	for i := range s.VRegisters {
		s.VRegisters[i] = make([]byte, c.Spec.VGPRCounts[i]*4)
	}
	for i := range s.Scheduler.ArbitrationLFSR {
		s.Scheduler.ArbitrationLFSR[i] = rdna35ArbLFSRResetSeed
	}
	for i := range s.Decoders {
		s.Decoders[i].Tasks = make(map[uint64]uint64)
		s.Decoders[i].Done = make(map[uint64]bool)
	}
	s.ScalarUnit.Tasks = make(map[uint64]uint64)
	s.ScalarUnits = make([]ScalarUnitState, max(1, c.Spec.ScalarUnitCount))
	for i := range s.ScalarUnits {
		s.ScalarUnits[i].Tasks = make(map[uint64]uint64)
	}
	if c.Spec.Texture.enabled() {
		s.Texture.initialize(c)
		return
	}
	s.VectorUnit.IssueTasks = make(map[uint64]uint64)
	s.VectorUnit.InstructionsOutput = queueing.MakeBuffer[vectorMemInst](4 * c.Spec.SIMDCount)
	s.VectorUnit.InstructionsPipeline = queueing.MakeFastPipeline[vectorMemInst](
		c.Spec.SIMDCount, c.Spec.VecMemInstPipelineStages, c.Spec.Freq, c)
	s.VectorUnit.TransactionsOutput = queueing.MakeBuffer[uint64](max(8, c.Spec.MemPipelineBufferSize))
	s.VectorUnit.TransactionsPipeline = queueing.MakeFastPipeline[uint64](
		max(1, c.Spec.VecMemTransPipelineWidth), c.Spec.VecMemTransPipelineStages, c.Spec.Freq, c)
	s.VectorUnit.TransactionsOutput1 = queueing.MakeBuffer[uint64](max(8, c.Spec.MemPipelineBufferSize))
	s.VectorUnit.TransactionsPipeline1 = queueing.MakeFastPipeline[uint64](
		max(1, c.Spec.VecMemTransPipelineWidth), c.Spec.VecMemTransPipelineStages, c.Spec.Freq, c)
}

// AfterCheckpointLoad gives the decoded vector-memory pipelines their clock.
func (s *State) AfterCheckpointLoad(c *Comp) {
	if c.Spec.Texture.enabled() {
		s.Texture.TA.BindClock(c)
		s.Texture.TD.BindClock(c)
		return
	}
	s.VectorUnit.InstructionsPipeline.BindClock(c)
	s.VectorUnit.TransactionsPipeline.BindClock(c)
	s.VectorUnit.TransactionsPipeline1.BindClock(c)
}
