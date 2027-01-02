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
	RegionCandidate        regionCandidate
	BarrierIssueCycle      uint64
	BarrierEnterCycle      uint64
	BarrierReleaseCycle    uint64
	BranchResolveNotBefore timing.VTimeInPicoSec
	// VA_VDSTNotBefore is the earliest cycle at which this wave may issue a
	// DS instruction because its own in-flight VALU/VOPD/WMMA result must
	// drain (per-wave VA_VDST == 0).
	VA_VDSTNotBefore uint64
	// VM_VSRCNotBefore is the earliest cycle at which this wave may issue a
	// VALU/VOPD/WMMA instruction after its own DS/VMEM issue (per-wave VM_VSRC).
	VM_VSRCNotBefore uint64
	// VMemToLDSNotBefore is the earliest cycle at which this wave may issue an
	// LDS instruction after its own prior VMEM instruction drains from the
	// shared per-CU SQ->TA/LDS operand bus (EndCycle + 6 on gfx1151 ATT).
	VMemToLDSNotBefore uint64
	// LDSReturnVisibleAt is the earliest cycle at which a stalled s_waitcnt
	// may retire after an RDNA 3.5 LDS return completes, modeling the 1-cycle
	// waitcnt active retirement stage after counter drain (ATT: d = s + 1).
	LDSReturnVisibleAt  uint64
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
	InstructionTranslation instructionTranslation
	Occupied               bool
	BarrierCount           uint32
	Raw                    kernels.WorkGroupValue
	Request                messaging.Msg
	LDS                    []byte
	Waves                  []waveHandle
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

// InstPreloadState tracks an RDNA 3.5 WGP's COMPUTE_PGM_RSRC3.INST_PREF_SIZE
// asynchronous kernel-entry L0I preload stream.
type InstPreloadState struct {
	PID           vm.PID
	NextLine      uint64
	EndLine       uint64
	LastEntryPID  vm.PID
	LastEntryLine uint64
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
	StoreBytes  int
	StoreCycles uint64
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
	Seq          uint64
	At           timing.VTimeInPicoSec
	ReturnCycles uint64
	LineCount    int
	BusScheduled bool
	IsStore      bool
}

// VMemReturnOrder is a vector load's issue-order position in one CU's VMEM
// return queue. The two partitions correspond to the two hardware CUs of a
// gfx1151 WGP: SIMD 0/2 and SIMD 1/3.
type VMemReturnOrder struct {
	Partition    int
	Seq          uint64
	ReturnCycles uint64
	LineCount    int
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
	// BarrierFreeUntil is each SIMD's special-pipe admission deadline for
	// s_barrier; a co-resident wave must wait in Stage 2 until it expires
	// (unless it catches the open 2-wave BarrierWindowCycle transmit slot).
	BarrierFreeUntil   []uint64
	BarrierWindowCycle []uint64
	// BarrierCtrlFreeUntil tracks the shared WGP barrier controller's
	// 1-arrival/cycle acceptance pipeline.
	BarrierCtrlFreeUntil uint64
	// RedirectFreeUntil is each SIMD's shared front-buffer redirect port
	// deadline for taken branches. Concurrent redirects serialize here.
	RedirectFreeUntil []uint64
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
	RDNA35Waiting         []RDNA35VMemCmd
	RDNA35SIMDFIFO        [][]RDNA35VMemCmd
	RDNA35BusActive       [vmemIssuePartitions]RDNA35VMemBusActive
	RDNA35TAQueue         [vmemIssuePartitions][]RDNA35VMemCmd
	RDNA35TANextSIMD      [vmemIssuePartitions]int
	RDNA35StoreBusFree    [vmemIssuePartitions]uint64
	RDNA35InFlightLines   [vmemIssuePartitions]int
	RDNA35StoreQueueB     [vmemIssuePartitions]int
	RDNA35Metrics         RDNA35VMemMetrics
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
	PipeEnd    uint64
	ReadyCycle uint64
}

// WMMAPipeEntry is one in-flight WMMA instruction on a SIMD's matrix pipe.
type WMMAPipeEntry struct {
	WF        waveHandle
	Start     uint64
	End       uint64
	Collision bool
}

// VALUCreditEntry is one occupied slot in a SIMD's 8-entry post-issue vector
// FIFO, carrying the owning wavefront and the cycle its credit returns.
type VALUCreditEntry struct {
	WF        waveHandle
	FreeCycle uint64
}

type SIMDState struct {
	Exec   waveHandle
	Cycles int
	Task   uint64
	Idle   bool
	Slots  []SIMDSlotState
	Matrix MatrixCoreState

	// VALUFIFO holds ordinary VALU and VOPD instructions after issue until
	// their fixed-latency results are ready.
	VALUFIFO []VALUFIFOEntry

	// TransFIFO holds 32-bit transcendental (TRANS32) instructions executing
	// on the SIMD's separate parallel 4-pass transcendental pipe.
	TransFIFO []VALUFIFOEntry

	// VALUIssueFreeAt and TransIssueFreeAt track per-SIMD issue-port occupancy
	// for multi-pass main-pipe VALU (2-pass 64b shifts, 4-pass mul32/f64) and
	// separate 4-pass TRANS32 instructions respectively.
	VALUIssueFreeAt  uint64
	TransIssueFreeAt uint64

	// WMMAPipe holds in-flight WMMAs on this SIMD's matrix pipe in completion
	// order, bounded by valuPostIssueDepth.
	WMMAPipe []WMMAPipeEntry

	// LastWMMAWF and LastWMMADstReg/Count record the preceding WMMA admitted
	// to this SIMD's matrix pipe to detect same-wave C-reuse turnaround (+1 cy).
	// LastOpWasVALU records whether an ordinary VALU/VOPD instruction was
	// admitted after the previous WMMA (shared-pipe VALU->WMMA switch bubble).
	LastWMMAWF          waveHandle
	LastWMMADstReg      int
	LastWMMADstRegCount int
	LastOpWasVALU       bool

	// WMMAPipeReady is the completion of the last admitted shared-pipe vector
	// operation (WMMA or queued VALU/VOPD behind a WMMA).
	WMMAPipeReady uint64

	// TransPipeReady is the back-end completion cycle of the last admitted
	// TRANS32 instruction on this SIMD. Ordinary VALU overlaps freely with
	// TRANS32, whereas WMMA serializes with TRANS32 on the execution array.
	TransPipeReady uint64

	// VALUCredits holds the per-SIMD 8-entry post-issue FIFO credits shared by
	// WMMA, VOPD, and ordinary VALU instructions (and gating SALU dispatch).
	VALUCredits []VALUCreditEntry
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
		VMemReturnBusFree:         make([]uint64, vmemReturnPartitions),
		Groups:                    make([]WorkGroupState, numWfPools*c.Spec.WfPoolSize),
		Waves:                     make([]WaveState, numWfPools*c.Spec.WfPoolSize),
		BranchUnits:               make([]StageState, max(1, c.Spec.SIMDCount)),
		Scheduler: SchedulerState{
			UnitOwner:          make([][7]waveHandle, max(1, c.Spec.SIMDCount)),
			UnitQuantumUntil:   make([][7]uint64, max(1, c.Spec.SIMDCount)),
			ArbitrationLFSR:    make([]uint32, max(1, c.Spec.SIMDCount)),
			BarrierFreeUntil:   make([]uint64, max(1, c.Spec.SIMDCount)),
			BarrierWindowCycle: make([]uint64, max(1, c.Spec.SIMDCount)),
			RedirectFreeUntil:  make([]uint64, max(1, c.Spec.SIMDCount)),
		},
		Instructions: make(map[uint64]InstructionState),
		WFTimes:      make(map[uint64]timing.VTimeInPicoSec), Pools: make([][]waveHandle, numWfPools),
		SRegisters: make([]byte, c.Spec.SGPRCount*4), VRegisters: make([][]byte, c.Spec.SIMDCount),
		Decoders: make([]DecoderState, 4), SIMDs: make([]SIMDState, c.Spec.SIMDCount),
		RDNA35LDS: RDNA35LDSState{},
	}
	for i := range s.VRegisters {
		s.VRegisters[i] = make([]byte, c.Spec.VGPRCounts[i]*4)
	}
	wgpSeed := rdna35WGPLFSRSeed(c.Spec)
	for i := range s.Scheduler.ArbitrationLFSR {
		s.Scheduler.ArbitrationLFSR[i] = wgpSeed
	}
	for i := range s.Decoders {
		s.Decoders[i].Tasks = make(map[uint64]uint64)
		s.Decoders[i].Done = make(map[uint64]bool)
	}
	for i := range s.SIMDs {
		s.SIMDs[i].LastWMMADstReg = -1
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
