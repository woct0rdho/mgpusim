package wavefront

import (
	"github.com/sarchlab/akita/v5/mem/vm"
	"github.com/sarchlab/akita/v5/sim/timing"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

// PendingInstBlock is one fetched instruction block awaiting an earlier
// contiguous block of its fetch stream.
type PendingInstBlock struct {
	Address uint64
	Data    []byte
	Epoch   uint64
}

// ExecutionState is a wavefront's canonical register/control state. The CU
// resolves group, instruction, scoreboard, and register-file access by ID.
type ExecutionState struct {
	InstID, ToIssueID                 uint64
	PID                               vm.PID
	State                             WfState
	LastFetchTime                     timing.VTimeInPicoSec
	SampleIssueTime, SampleFinishTime timing.VTimeInPicoSec
	CompletedLanes                    int
	InstBuffer                        []byte
	InstBufferStartPC                 uint64
	// PendingInstBlocks holds lookahead fetch responses that arrived before
	// an earlier block of the same stream. They drain in address order.
	PendingInstBlocks []PendingInstBlock
	// PrevInstBuffer retains up to three recently dropped instruction-buffer
	// lines so backward loop branches up to a four-line (512 B) window hit the
	// wave buffer instead of re-querying L0I.
	PrevInstBuffer        []byte
	PrevInstBufferStartPC uint64
	// IsFetching is true while any fetch of this wavefront is outstanding,
	// including fetches made obsolete by a taken branch.
	IsFetching bool
	// FetchEpoch numbers the fetch streams of the wavefront. A taken branch
	// starts a new stream; fetches of an earlier stream are dropped when they
	// return.
	FetchEpoch uint64
	// NextFetchPC is the address of the next line (or block, with block
	// fetch) to request in the current stream. Those between the end of the
	// instruction buffer and this address are in flight. Zero when the stream
	// has requested nothing yet.
	NextFetchPC uint64
	// IssuedEnd is, with block fetch, the address after the last instruction
	// the wavefront issued in the current fetch stream; the buffer blocks
	// before it are free. Zero when the stream has issued nothing yet.
	IssuedEnd uint64
	// BlockFetchNotBefore is, with block fetch, the earliest time at which
	// the wavefront may request its next instruction block.
	BlockFetchNotBefore timing.VTimeInPicoSec
	// SCCBranchNotBefore is the earliest time at which the wavefront may issue
	// a conditional branch on SCC, which waits after a scalar ALU instruction
	// (see the compute unit's Spec.SCCToBranchCycles).
	SCCBranchNotBefore timing.VTimeInPicoSec
	// GetregNotBefore is the earliest time at which the wavefront may issue
	// another s_getreg_b32. Back-to-back reads drain the scalar pipeline.
	GetregNotBefore timing.VTimeInPicoSec
	// BranchRedirectNotBefore is the earliest time at which a taken branch
	// whose target is already in the instruction buffer may issue again.
	BranchRedirectNotBefore timing.VTimeInPicoSec
	// FetchWaitNotBefore bounds the SQ_WAIT_IFETCH attribution of a kept
	// branch redirect; its issue bubble is one cycle longer than the counted
	// fetch wait.
	FetchWaitNotBefore timing.VTimeInPicoSec
	// PrefetchPC is the next line to read ahead into the instruction cache in
	// the current stream. Zero when the stream has prefetched nothing yet.
	PrefetchPC                 uint64
	PrefetchDistance           int
	SIMDID                     int
	HardwareWaveSlot           int
	HardwareID1                uint32
	HardwareID2                uint32
	LaunchReadyAt              timing.VTimeInPicoSec
	VGPRDeallocated            bool
	SRegOffset                 int
	VRegOffset                 int
	LDSOffset                  int
	PC                         uint64
	EXEC                       uint64
	VCC                        uint64
	M0                         uint32
	SCC                        byte
	FP16OverflowClamp          bool
	OutstandingScalarMemAccess int
	OutstandingVectorMemAccess int
	// OutstandingVectorMemStore counts vector stores and non-returning
	// atomics for s_waitcnt_vscnt, separate from returning load traffic.
	OutstandingVectorMemStore int
	OutstandingExportAccess   int
	InFlightInsts             int

	// Scratch holds the per-lane private segment bytes (fallback when no
	// device-memory ScratchBase is mapped).
	Scratch []byte
	// ScratchBase is the device virtual address of this wavefront's
	// dword-interleaved private scratch frame when backed by GPU memory.
	ScratchBase uint64
	// ScratchWaveBytes is the size in bytes of this wavefront's scratch frame.
	ScratchWaveBytes uint64

	// UserPriority is the counter-3 priority set by s_setprio.
	UserPriority uint8

	// Clause state: s_clause locks the next instructions to one execution
	// unit.
	PendingClauseLength int
	ActiveClauseLength  int
	ActiveClauseExeUnit insts.ExeUnit

	// DelayALURules records the ready times of s_delay_alu dependencies.
	DelayALURules []DelayALURule

	// RecentVALUReadyCycles remembers the completion cycles of the last four
	// non-TRANS32 VALU/VOPD/WMMA instructions for s_delay_alu VALU_DEP_1..4.
	// RecentTransReadyCycles independently tracks the last three TRANS32
	// instructions for TRANS32_DEP_1..3 (gfx1151 Study 4A: VALU_DEP_1 ignores
	// TRANS32 ops and TRANS32_DEP_1..2 skip intervening ordinary VALUs).
	RecentVALUReadyCycles  [4]uint64
	RecentVALUIssueCount   int
	RecentTransReadyCycles [3]uint64
	RecentTransIssueCount  int
	LastScalarIssueCycle   uint64
	HasScalarIssue        bool
	LastVALUIssueCycle    uint64
	LastIssuedExeUnit     insts.ExeUnit

	// WMMA C-reuse: adjacent WMMAs into the same accumulator forward the C
	// fragment in the WMMA pipe and do not wait for the previous result. The
	// last issued instruction and its destination identify the next reuse edge.
	LastIssuedWasWMMA   bool
	LastWMMADstReg      int
	LastWMMADstRegCount int

	// WaveAge is the 4-bit RDNA 3.5 wave-age priority field (0..15) in the
	// priority key {min(3, SysPrio + UserPrio), WaveAge[3:0]}.
	WaveAge uint8

	// LastIssueCycle is the cycle at which the wavefront last had an
	// instruction accepted for execution. The issue arbiter uses it to serve
	// the wavefront that has waited longest, rather than always the oldest
	// wavefront in the pool. HasIssued distinguishes cycle zero from never.
	LastIssueCycle uint64
	HasIssued      bool

	// VALUToScalarNotBefore holds off scalar issue after a VALU that read an
	// SGPR source (wave-wide RDNA 3.5 va_ssrc dependency counter: ATT
	// depctr_sa_sdst_f0..f16 measures +7 cycles even when the SALU writes a
	// different SGPR).
	VALUToScalarNotBefore timing.VTimeInPicoSec
	// WaitCntDepCtrDelay counts down the dependency-counter wait.
	WaitCntDepCtrDelay int
	// DepCtr*Ready are the producer-ready deadlines for s_waitcnt_depctr.
	DepCtrVaSdstReady timing.VTimeInPicoSec
	DepCtrVaVccReady  timing.VTimeInPicoSec
	DepCtrSaSdstReady timing.VTimeInPicoSec
	DepCtrVaSsrcReady timing.VTimeInPicoSec
}

// DelayALURule describes a dependency that holds a future instruction.
// DependencyCode is the raw s_delay_alu instid code (1-11); its ready cycle is
// resolved against the wave's VALU/scalar history when the target instruction
// is about to issue.
type DelayALURule struct {
	InstructionOffset int
	DependencyCode    int
}
