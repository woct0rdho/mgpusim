package cu

import (
	"fmt"

	"github.com/sarchlab/akita/v5/mem"
	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/akita/v5/sim/modeling/ticking"
	"github.com/sarchlab/akita/v5/sim/timing"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/emu"
	"github.com/sarchlab/mgpusim/v5/amd/sampling"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

// Port names of the ComputeUnit. The port instances are created externally
// (by the platform configuration or the test setup) and supplied with
// BindPort after Build.
const (
	// DispatchPortName receives MapWGReqs from the dispatcher and sends
	// WGCompletionMsgs back (v4: ToACE / "Top").
	DispatchPortName = "Top"

	// InstMemPortName sends instruction-fetch reads (v4: ToInstMem).
	InstMemPortName = "InstMem"

	// InstPrefetchPortName is the one slot of the optional InstPrefetch port
	// group, bound only when Spec.InstPrefetchLines is positive. It sends the
	// reads of lines prefetched into the instruction cache. Their responses
	// are dropped, so they need not return in order with the instruction
	// fetches.
	InstPrefetchPortName = "InstPrefetch[0]"

	// ScalarMemPortName sends scalar memory reads (v4: ToScalarMem).
	ScalarMemPortName = "ScalarMem"

	// VectorMemPortName sends vector memory reads/writes (v4: ToVectorMem).
	VectorMemPortName = "VectorMem"

	// VectorMemExtraPortName is the second physical-CU vector issue port on a
	// gfx1151 WGP. It is bound only when the platform splits vector memory by
	// CU half (SIMD 0/2 and SIMD 1/3).
	VectorMemExtraPortName = "VectorMemExtra[0]"
)

// numWfPools is the number of wavefront pools in a compute unit. The v4
// implementation hard-coded 4 pools; this is preserved.
const numWfPools = 4

// Spec is the immutable configuration of a timing ComputeUnit.
type Spec struct {
	// ArchitectureType selects the ISA timing behavior of the compute unit.
	ArchitectureType arch.Type `json:"architecture_type"`

	// WavefrontSize is the number of lanes of a wavefront.
	WavefrontSize int `json:"wavefront_size"`

	// SGPRAllocationGranularity is the SGPR allocation quantum per wave.
	SGPRAllocationGranularity int `json:"sgpr_allocation_granularity"`

	// VGPRAllocationGranularity is the VGPR allocation quantum per wave.
	VGPRAllocationGranularity int `json:"vgpr_allocation_granularity"`

	// LDSAllocationGranularity is the LDS allocation quantum per work-group.
	LDSAllocationGranularity int `json:"lds_allocation_granularity"`

	// MaxLDSPerWorkGroup is the largest LDS allocation allowed for one
	// work-group. Zero keeps the whole LDS capacity.
	MaxLDSPerWorkGroup int `json:"max_lds_per_work_group"`

	// MaxBarrierWorkGroups is the maximum number of multi-wave work-groups
	// that may reserve barrier resources concurrently. Zero disables the
	// limit.
	MaxBarrierWorkGroups int `json:"max_barrier_work_groups"`

	// SingleWaveWGBypassBarrier indicates that single-wave work-groups do not
	// consume a barrier resource.
	SingleWaveWGBypassBarrier bool `json:"single_wave_wg_bypass_barrier"`

	// VectorMemModules selects the destination for vector memory requests
	// issued by physical CU 0 (SIMD 0/2 on gfx1151).
	VectorMemModules mem.AddressMapper `json:"vector_mem_modules"`

	// VectorMemModules1 is the destination for physical CU 1 (SIMD 1/3).
	// Empty means one shared vector path.
	VectorMemModules1 mem.AddressMapper `json:"vector_mem_modules1"`
	// InstMem and ScalarMem are fixed request destinations, supplied before Build.
	InstMem   messaging.RemotePort `json:"inst_mem"`
	ScalarMem messaging.RemotePort `json:"scalar_mem"`
	// InstPrefetchMem is the destination of instruction prefetches (see
	// InstPrefetchLines), usually the instruction cache itself.
	InstPrefetchMem messaging.RemotePort `json:"inst_prefetch_mem"`

	// IsCDNA3 is captured from the configured decoder by the builder.
	IsCDNA3 bool        `json:"is_cdna3"`
	Freq    timing.Freq `json:"freq"`

	// SIMDCount is the number of SIMD units in the compute unit.
	SIMDCount int `json:"simd_count"`

	// HardwareWGPID, HardwareShaderArrayID, and HardwareShaderEngineID are
	// the topology identifiers reported through HW_ID1.
	HardwareWGPID          int `json:"hardware_wgp_id"`
	HardwareShaderArrayID  int `json:"hardware_shader_array_id"`
	HardwareShaderEngineID int `json:"hardware_shader_engine_id"`

	// WfPoolSize is the number of wavefronts each wavefront pool can hold.
	WfPoolSize int `json:"wf_pool_size"`

	// VGPRCounts is the number of vector registers per SIMD unit. Its length
	// must equal SIMDCount.
	VGPRCounts []int `json:"vgpr_counts"`

	// SGPRCount is the number of scalar registers in the compute unit.
	SGPRCount int `json:"sgpr_count"`

	// ScalarUnitCount is the number of independent scalar/branch issue
	// pipelines in the modeled compute unit. A gfx1151 logical WGP has two
	// hardware CUs and therefore two SALU paths; a GCN3 CU has one.
	ScalarUnitCount int `json:"scalar_unit_count"`

	// LDSBytes is the size of the local data share in bytes.
	LDSBytes int `json:"lds_bytes"`

	// LDSReturnCycles is the fixed gfx942 completion latency beyond SIMD
	// port transfer and serial bank replays. GCN3 uses its legacy pipeline.
	LDSReturnCycles int `json:"lds_return_cycles"`

	// Log2CachelineSize is the cacheline size as a power of 2. It is also the
	// line size of the instruction cache: with block fetch, a block lies in
	// one line, and a prefetch reads one whole line.
	Log2CachelineSize uint64 `json:"log2_cacheline_size"`

	// InstFetchByteSize is the instruction-fetch line size without block
	// fetch. Zero uses the package default of 64 bytes.
	InstFetchByteSize int `json:"inst_fetch_byte_size"`

	// NumSinglePrecisionUnits is the number of single-precision units per
	// SIMD. GCN3 uses 16, CDNA3 uses 32.
	NumSinglePrecisionUnits int `json:"num_single_precision_units"`

	// VecMemInstPipelineStages is the number of stages in the vector memory
	// instruction pipeline (v4 used CyclePerStage=1, so the total latency in
	// cycles equals the stage count).
	VecMemInstPipelineStages int `json:"vec_mem_inst_pipeline_stages"`

	// VecMemTransPipelineStages is the number of stages in the vector memory
	// transaction pipeline.
	VecMemTransPipelineStages int `json:"vec_mem_trans_pipeline_stages"`

	// VecMemTransPipelineWidth is the number of transactions that can enter
	// the transaction pipeline per cycle.
	VecMemTransPipelineWidth int `json:"vec_mem_trans_pipeline_width"`

	// MemPipelineBufferSize is the capacity of the post-pipeline buffer for
	// vector memory transactions.
	MemPipelineBufferSize int `json:"mem_pipeline_buffer_size"`

	// MaxCoalescingPenalty is the maximum coalescing penalty in cycles for
	// poorly-coalesced read transactions. 0 disables the penalty.
	MaxCoalescingPenalty int `json:"max_coalescing_penalty"`

	// VMemResultLatency is the delay from a vector-memory response to the
	// point where its result can release s_waitcnt. It represents the
	// L2/MALL-resident return path that sits after the cache lookup. Zero
	// releases the result when the response arrives.
	VMemResultLatency int `json:"vmem_result_latency"`

	// RegisterScoreboard enables the register scoreboard and SIMD pipelining
	// feature.
	RegisterScoreboard bool `json:"register_scoreboard"`

	// IssueRotation makes the scheduler serve one SIMD's wavefronts per
	// cycle, in rotation over the compute unit's four wavefront pools, so a
	// wavefront issues at most one instruction every four cycles. In its turn
	// a SIMD issues two fast VALU instructions or one slow one, oldest
	// wavefront first; a fast one reads two 32-bit vector registers and
	// writes one (see isFastVALU). With RegisterScoreboard the SIMD executes
	// the two of a turn side by side. It requires SIMDCount to be 4.
	IssueRotation bool `json:"issue_rotation"`

	// VALUIssueOverlap lets a wavefront issue its next instruction during the
	// last execute cycle of a VALU instruction. It applies only with
	// RegisterScoreboard.
	VALUIssueOverlap bool `json:"valu_issue_overlap"`

	// UniformVALUCycles gives every VALU instruction the same execution time.
	// Otherwise instructions whose name contains "f64" take twice as long.
	UniformVALUCycles bool `json:"uniform_valu_cycles"`

	// SCCToBranchCycles is the number of cycles from issuing a scalar ALU
	// instruction, which writes SCC, to the earliest issue of a conditional
	// branch on SCC (s_cbranch_scc0 and s_cbranch_scc1). Zero adds no wait.
	// The issue arbiter holds the branch back, with or without
	// RegisterScoreboard, and the compute unit wakes when the wait is over.
	SCCToBranchCycles int `json:"scc_to_branch_cycles"`

	// InFlightVectorMemAccessLimit caps the number of outstanding vector
	// memory transactions.
	InFlightVectorMemAccessLimit int `json:"in_flight_vector_mem_access_limit"`

	// InstBufByteSize is the per-wavefront instruction buffer size. Without
	// block fetch the fetch arbiter fills the buffer up to it, one
	// InstFetchByteSize line at a time. With block fetch it must be a whole
	// number of blocks, at least two, because an instruction can straddle two
	// of them.
	InstBufByteSize int `json:"inst_buf_byte_size"`

	// InstBlockByteSize, when positive, selects block fetch: a wavefront's
	// instruction buffer holds InstBufByteSize/InstBlockByteSize blocks of
	// this size, and a wavefront requests the next block from the instruction
	// memory as soon as one is free. A block is free once the wavefront has
	// issued the instruction that holds its last byte. A taken branch empties
	// the buffer and starts a new fetch stream at its target; a branch that
	// is not taken keeps the buffer. The compute unit sends one block request
	// per cycle: a stream that has requested nothing since it started, at a
	// branch target or in a new wavefront, goes before the streams that read
	// ahead, and the oldest wavefront goes first among each. The size must be
	// a multiple of 4 that divides the cache line size (Log2CachelineSize).
	// With block fetch, the demand
	// replies from InstMem must arrive in the order of their requests: the
	// compute unit panics on a block that arrives out of order within a fetch
	// stream. The stock assembly sends demand fetches through the L1I reorder
	// buffer; a custom assembly needs a reorder buffer or another responder
	// that answers in order. Replies from InstPrefetchMem may arrive in any
	// order. Zero keeps fetching whole InstFetchByteSize lines, one at a time,
	// and every branch empties the buffer.
	InstBlockByteSize int `json:"inst_block_byte_size"`

	// InstBlockFetchCycles is, with block fetch, the least number of cycles
	// between two block requests of one fetch stream of a wavefront. A taken
	// branch starts a new stream, so the target block is requested at once,
	// however recently the fall-through block was.
	InstBlockFetchCycles int `json:"inst_block_fetch_cycles"`

	// InstPrefetchLines is, with block fetch, the number of cache lines
	// (Log2CachelineSize) past the next block a wavefront requests that the
	// compute unit reads ahead into the instruction cache for it. The
	// responses only warm the cache; they never enter the instruction buffer,
	// and no wavefront waits for them. The compute unit skips a prefetch when
	// a demand fetch or a prefetch of the same process and cache line is
	// already in flight; demand block fetches are always sent. Only wavefronts
	// whose code object records exactly where their code ends (a V5 code
	// object with a kernel symbol) prefetch, and never past that end.
	// Prefetches go to InstPrefetchMem through the InstPrefetch port, which is
	// bound (InstPrefetchPortName) exactly when this is positive. Zero
	// prefetches nothing.
	InstPrefetchLines int `json:"inst_prefetch_lines"`
}

// SampledCompletion is a pending wave completion, ordered by At in State.
type SampledCompletion struct {
	At   timing.VTimeInPicoSec
	Wave wavefront.Handle
}

// State is the sole owner of mutable compute-unit execution data.
type State struct {
	SampledCompletions                        []SampledCompletion
	InstTasks, WFTasks, WGTasks, RequestTasks map[uint64]uint64
	Groups                                    []WorkGroupState
	Waves                                     []WaveState
	Instructions                              map[uint64]InstructionState
	Pools                                     [][]waveHandle
	InstFetch                                 []FetchState
	Scalar                                    []ScalarAccessState
	Vector                                    []VectorAccessState
	VectorReturns                             []VectorReturnState
	// VMemReturnSeq tracks each vector load's issue-order sequence number.
	// RDNA 3.5 releases vector-memory results in this order across waves.
	VMemReturnSeq             map[uint64]VMemReturnOrder
	NextVectorReturnSeq       []uint64
	NextVectorReturnToRelease []uint64
	WFTimes                   map[uint64]timing.VTimeInPicoSec
	SRegisters                []byte
	VRegisters                [][]byte
	Scheduler                 SchedulerState
	Decoders                  []DecoderState
	Branch, LDS               StageState
	// BranchTaken records whether the branch in the write stage changed the PC.
	BranchTaken bool
	BankedLDS   BankedLDSState
	ScalarUnit  ScalarUnitState
	// ScalarUnits holds the additional scalar pipelines. ScalarUnit remains
	// the first pipeline for checkpoint and legacy tests.
	ScalarUnits []ScalarUnitState
	VectorUnit  VectorUnitState
	SIMDs       []SIMDState

	// Running indicates that at least one work-group has been mapped.
	Running bool `json:"running"`
}

// Resources holds the shared references that a timing ComputeUnit needs.
type Resources struct {
	Sampler *sampling.SampledEngine
	// Decoder decodes raw instruction bytes. Defaults to
	// insts.NewDisassembler() when nil at Build time.
	Decoder emu.Decoder

	// ALU executes the instructions. Defaults to gcn3.NewALU(nil) when nil at
	// Build time.
	ALU emu.ALU
}

// Comp is the timing ComputeUnit component.
type Comp = ticking.Component[Spec, State, Resources, Ports, Middlewares]
type Ports struct {
	Top     messaging.Port `akita:"role=github.com/sarchlab/mgpusim/v5/amd/protocol.cu"`
	InstMem messaging.Port `akita:"role=github.com/sarchlab/akita/v5/mem/memprotocol.requester"`
	// InstPrefetch holds the instruction-prefetch requester port when
	// Spec.InstPrefetchLines is positive, and nothing otherwise.
	InstPrefetch []messaging.Port `akita:"role=github.com/sarchlab/akita/v5/mem/memprotocol.requester"`
	ScalarMem    messaging.Port   `akita:"role=github.com/sarchlab/akita/v5/mem/memprotocol.requester"`
	VectorMem    messaging.Port   `akita:"role=github.com/sarchlab/akita/v5/mem/memprotocol.requester"`
	// VectorMemExtra holds the second physical-CU vector port when the
	// platform splits vector memory by CU half.
	VectorMemExtra []messaging.Port `akita:"role=github.com/sarchlab/akita/v5/mem/memprotocol.requester"`
}
type Middlewares struct {
	CU *cuMiddleware

	// Init runs after the compute unit has created its execution units. It is a
	// middleware only so that the component framework can hold it; Handle does
	// nothing. Reporters use it for trackers that need a live ComputeUnit.
	Init *initHook
}
type cuMiddleware struct{ cu *ComputeUnit }

type initHook struct {
	callbacks []func(*ComputeUnit)
}

// AddAfterInitialize schedules a callback for the end of CU initialization.
func (m *Middlewares) AddAfterInitialize(fn func(*ComputeUnit)) {
	if fn == nil {
		return
	}
	if m.Init == nil {
		m.Init = &initHook{}
	}
	m.Init.callbacks = append(m.Init.callbacks, fn)
}

func (m *initHook) Handle(timing.Event) bool { return false }

func (m *cuMiddleware) Handle(timing.Event) bool { return m.cu.Tick() }
func (m *Middlewares) Initialize(c *Comp) {
	if err := c.Spec.VectorMemModules.Validate(); err != nil {
		panic("cu: VectorMemModules: " + err.Error())
	}
	hasExtraModules := len(c.Spec.VectorMemModules1.Destinations) > 0
	if hasExtraModules {
		if err := c.Spec.VectorMemModules1.Validate(); err != nil {
			panic("cu: VectorMemModules1: " + err.Error())
		}
	}
	if len(c.Ports.VectorMemExtra) != 0 && !hasExtraModules {
		panic("cu: VectorMemExtra requires VectorMemModules1")
	}
	if hasExtraModules && len(c.Ports.VectorMemExtra) != 1 {
		panic(fmt.Sprintf("cu: %s has %d extra vector ports; it needs one",
			c.Name(), len(c.Ports.VectorMemExtra)))
	}
	wantPrefetchPorts := 0
	if c.Spec.InstPrefetchLines > 0 {
		wantPrefetchPorts = 1
	}
	if len(c.Ports.InstPrefetch) != wantPrefetchPorts {
		panic(fmt.Sprintf("cu: %s has %d InstPrefetch ports; it needs one exactly when InstPrefetchLines is positive",
			c.Name(), len(c.Ports.InstPrefetch)))
	}

	cu := &ComputeUnit{comp: c, Decoder: c.Resources.Decoder}
	m.CU = &cuMiddleware{cu: cu}
	if m.Init == nil {
		m.Init = &initHook{}
	}
	cu.initializeUnits()

	for _, fn := range m.Init.callbacks {
		fn(cu)
	}
}

// MiddlewareOf returns the ComputeUnit middleware attached to a timing
// compute-unit component. It is used by external code (e.g., the ISA
// debugger) that needs access to the register files and other complex
// runtime state.
func MiddlewareOf(comp *Comp) *ComputeUnit {
	if comp.Middlewares.CU == nil {
		panic("cu: middleware is not constructed")
	}
	cu := comp.Middlewares.CU.cu
	return cu
}

// DispatcherView adapts a timing ComputeUnit to the interface that the
// command processor's resource pool expects from a dispatchable CU.
type DispatcherView struct {
	CU *Comp
}

// DispatchingPort returns the port that the dispatcher can use to dispatch
// work-groups to the CU.
func (v DispatcherView) DispatchingPort() messaging.RemotePort {
	return v.CU.Ports.Top.AsRemote()
}

// WfPoolSizes returns an array of the numbers of wavefronts that each SIMD
// unit can execute.
func (v DispatcherView) WfPoolSizes() []int {
	sizes := make([]int, numWfPools)
	for i := range sizes {
		sizes[i] = v.CU.Spec.WfPoolSize
	}

	return sizes
}

// VRegCounts returns an array of the numbers of vector registers in each
// SIMD unit.
func (v DispatcherView) VRegCounts() []int {
	return v.CU.Spec.VGPRCounts
}

// SRegCount returns the number of scalar registers in the Compute Unit.
func (v DispatcherView) SRegCount() int {
	return v.CU.Spec.SGPRCount
}

// LDSBytes returns the number of bytes in the LDS of the CU.
func (v DispatcherView) LDSBytes() int {
	return v.CU.Spec.LDSBytes
}

// WavefrontSize returns the number of lanes of a wavefront.
func (v DispatcherView) WavefrontSize() int {
	return v.CU.Spec.WavefrontSize
}

// SGPRAllocationGranularity returns the SGPR allocation quantum per wave.
func (v DispatcherView) SGPRAllocationGranularity() int {
	return v.CU.Spec.SGPRAllocationGranularity
}

// VGPRAllocationGranularity returns the VGPR allocation quantum per wave.
func (v DispatcherView) VGPRAllocationGranularity() int {
	return v.CU.Spec.VGPRAllocationGranularity
}

// LDSAllocationGranularity returns the LDS allocation quantum per work-group.
func (v DispatcherView) LDSAllocationGranularity() int {
	return v.CU.Spec.LDSAllocationGranularity
}

// MaxLDSPerWorkGroup returns the largest LDS allocation allowed for one
// work-group.
func (v DispatcherView) MaxLDSPerWorkGroup() int {
	return v.CU.Spec.MaxLDSPerWorkGroup
}

// MaxBarrierWorkGroups returns the number of multi-wave work-groups that may
// reserve barrier resources concurrently.
func (v DispatcherView) MaxBarrierWorkGroups() int {
	return v.CU.Spec.MaxBarrierWorkGroups
}

// SingleWaveWGBypassBarrier reports whether single-wave work-groups bypass the
// barrier limit.
func (v DispatcherView) SingleWaveWGBypassBarrier() bool {
	return v.CU.Spec.SingleWaveWGBypassBarrier
}

// ArchitectureType returns the target architecture of the compute unit.
func (v DispatcherView) ArchitectureType() arch.Type {
	return v.CU.Spec.ArchitectureType
}
