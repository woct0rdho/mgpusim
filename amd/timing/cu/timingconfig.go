package cu

import "github.com/sarchlab/mgpusim/v5/amd/arch"

// TimingSpec contains the configurable timing behavior of a compute unit.
// The values are architecture-profile defaults, not claims of calibrated
// hardware accuracy.
type TimingSpec struct {
	Frontend     FrontendTimingSpec     `json:"frontend"`
	Scheduler    SchedulerTimingSpec    `json:"scheduler"`
	Branch       BranchTimingSpec       `json:"branch"`
	Scoreboard   ScoreboardTimingSpec   `json:"scoreboard"`
	VALU         VALUTimingSpec         `json:"valu"`
	LDS          LDSTimingSpec          `json:"lds"`
	ScalarMemory ScalarMemoryTimingSpec `json:"scalar_memory"`
	VectorMemory VectorMemoryTimingSpec `json:"vector_memory"`
}

// FrontendTimingSpec configures instruction fetch and decode capacities.
type FrontendTimingSpec struct {
	InstructionBufferByteSize int `json:"instruction_buffer_byte_size"`
	FetchWidth                int `json:"fetch_width"`
	DecodeBufferSize          int `json:"decode_buffer_size"`
}

// SchedulerTimingSpec configures scheduler-local delays and capacities.
type SchedulerTimingSpec struct {
	BarrierBufferSize               int `json:"barrier_buffer_size"`
	StopTickingAfterNoProgress      int `json:"stop_ticking_after_no_progress"`
	WaitCntDepCtrVaVdstLatency      int `json:"waitcnt_depctr_va_vdst_latency"`
	DelayALUVectorDependencyLatency int `json:"delay_alu_vector_dependency_latency"`
}

// BranchTimingSpec configures branch pipeline behavior.
type BranchTimingSpec struct {
	FastWriteback bool `json:"fast_writeback"`
}

// ScoreboardTimingSpec configures dependency tracking and result-ready delays.
type ScoreboardTimingSpec struct {
	Enabled bool `json:"enabled"`

	VGPRCount int `json:"vgpr_count"`
	SGPRCount int `json:"sgpr_count"`

	DefaultVALUResultLatency int `json:"default_valu_result_latency"`
	Int32AddResultLatency    int `json:"int32_add_result_latency"`
	FP64ResultLatency        int `json:"fp64_result_latency"`
	VOPDResultLatency        int `json:"vopd_result_latency"`
	WMMAResultLatency        int `json:"wmma_result_latency"`
	ScalarResultLatency      int `json:"scalar_result_latency"`
	BranchResultLatency      int `json:"branch_result_latency"`
}

// VALUTimingSpec configures vector execution and the provisional overlap rules.
type VALUTimingSpec struct {
	NumSinglePrecisionUnits int `json:"num_single_precision_units"`
	PipelineCapacity        int `json:"pipeline_capacity"`
	WMMALatency             int `json:"wmma_latency"`
	WMMAPeerLoadLatency     int `json:"wmma_peer_load_latency"`

	EnableOutstandingLoadDependentIntAdd bool `json:"enable_outstanding_load_dependent_int_add"`
	PostDepCtrLoadConsumerBonusCount     int  `json:"post_depctr_load_consumer_bonus_count"`
}

// LDSTimingSpec configures the existing bank-conflict timing mechanism.
type LDSTimingSpec struct {
	BankCount     int `json:"bank_count"`
	BankWordBytes int `json:"bank_word_bytes"`
	MaxLatency    int `json:"max_latency"`
}

// ScalarMemoryTimingSpec configures the scalar-memory request queue.
type ScalarMemoryTimingSpec struct {
	ReadBufferSize    int `json:"read_buffer_size"`
	RequestIssueWidth int `json:"request_issue_width"`
}

// VectorMemoryTimingSpec configures CU-local vector-memory pipelines and the
// existing provisional global-load behavior.
type VectorMemoryTimingSpec struct {
	InstructionPipelineStages     int `json:"instruction_pipeline_stages"`
	TransactionPipelineStages     int `json:"transaction_pipeline_stages"`
	TransactionPipelineWidth      int `json:"transaction_pipeline_width"`
	PostInstructionBufferPerSIMD  int `json:"post_instruction_buffer_per_simd"`
	PostTransactionBufferSize     int `json:"post_transaction_buffer_size"`
	InFlightTransactionLimit      int `json:"in_flight_transaction_limit"`
	RequestIssueWidth             int `json:"request_issue_width"`
	ResponseProcessWidth          int `json:"response_process_width"`
	UnderutilizationPenalty       int `json:"underutilization_penalty"`
	GlobalLoadB128Penalty         int `json:"global_load_b128_penalty"`
	GlobalStoreB128Penalty        int `json:"global_store_b128_penalty"`
	GlobalLoadU16Penalty          int `json:"global_load_u16_penalty"`
	GenericGlobalPenalty          int `json:"generic_global_penalty"`
	GlobalLoadB128ResultLatency   int `json:"global_load_b128_result_latency"`
	GlobalLoadB128CompletionDelay int `json:"global_load_b128_completion_delay"`

	EnableGlobalLoadB128HotReload      bool `json:"enable_global_load_b128_hot_reload"`
	GlobalLoadB128HotReloadLatency     int  `json:"global_load_b128_hot_reload_latency"`
	GlobalLoadB128RecentReloadLatency  int  `json:"global_load_b128_recent_reload_latency"`
	GlobalLoadB128RecentReloadMaxInsts int  `json:"global_load_b128_recent_reload_max_insts"`
	EnableGlobalLoadB128PeerModel      bool `json:"enable_global_load_b128_peer_model"`
	GlobalLoadB128PeerWaveLatency      int  `json:"global_load_b128_peer_wave_latency"`
	GlobalLoadB128PeerVMemLatency      int  `json:"global_load_b128_peer_vmem_latency"`
	GlobalLoadB128PeerLoadLatency      int  `json:"global_load_b128_peer_load_latency"`
	GlobalLoadB128PeerInflightLatency  int  `json:"global_load_b128_peer_inflight_latency"`
	GlobalLoadB128WGPOverloadLatency   int  `json:"global_load_b128_wgp_overload_latency"`
	GlobalLoadB128SparseOneSIMDBonus   int  `json:"global_load_b128_sparse_one_simd_bonus"`
	GlobalLoadB128SparseTwoSIMDBonus   int  `json:"global_load_b128_sparse_two_simd_bonus"`
	GlobalLoadB128PeerLookaheadInsts   int  `json:"global_load_b128_peer_lookahead_insts"`
}

// TimingSpecForArchitecture returns the current timing-model defaults for an
// architecture. These values migrate the pre-profile model; calibration is a
// separate step.
func TimingSpecForArchitecture(architectureType arch.Type) TimingSpec {
	cfg := arch.ConfigForType(architectureType)
	spec := commonTimingSpec(cfg)

	if architectureType == arch.RDNA35 {
		spec.Branch.FastWriteback = true
		spec.Scoreboard.Enabled = true
		spec.VALU.EnableOutstandingLoadDependentIntAdd = true
		spec.VALU.WMMAPeerLoadLatency = 112

		vmem := &spec.VectorMemory
		vmem.InstructionPipelineStages = 4
		vmem.GlobalLoadB128Penalty = 12
		vmem.GlobalLoadB128ResultLatency = 11
		vmem.GlobalLoadB128CompletionDelay = 179
		vmem.EnableGlobalLoadB128HotReload = true
		vmem.GlobalLoadB128HotReloadLatency = 8
		vmem.GlobalLoadB128RecentReloadLatency = 3
		vmem.GlobalLoadB128RecentReloadMaxInsts = 16
		vmem.EnableGlobalLoadB128PeerModel = true
		vmem.GlobalLoadB128PeerWaveLatency = 48
		vmem.GlobalLoadB128PeerVMemLatency = 16
		vmem.GlobalLoadB128PeerLoadLatency = 16
		vmem.GlobalLoadB128PeerInflightLatency = 8
		vmem.GlobalLoadB128WGPOverloadLatency = 192
		vmem.GlobalLoadB128SparseOneSIMDBonus = 32
		vmem.GlobalLoadB128SparseTwoSIMDBonus = 13
		vmem.GlobalLoadB128PeerLookaheadInsts = 16
	}

	return spec
}

func (s TimingSpec) mustBeValid() {
	positive := map[string]int{
		"frontend instruction buffer size": s.Frontend.InstructionBufferByteSize,
		"frontend fetch width":             s.Frontend.FetchWidth,
		"decode buffer size":               s.Frontend.DecodeBufferSize,
		"scheduler barrier buffer size":    s.Scheduler.BarrierBufferSize,
		"VALU single-precision units":      s.VALU.NumSinglePrecisionUnits,
		"VALU pipeline capacity":           s.VALU.PipelineCapacity,
		"scoreboard VGPR count":            s.Scoreboard.VGPRCount,
		"scoreboard SGPR count":            s.Scoreboard.SGPRCount,
		"LDS bank count":                   s.LDS.BankCount,
		"LDS bank word bytes":              s.LDS.BankWordBytes,
		"LDS maximum latency":              s.LDS.MaxLatency,
		"scalar-memory read buffer size":   s.ScalarMemory.ReadBufferSize,
		"scalar-memory request width":      s.ScalarMemory.RequestIssueWidth,
		"VMEM instruction stages":          s.VectorMemory.InstructionPipelineStages,
		"VMEM transaction stages":          s.VectorMemory.TransactionPipelineStages,
		"VMEM transaction width":           s.VectorMemory.TransactionPipelineWidth,
		"VMEM instruction buffer size":     s.VectorMemory.PostInstructionBufferPerSIMD,
		"VMEM transaction buffer size":     s.VectorMemory.PostTransactionBufferSize,
		"VMEM in-flight limit":             s.VectorMemory.InFlightTransactionLimit,
		"VMEM request width":               s.VectorMemory.RequestIssueWidth,
		"VMEM response width":              s.VectorMemory.ResponseProcessWidth,
	}

	for name, value := range positive {
		if value <= 0 {
			panic("cu: " + name + " must be positive")
		}
	}
}

func commonTimingSpec(cfg *arch.Config) TimingSpec {
	return TimingSpec{
		Frontend: FrontendTimingSpec{
			InstructionBufferByteSize: 256,
			FetchWidth:                4,
			DecodeBufferSize:          4,
		},
		Scheduler: SchedulerTimingSpec{
			BarrierBufferSize:               16,
			StopTickingAfterNoProgress:      4,
			WaitCntDepCtrVaVdstLatency:      3,
			DelayALUVectorDependencyLatency: 5,
		},
		Scoreboard: ScoreboardTimingSpec{
			VGPRCount:                cfg.NumVGPRsPerLane,
			SGPRCount:                cfg.NumSGPRs,
			DefaultVALUResultLatency: 4,
			Int32AddResultLatency:    5,
			FP64ResultLatency:        8,
			VOPDResultLatency:        2,
			WMMAResultLatency:        32,
			ScalarResultLatency:      2,
			BranchResultLatency:      3,
		},
		VALU: VALUTimingSpec{
			NumSinglePrecisionUnits:          16,
			PipelineCapacity:                 1,
			WMMALatency:                      32,
			PostDepCtrLoadConsumerBonusCount: 5,
		},
		LDS: LDSTimingSpec{
			BankCount:     64,
			BankWordBytes: 4,
			MaxLatency:    64,
		},
		ScalarMemory: ScalarMemoryTimingSpec{
			ReadBufferSize:    16,
			RequestIssueWidth: 4,
		},
		VectorMemory: VectorMemoryTimingSpec{
			InstructionPipelineStages:    6,
			TransactionPipelineStages:    10,
			TransactionPipelineWidth:     1,
			PostInstructionBufferPerSIMD: 4,
			PostTransactionBufferSize:    8,
			InFlightTransactionLimit:     512,
			RequestIssueWidth:            16,
			ResponseProcessWidth:         16,
			UnderutilizationPenalty:      4,
			GlobalLoadB128Penalty:        2,
			GlobalStoreB128Penalty:       2,
			GlobalLoadU16Penalty:         1,
			GenericGlobalPenalty:         1,
		},
	}
}
