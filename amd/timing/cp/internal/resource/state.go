package resource

import (
	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
)

// CUConfig describes one CU's immutable dispatch destination and capacities.
type CUConfig struct {
	Port                  messaging.RemotePort `json:"port"`
	WavefrontPools        []int                `json:"wavefront_pools"`
	ScalarCount           int                  `json:"scalar_count"`
	VectorCounts          []int                `json:"vector_counts"`
	LDSCapacity           int                  `json:"lds_bytes"`
	ScalarGranularity     int                  `json:"scalar_granularity"`
	VectorGranularity     int                  `json:"vector_granularity"`
	LDSGranularity        int                  `json:"lds_granularity"`
	WavefrontLanes        int                  `json:"wavefront_lanes"`
	LDSWorkGroupLimit     int                  `json:"lds_work_group_limit"`
	BarrierWorkGroupLimit int                  `json:"barrier_work_group_limit"`
	SingleWaveBypass      bool                 `json:"single_wave_bypass"`
	Architecture          arch.Type            `json:"architecture"`
	SIMDAllocationOrder   []int                `json:"simd_allocation_order"`
}

func (c CUConfig) DispatchingPort() messaging.RemotePort { return c.Port }
func (c CUConfig) WfPoolSizes() []int                    { return append([]int(nil), c.WavefrontPools...) }
func (c CUConfig) VRegCounts() []int                     { return append([]int(nil), c.VectorCounts...) }
func (c CUConfig) SRegCount() int                        { return c.ScalarCount }
func (c CUConfig) LDSBytes() int                         { return c.LDSCapacity }
func (c CUConfig) WavefrontSize() int                    { return c.WavefrontLanes }
func (c CUConfig) SGPRAllocationGranularity() int        { return c.ScalarGranularity }
func (c CUConfig) VGPRAllocationGranularity() int        { return c.VectorGranularity }
func (c CUConfig) LDSAllocationGranularity() int         { return c.LDSGranularity }
func (c CUConfig) MaxLDSPerWorkGroup() int               { return c.LDSWorkGroupLimit }
func (c CUConfig) MaxBarrierWorkGroups() int             { return c.BarrierWorkGroupLimit }
func (c CUConfig) SingleWaveWGBypassBarrier() bool       { return c.SingleWaveBypass }
func (c CUConfig) ArchitectureType() arch.Type           { return c.Architecture }

// DescribeCU copies the topology and capacities from a CU during assembly.
func DescribeCU(c DispatchableCU) CUConfig {
	return CUConfig{Port: c.DispatchingPort(),
		WavefrontPools:            append([]int(nil), c.WfPoolSizes()...),
		ScalarCount:               c.SRegCount(),
		VectorCounts:              append([]int(nil), c.VRegCounts()...),
		LDSCapacity:               c.LDSBytes(),
		ScalarGranularity:         c.SGPRAllocationGranularity(),
		VectorGranularity:         c.VGPRAllocationGranularity(),
		LDSGranularity:            c.LDSAllocationGranularity(),
		WavefrontLanes:            c.WavefrontSize(),
		LDSWorkGroupLimit:         c.MaxLDSPerWorkGroup(),
		BarrierWorkGroupLimit:     c.MaxBarrierWorkGroups(),
		SingleWaveBypass:          c.SingleWaveWGBypassBarrier(),
		Architecture:              c.ArchitectureType(),
		SIMDAllocationOrder:       simdAllocationOrder(c.ArchitectureType(), len(c.WfPoolSizes())),
	}
}

// CUState is the sole owner of occupancy and work-group reservations.
type CUState struct {
	FreeWavefronts []int
	Scalar, LDS    Mask
	Vector         []Mask
	NextSIMD       int
	Reserved       map[uint64][]WfLocation
	// VGPRFreed records wavefront UIDs whose physical VGPRs were released
	// early via s_sendmsg(MSG_DEALLOC_VGPRS) before work-group completion.
	VGPRFreed map[uint64]bool
	// BarrierReserved counts the reserved multi-wave work-groups.
	BarrierReserved int
}

// Bind builds immutable views that resolve the current component State on each access.
func Bind(config []CUConfig, state func() *[]CUState) *CUResourcePoolImpl {
	p := &CUResourcePoolImpl{}
	for i, c := range config {
		index := i
		p.cus = append(p.cus, &CUResourceImpl{config: c, state: func() *CUState { return &(*state())[index] }})
	}
	return p
}

// InitialState allocates reservation data once during component initialization.
func InitialState(config []CUConfig) []CUState {
	p := NewCUResourcePool()
	seen := make(map[messaging.RemotePort]bool)
	for _, c := range config {
		if c.Port == "" || seen[c.Port] {
			panic("cp: CU destinations must be nonempty and unique")
		}
		seen[c.Port] = true
		if len(c.WavefrontPools) == 0 || len(c.WavefrontPools) != len(c.VectorCounts) {
			panic("cp: CU wavefront and vector capacities must have equal positive SIMD counts")
		}
		p.RegisterCU(c)
	}
	out := make([]CUState, len(p.cus))
	for i, c := range p.cus {
		out[i] = *c.(*CUResourceImpl).state()
	}
	return out
}
