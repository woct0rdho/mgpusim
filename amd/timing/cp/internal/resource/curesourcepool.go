package resource

import (
	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
)

// DispatchableCU handles dispatch resource
type DispatchableCU interface {
	// DispatchingPort returns the port that the dispatcher can dispatch workgroups to.
	DispatchingPort() messaging.RemotePort

	// WfPoolSizes returns an array of how many wavefront each wavefront pool
	// can hold. -1 is unlimited.
	WfPoolSizes() []int

	// VRegCounts returns how many vector registers are there in a vector
	// register file. It returns an array as the numbers represent the number of
	// vector registers in each SIMD unit. The size returned by this function
	// must equal to the size from the WfPoolSizes. -1 is unlimited.
	VRegCounts() []int

	// SRegCount returns the number of scalar registers. -1 means unlimited.
	SRegCount() int

	// LDSBytes returns the number of bytes in the LDS storage. -1 is unlimited.
	LDSBytes() int

	// WavefrontSize returns the number of lanes in a wavefront.
	WavefrontSize() int

	// SGPRAllocationGranularity returns the SGPR allocation quantum per wave.
	SGPRAllocationGranularity() int

	// VGPRAllocationGranularity returns the VGPR allocation quantum per wave.
	VGPRAllocationGranularity() int

	// LDSAllocationGranularity returns the LDS allocation quantum per
	// work-group.
	LDSAllocationGranularity() int

	// MaxLDSPerWorkGroup returns the largest LDS allocation allowed for one
	// work-group.
	MaxLDSPerWorkGroup() int

	// MaxBarrierWorkGroups returns the number of multi-wave work-groups that
	// may reserve barrier resources concurrently.
	MaxBarrierWorkGroups() int

	// SingleWaveWGBypassBarrier reports whether single-wave work-groups
	// bypass the barrier limit.
	SingleWaveWGBypassBarrier() bool

	// ArchitectureType returns the target architecture of the CU.
	ArchitectureType() arch.Type
}

// CUResourcePool centralized all the CU resources.
type CUResourcePool interface {
	NumCU() int
	GetCU(i int) CUResource
}

// CUResourcePoolImpl centralizes the resources of CUs.
type CUResourcePoolImpl struct {
	registeredCUs map[messaging.RemotePort]bool
	cus           []CUResource
}

// NewCUResourcePool returns a CUResourcePoll
func NewCUResourcePool() *CUResourcePoolImpl {
	p := &CUResourcePoolImpl{
		registeredCUs: make(map[messaging.RemotePort]bool),
	}
	return p
}

// NumCU returns the total number of Compute Units.
func (p *CUResourcePoolImpl) NumCU() int {
	return len(p.cus)
}

// GetCU returns the i-th CU.
func (p *CUResourcePoolImpl) GetCU(i int) CUResource {
	return p.cus[i]
}

// RegisterCU puts the CU's resources into the resource pool.
func (p *CUResourcePoolImpl) RegisterCU(cu DispatchableCU) {
	if _, found := p.registeredCUs[cu.DispatchingPort()]; found {
		return
	}

	state := &CUState{Reserved: make(map[uint64][]WfLocation)}
	r := &CUResourceImpl{state: func() *CUState { return state }}

	r.config.Port = cu.DispatchingPort()
	r.state().FreeWavefronts = cu.WfPoolSizes()
	p.createSRegMask(r, cu)
	p.createVRegMasks(r, cu)
	p.createLDSMask(r, cu)

	p.cus = append(p.cus, r)
	p.registeredCUs[cu.DispatchingPort()] = true
}

func (p *CUResourcePoolImpl) createSRegMask(
	r *CUResourceImpl,
	u DispatchableCU,
) {
	r.config.ScalarCount = u.SRegCount()
	r.config.ScalarGranularity = u.SGPRAllocationGranularity()
	if r.config.ScalarGranularity <= 0 {
		r.config.ScalarGranularity = 16
	}

	if r.config.ScalarCount < 0 {
		r.state().Scalar = Mask{Unlimited: true}
		return
	}

	r.state().Scalar = newResourceMask(
		p.unitsForCount(r.config.ScalarCount, r.config.ScalarGranularity))
}

func (p *CUResourcePoolImpl) createVRegMasks(
	r *CUResourceImpl,
	u DispatchableCU,
) {
	r.config.VectorCounts = u.VRegCounts()
	r.config.VectorGranularity = u.VGPRAllocationGranularity()
	if r.config.VectorGranularity <= 0 {
		r.config.VectorGranularity = 4
	}
	r.config.WavefrontLanes = u.WavefrontSize()
	if r.config.WavefrontLanes <= 0 {
		r.config.WavefrontLanes = 64
	}

	for i := 0; i < len(r.config.VectorCounts); i++ {
		if r.config.VectorCounts[i] < 0 {
			r.state().Vector = append(r.state().Vector, Mask{Unlimited: true})
			continue
		}

		unit := r.config.VectorGranularity * r.config.WavefrontLanes
		r.state().Vector = append(r.state().Vector,
			newResourceMask(p.unitsForCount(r.config.VectorCounts[i], unit)))
	}
}

func (p *CUResourcePoolImpl) createLDSMask(
	r *CUResourceImpl,
	u DispatchableCU,
) {
	r.config.LDSCapacity = u.LDSBytes()
	r.config.LDSGranularity = u.LDSAllocationGranularity()
	if r.config.LDSGranularity <= 0 {
		r.config.LDSGranularity = 256
	}
	r.config.LDSWorkGroupLimit = u.MaxLDSPerWorkGroup()
	r.config.BarrierWorkGroupLimit = u.MaxBarrierWorkGroups()
	r.config.SingleWaveBypass = u.SingleWaveWGBypassBarrier()
	r.config.Architecture = u.ArchitectureType()
	r.config.SIMDAllocationOrder = simdAllocationOrder(
		u.ArchitectureType(), len(u.WfPoolSizes()))

	if r.config.LDSCapacity < 0 {
		r.state().LDS = Mask{Unlimited: true}
		r.config.LDSWorkGroupLimit = 0
		return
	}

	if r.config.LDSWorkGroupLimit == 0 ||
		r.config.LDSCapacity < r.config.LDSWorkGroupLimit {
		r.config.LDSWorkGroupLimit = r.config.LDSCapacity
	}

	r.state().LDS = newResourceMask(
		p.unitsForCount(r.config.LDSCapacity, r.config.LDSGranularity))
}

// unitsForCount returns the number of allocation units needed to hold count,
// rounding up so that a capacity is never reported as smaller than it is.
func (p *CUResourcePoolImpl) unitsForCount(count, granularity int) int {
	if count%granularity == 0 {
		return count / granularity
	}

	return count/granularity + 1
}

func simdAllocationOrder(archType arch.Type, simdCount int) []int {
	order := make([]int, simdCount)
	for i := range order {
		order[i] = i
	}

	if archType == arch.RDNA35 && simdCount == 4 {
		return []int{0, 2, 1, 3}
	}

	return order
}
