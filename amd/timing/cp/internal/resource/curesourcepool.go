package resource

import (
	"github.com/sarchlab/akita/v5/messaging"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/kernels"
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

	// WavefrontSize returns the number of lanes in a wavefront.
	WavefrontSize() int

	// SRegCount returns the number of scalar registers. -1 means unlimited.
	SRegCount() int

	// LDSBytes returns the number of bytes in the LDS storage. -1 is unlimited.
	LDSBytes() int

	// SGPRAllocationGranularity returns the SGPR allocation quantum per wave.
	SGPRAllocationGranularity() int

	// VGPRAllocationGranularity returns the VGPR allocation quantum per wave.
	VGPRAllocationGranularity() int

	// LDSAllocationGranularity returns the LDS allocation quantum per work-group.
	LDSAllocationGranularity() int

	// MaxLDSPerWorkGroup returns the largest LDS allocation allowed for one work-group.
	MaxLDSPerWorkGroup() int

	// MaxBarrierWorkGroups returns the number of multi-wave work-groups that may
	// reserve barrier resources concurrently.
	MaxBarrierWorkGroups() int

	// SingleWaveWGBypassBarrier reports whether single-wave work-groups bypass the barrier limit.
	SingleWaveWGBypassBarrier() bool

	// ArchitectureType returns the target architecture associated with the CU.
	ArchitectureType() arch.Type
}

// CUResourcePool centralized all the CU resources.
type CUResourcePool interface {
	NumCU() int
	GetCU(i int) CUResource
	RegisterCU(cu DispatchableCU)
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

	r := &CUResourceImpl{
		reservedWGs: make(map[*kernels.WorkGroup][]WfLocation),
	}

	r.port = cu.DispatchingPort()
	r.simdAllocationOrder = simdAllocationOrder(cu.ArchitectureType(), len(cu.WfPoolSizes()))
	r.wfPoolFreeCount = cu.WfPoolSizes()
	r.maxBarrierWorkGroups = cu.MaxBarrierWorkGroups()
	r.singleWaveWGBypassBarrier = cu.SingleWaveWGBypassBarrier()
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
	r.sregCount = u.SRegCount()
	r.sregGranularity = u.SGPRAllocationGranularity()
	if r.sregGranularity == 0 {
		r.sregGranularity = 16
	}

	if r.sregCount < 0 {
		r.sregMask = &unlimitedResourceMask{}
		return
	}

	r.sregMask = newResourceMask(
		p.unitsForCount(r.sregCount, r.sregGranularity),
	)
}

func (p *CUResourcePoolImpl) createVRegMasks(
	r *CUResourceImpl,
	u DispatchableCU,
) {
	r.vregCounts = u.VRegCounts()
	r.vregGranularity = u.VGPRAllocationGranularity()
	if r.vregGranularity == 0 {
		r.vregGranularity = 4
	}
	wavefrontSize := u.WavefrontSize()
	if wavefrontSize <= 0 {
		wavefrontSize = 64
	}

	for i := 0; i < len(r.vregCounts); i++ {
		if r.vregCounts[i] < 0 {
			r.vregMasks = append(r.vregMasks, &unlimitedResourceMask{})
			continue
		}

		r.vregMasks = append(r.vregMasks,
			newResourceMask(
				p.unitsForCount(
					r.vregCounts[i],
					r.vregGranularity*wavefrontSize,
				),
			),
		)
	}
}

func (p *CUResourcePoolImpl) createLDSMask(
	r *CUResourceImpl,
	u DispatchableCU,
) {
	r.ldsByteSize = u.LDSBytes()
	r.ldsGranularity = u.LDSAllocationGranularity()
	if r.ldsGranularity == 0 {
		r.ldsGranularity = 256
	}
	r.maxWGByteSize = u.MaxLDSPerWorkGroup()

	if r.ldsByteSize < 0 {
		r.ldsMask = &unlimitedResourceMask{}
		r.maxWGByteSize = 0
		return
	}

	if r.maxWGByteSize == 0 || r.ldsByteSize < r.maxWGByteSize {
		r.maxWGByteSize = r.ldsByteSize
	}

	r.ldsMask = newResourceMask(
		p.unitsForCount(r.ldsByteSize, r.ldsGranularity),
	)
}

func (p *CUResourcePoolImpl) unitsForCount(
	count, granularity int,
) int {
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
