package resource

import (
	"sync"

	"github.com/sarchlab/akita/v5/messaging"
	"github.com/sarchlab/mgpusim/v5/amd/kernels"
)

// CUResourceImpl implements CUResource
type CUResourceImpl struct {
	sync.Mutex

	port messaging.RemotePort

	wfPoolFreeCount []int

	sregCount       int
	sregGranularity int
	sregMask        resourceMask

	vregCounts      []int
	vregGranularity int
	vregMasks       []resourceMask

	ldsByteSize    int
	ldsGranularity int
	maxWGByteSize  int
	ldsMask        resourceMask

	maxBarrierWorkGroups      int
	reservedBarrierWorkGroups int
	singleWaveWGBypassBarrier bool

	nextSIMD            int
	simdAllocationOrder []int
	reservedWGs         map[*kernels.WorkGroup][]WfLocation
}

// DispatchingPort returns the port that the dispatcher send message to.
func (r *CUResourceImpl) DispatchingPort() messaging.RemotePort {
	return r.port
}

// ReserveResourceForWG checks if there is space to hold the work-group. If so,
// this function reserves the resouces for the work-group and returns how the
// resources are allocated.
func (r *CUResourceImpl) ReserveResourceForWG(wg *kernels.WorkGroup) (
	locations []WfLocation,
	ok bool,
) {
	ok = true
	locations = make([]WfLocation, len(wg.Wavefronts))

	for i, wf := range wg.Wavefronts {
		locations[i].Wavefront = wf
	}

	if !r.withinSGPRLimitation(wg, locations) {
		ok = false
	}

	if ok && !r.withinBarrierLimitation(wg) {
		ok = false
	}

	if ok && !r.withinLDSLimitation(wg, locations) {
		ok = false
	}

	if ok && !r.matchWfWithSIMDs(wg, locations) {
		ok = false
	}

	if ok {
		r.reserveResources(wg, locations)
		return locations, true
	}

	r.clearTempReservation(wg)
	return nil, ok
}

func (r *CUResourceImpl) withinSGPRLimitation(
	wg *kernels.WorkGroup,
	locations []WfLocation,
) bool {
	co := wg.CodeObject
	required := r.unitsOccupy(int(co.WFSgprCount), r.sregGranularity)

	for i := range wg.Wavefronts {
		location := &locations[i]
		offset, ok := r.sregMask.nextRegion(required, allocStatusFree)
		if !ok {
			return false
		}
		location.SGPROffset = offset * r.sregGranularity * 4
		r.sregMask.setStatus(offset, required, allocStatusToReserve)
	}

	return true
}

func (r *CUResourceImpl) withinBarrierLimitation(wg *kernels.WorkGroup) bool {
	if r.maxBarrierWorkGroups <= 0 {
		return true
	}

	if !r.wgNeedsBarrierResource(wg) {
		return true
	}

	return r.reservedBarrierWorkGroups < r.maxBarrierWorkGroups
}

func (r *CUResourceImpl) withinLDSLimitation(
	wg *kernels.WorkGroup,
	locations []WfLocation,
) bool {
	co := wg.CodeObject
	if r.maxWGByteSize > 0 && int(co.GroupSegmentByteSize) > r.maxWGByteSize {
		return false
	}

	required := r.unitsOccupy(int(co.GroupSegmentByteSize), r.ldsGranularity)
	offset, ok := r.ldsMask.nextRegion(required, allocStatusFree)
	if !ok {
		return false
	}

	for i := range wg.Wavefronts {
		location := &locations[i]
		location.LDSOffset = offset * r.ldsGranularity
	}

	r.ldsMask.setStatus(offset, required, allocStatusToReserve)
	return true
}

// Maps the wfs of a work-group to the SIMDs in the compute unit
// This function sets the value of req.WfDispatchMap, to keep the information
// about which SIMD should a wf dispatch to. This function also returns
// a boolean value for if the matching is successful.
func (r *CUResourceImpl) matchWfWithSIMDs(
	wg *kernels.WorkGroup,
	locations []WfLocation,
) bool {
	vgprToUse := make([]int, len(r.wfPoolFreeCount))
	wfPoolEntryUsed := make([]int, len(r.wfPoolFreeCount))
	co := wg.CodeObject

	for i := range wg.Wavefronts {
		location := &locations[i]
		firstSIMDTested := r.nextSIMD
		firstTry := true
		found := false
		required := r.unitsOccupy(int(co.WIVgprCount), r.vregGranularity)

		for firstTry || r.nextSIMD != firstSIMDTested {
			firstTry = false
			simdID := r.simdIDAtAllocationIndex(r.nextSIMD)
			offset, ok := r.vregMasks[simdID].
				nextRegion(required, allocStatusFree)

			if ok && r.wfPoolFreeCount[simdID]-wfPoolEntryUsed[simdID] > 0 {
				found = true
				vgprToUse[simdID] += required
				wfPoolEntryUsed[simdID]++
				location.SIMDID = simdID
				location.VGPROffset = offset * r.vregGranularity * 4 //  4 bytes per register
				r.vregMasks[simdID].setStatus(offset, required,
					allocStatusToReserve)
			}

			r.nextSIMD++
			if r.nextSIMD >= len(r.wfPoolFreeCount) {
				r.nextSIMD = 0
			}

			if found {
				break
			}
		}

		if !found {
			return false
		}
	}

	return true
}

func (r *CUResourceImpl) simdIDAtAllocationIndex(index int) int {
	if len(r.simdAllocationOrder) != len(r.wfPoolFreeCount) || len(r.simdAllocationOrder) == 0 {
		return index
	}

	if index < 0 || index >= len(r.simdAllocationOrder) {
		return index
	}

	return r.simdAllocationOrder[index]
}

func (r *CUResourceImpl) unitsOccupy(amount, granularity int) int {
	if amount%granularity == 0 {
		return amount / granularity
	}
	return amount/granularity + 1
}

func (r *CUResourceImpl) reserveResources(
	wg *kernels.WorkGroup,
	locations []WfLocation,
) {
	for _, location := range locations {
		r.wfPoolFreeCount[location.SIMDID]--
	}

	if r.wgNeedsBarrierResource(wg) {
		r.reservedBarrierWorkGroups++
	}

	r.sregMask.convertStatus(allocStatusToReserve, allocStatusReserved)
	r.ldsMask.convertStatus(allocStatusToReserve, allocStatusReserved)
	for i := 0; i < len(r.wfPoolFreeCount); i++ {
		r.vregMasks[i].convertStatus(allocStatusToReserve, allocStatusReserved)
	}

	r.neverReserveTwice(wg)
	r.reservedWGs[wg] = locations
}

func (r *CUResourceImpl) neverReserveTwice(wg *kernels.WorkGroup) {
	if _, found := r.reservedWGs[wg]; found {
		panic("reserving a work-group twice")
	}
}

func (r *CUResourceImpl) clearTempReservation(wg *kernels.WorkGroup) {
	r.sregMask.convertStatus(allocStatusToReserve, allocStatusFree)
	r.ldsMask.convertStatus(allocStatusToReserve, allocStatusFree)
	for i := 0; i < len(r.wfPoolFreeCount); i++ {
		r.vregMasks[i].convertStatus(allocStatusToReserve, allocStatusFree)
	}
}

// FreeResourcesForWG marks all the resources used by a work-group available.
func (r *CUResourceImpl) FreeResourcesForWG(wg *kernels.WorkGroup) {
	locations, found := r.reservedWGs[wg]
	if !found {
		panic("work-group not found")
	}

	co := wg.CodeObject
	for _, location := range locations {
		r.wfPoolFreeCount[location.SIMDID]++

		ldsUnits := r.unitsOccupy(int(co.GroupSegmentByteSize),
			r.ldsGranularity)
		r.ldsMask.setStatus(location.LDSOffset/r.ldsGranularity, ldsUnits,
			allocStatusFree)

		sgprUnits := r.unitsOccupy(int(co.WFSgprCount), r.sregGranularity)
		r.sregMask.setStatus(location.SGPROffset/4/r.sregGranularity,
			sgprUnits, allocStatusFree)

		vgprUnits := r.unitsOccupy(int(co.WIVgprCount), r.vregGranularity)
		r.vregMasks[location.SIMDID].setStatus(
			location.VGPROffset/4/r.vregGranularity, vgprUnits,
			allocStatusFree)
	}

	if r.wgNeedsBarrierResource(wg) {
		r.reservedBarrierWorkGroups--
	}

	delete(r.reservedWGs, wg)
}

func (r *CUResourceImpl) wgNeedsBarrierResource(wg *kernels.WorkGroup) bool {
	if len(wg.Wavefronts) <= 1 && r.singleWaveWGBypassBarrier {
		return false
	}

	return true
}
