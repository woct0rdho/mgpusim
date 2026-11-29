package resource

import (
	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/mgpusim/v5/amd/kernels"
)

// CUResourceImpl implements CUResource
type CUResourceImpl struct {
	config CUConfig
	state  func() *CUState
}

// DispatchingPort returns the port that the dispatcher send message to.
func (r *CUResourceImpl) DispatchingPort() messaging.RemotePort {
	return r.config.Port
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
		locations[i].WavefrontID = wf.UID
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
	granularity := r.config.ScalarGranularity
	if granularity <= 0 {
		granularity = 16
	}
	required := r.unitsOccupy(int(co.WFSgprCount), granularity)

	for i := range wg.Wavefronts {
		location := &locations[i]
		offset, ok := r.state().Scalar.nextRegion(required, allocStatusFree)
		if !ok {
			return false
		}
		location.SGPROffset = offset * granularity * 4 // 4 bytes per reg
		r.state().Scalar.setStatus(offset, required, allocStatusToReserve)
	}

	return true
}

func (r *CUResourceImpl) withinBarrierLimitation(wg *kernels.WorkGroup) bool {
	if r.config.BarrierWorkGroupLimit <= 0 {
		return true
	}

	if !r.wgNeedsBarrierResource(wg) {
		return true
	}

	return r.state().BarrierReserved < r.config.BarrierWorkGroupLimit
}

func (r *CUResourceImpl) wgNeedsBarrierResource(wg *kernels.WorkGroup) bool {
	if len(wg.Wavefronts) <= 1 && r.config.SingleWaveBypass {
		return false
	}

	return true
}

func (r *CUResourceImpl) withinLDSLimitation(
	wg *kernels.WorkGroup,
	locations []WfLocation,
) bool {
	co := wg.CodeObject
	if r.config.LDSWorkGroupLimit > 0 &&
		int(co.GroupSegmentByteSize) > r.config.LDSWorkGroupLimit {
		return false
	}

	granularity := r.config.LDSGranularity
	if granularity <= 0 {
		granularity = 256
	}
	required := r.unitsOccupy(int(co.GroupSegmentByteSize), granularity)
	offset, ok := r.state().LDS.nextRegion(required, allocStatusFree)
	if !ok {
		return false
	}

	for i := range wg.Wavefronts {
		location := &locations[i]
		location.LDSOffset = offset * granularity
	}

	r.state().LDS.setStatus(offset, required, allocStatusToReserve)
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
	vgprToUse := make([]int, len(r.state().FreeWavefronts))
	wfPoolEntryUsed := make([]int, len(r.state().FreeWavefronts))
	co := wg.CodeObject
	granularity := r.config.VectorGranularity
	if granularity <= 0 {
		granularity = 4
	}

	for i := range wg.Wavefronts {
		location := &locations[i]
		firstSIMDTested := r.state().NextSIMD
		firstTry := true
		found := false
		required := r.unitsOccupy(int(co.WIVgprCount), granularity)

		for firstTry || r.state().NextSIMD != firstSIMDTested {
			firstTry = false
			simdID := r.simdIDAtAllocationIndex(r.state().NextSIMD)
			offset, ok := r.state().Vector[simdID].
				nextRegion(required, allocStatusFree)

			if ok && r.state().FreeWavefronts[simdID]-wfPoolEntryUsed[simdID] > 0 {
				found = true
				vgprToUse[simdID] += required
				wfPoolEntryUsed[simdID]++
				location.SIMDID = simdID
				location.VGPROffset = offset * granularity * 4 // 4 bytes per register
				r.state().Vector[simdID].setStatus(offset, required,
					allocStatusToReserve)
			}

			r.state().NextSIMD++
			if r.state().NextSIMD >= len(r.state().FreeWavefronts) {
				r.state().NextSIMD = 0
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

// simdIDAtAllocationIndex maps the round-robin allocation cursor to a SIMD
// through the architecture's allocation order.
func (r *CUResourceImpl) simdIDAtAllocationIndex(index int) int {
	order := r.config.SIMDAllocationOrder
	if len(order) != len(r.state().FreeWavefronts) || len(order) == 0 {
		return index
	}

	if index < 0 || index >= len(order) {
		return index
	}

	return order[index]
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
		r.state().FreeWavefronts[location.SIMDID]--
	}

	if r.wgNeedsBarrierResource(wg) {
		r.state().BarrierReserved++
	}

	r.state().Scalar.convertStatus(allocStatusToReserve, allocStatusReserved)
	r.state().LDS.convertStatus(allocStatusToReserve, allocStatusReserved)
	for i := 0; i < len(r.state().FreeWavefronts); i++ {
		r.state().Vector[i].convertStatus(allocStatusToReserve, allocStatusReserved)
	}

	r.neverReserveTwice(wg)
	r.state().Reserved[wg.UID] = locations
}

func (r *CUResourceImpl) neverReserveTwice(wg *kernels.WorkGroup) {
	if _, found := r.state().Reserved[wg.UID]; found {
		panic("reserving a work-group twice")
	}
}

func (r *CUResourceImpl) clearTempReservation(wg *kernels.WorkGroup) {
	r.state().Scalar.convertStatus(allocStatusToReserve, allocStatusFree)
	r.state().LDS.convertStatus(allocStatusToReserve, allocStatusFree)
	for i := 0; i < len(r.state().FreeWavefronts); i++ {
		r.state().Vector[i].convertStatus(allocStatusToReserve, allocStatusFree)
	}
}

// FreeResourcesForWG marks all the resources used by a work-group available.
func (r *CUResourceImpl) FreeResourcesForWG(wg *kernels.WorkGroup) {
	locations, found := r.state().Reserved[wg.UID]
	if !found {
		panic("work-group not found")
	}

	co := wg.CodeObject
	ldsGranularity := r.config.LDSGranularity
	if ldsGranularity <= 0 {
		ldsGranularity = 256
	}
	sgprGranularity := r.config.ScalarGranularity
	if sgprGranularity <= 0 {
		sgprGranularity = 16
	}
	vgprGranularity := r.config.VectorGranularity
	if vgprGranularity <= 0 {
		vgprGranularity = 4
	}
	for _, location := range locations {
		r.state().FreeWavefronts[location.SIMDID]++

		ldsUnits := r.unitsOccupy(int(co.GroupSegmentByteSize),
			ldsGranularity)
		r.state().LDS.setStatus(location.LDSOffset/ldsGranularity, ldsUnits,
			allocStatusFree)

		sgprUnits := r.unitsOccupy(int(co.WFSgprCount), sgprGranularity)
		r.state().Scalar.setStatus(location.SGPROffset/4/sgprGranularity,
			sgprUnits, allocStatusFree)

		vgprUnits := r.unitsOccupy(int(co.WIVgprCount), vgprGranularity)
		r.state().Vector[location.SIMDID].setStatus(
			location.VGPROffset/4/vgprGranularity, vgprUnits,
			allocStatusFree)
	}

	if r.wgNeedsBarrierResource(wg) {
		r.state().BarrierReserved--
	}

	delete(r.state().Reserved, wg.UID)
}
