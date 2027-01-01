package resource

import (
	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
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

	if ok && !r.withinBarrierLimitation(wg) {
		ok = false
	}

	if ok && r.isCUWorkgroup(wg) {
		if !r.withinSGPRLimitation(wg, locations) {
			ok = false
		}
		if ok && !r.matchCUWorkgroup(wg, locations) {
			ok = false
		}
	} else {
		if ok && !r.withinSGPRLimitation(wg, locations) {
			ok = false
		}
		if ok && !r.withinLDSLimitation(wg, locations) {
			ok = false
		}
		if ok && !r.matchWfWithSIMDs(wg, locations) {
			ok = false
		}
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
func (r *CUResourceImpl) matchWfWithSIMDsRDNA35(
	wg *kernels.WorkGroup,
	locations []WfLocation,
	wfPoolEntryUsed []int,
	required, granularity int,
) bool {
	// On RDNA 3.5 WGP-mode SPI, a work-group's waves distribute strictly
	// round-robin across SIMDAllocationOrder (0, 2, 1, 3) so every SIMD
	// receives an equal share (e.g. 4 waves/SIMD for wg=512, even under
	// early MSG_DEALLOC_VGPRS release; gfx1151 Study 2B).
	numSIMDs := len(r.state().FreeWavefronts)
	start := r.state().NextSIMD % numSIMDs
	for i := range wg.Wavefronts {
		simdID := r.simdIDAtAllocationIndex((start + i) % numSIMDs)
		offset, ok := r.state().Vector[simdID].nextRegion(required, allocStatusFree)
		if !ok || r.state().FreeWavefronts[simdID]-wfPoolEntryUsed[simdID] <= 0 {
			return false
		}
		wfPoolEntryUsed[simdID]++
		locations[i].SIMDID = simdID
		locations[i].VGPROffset = offset * granularity * 4
		r.state().Vector[simdID].setStatus(offset, required, allocStatusToReserve)
	}
	r.state().NextSIMD = (start + len(wg.Wavefronts)) % numSIMDs
	return true
}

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
	required := r.unitsOccupy(int(co.WIVgprCount), granularity)

	if r.config.Architecture == arch.RDNA35 && len(r.state().FreeWavefronts) > 0 {
		return r.matchWfWithSIMDsRDNA35(wg, locations, wfPoolEntryUsed, required, granularity)
	}

	for i := range wg.Wavefronts {
		location := &locations[i]
		firstSIMDTested := r.state().NextSIMD
		firstTry := true
		found := false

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

func (r *CUResourceImpl) isCUWorkgroup(wg *kernels.WorkGroup) bool {
	if r.config.Architecture != arch.RDNA35 || len(r.state().FreeWavefronts) != 4 {
		return false
	}
	co := wg.CodeObject
	return co != nil && co.KernelCodeObjectMeta != nil && co.CUWorkgroupMode
}

// matchCUWorkgroup places a CU-mode workgroup entirely on one of the two
// physical CU halves of the WGP (two SIMDs and one 64 KiB LDS partition).
//
//nolint:funlen // CU-half placement computes VGPR ranges and rollback together.
func (r *CUResourceImpl) matchCUWorkgroup(
	wg *kernels.WorkGroup,
	locations []WfLocation,
) bool {
	co := wg.CodeObject
	granularity := r.config.LDSGranularity
	if granularity <= 0 {
		granularity = 1024
	}
	requiredLDS := r.unitsOccupy(int(co.GroupSegmentByteSize), granularity)
	halfUnits := len(r.state().LDS.Bits) / 2
	if halfUnits == 0 || requiredLDS > halfUnits {
		return false
	}
	vgprGranularity := r.config.VectorGranularity
	if vgprGranularity <= 0 {
		vgprGranularity = 4
	}
	requiredVGPR := r.unitsOccupy(int(co.WIVgprCount), vgprGranularity)
	order := r.config.SIMDAllocationOrder
	if len(order) != 4 {
		order = []int{0, 1, 2, 3}
	}
	type placed struct {
		simd, offset, units int
	}
	halfOrder := []int{0, 1}
	c0, c1 := r.reservedCUsInHalf(halfUnits)
	if c1 < c0 {
		halfOrder = []int{1, 0}
	}
	for _, half := range halfOrder {
		startUnit, ok := r.state().LDS.nextRegionRange(
			half*halfUnits, (half+1)*halfUnits, requiredLDS, allocStatusFree)
		if !ok {
			continue
		}
		simds := []int{order[2*half], order[2*half+1]}
		usedWf := map[int]int{}
		var allocations []placed
		failed := false
		for i := range locations {
			simd := simds[i%len(simds)]
			if usedWf[simd] >= r.state().FreeWavefronts[simd] {
				failed = true
				break
			}
			offset, ok := r.state().Vector[simd].nextRegion(
				requiredVGPR, allocStatusFree)
			if !ok {
				failed = true
				break
			}
			r.state().Vector[simd].setStatus(
				offset, requiredVGPR, allocStatusToReserve)
			allocations = append(allocations, placed{
				simd: simd, offset: offset, units: requiredVGPR,
			})
			usedWf[simd]++
			locations[i].SIMDID = simd
			locations[i].VGPROffset = offset * vgprGranularity * 4
			locations[i].LDSOffset = startUnit * granularity
		}
		if failed {
			for _, a := range allocations {
				r.state().Vector[a.simd].setStatus(a.offset, a.units, allocStatusFree)
			}
			continue
		}
		r.state().LDS.setStatus(startUnit, requiredLDS, allocStatusToReserve)
		return true
	}
	return false
}

// reservedCUsInHalf counts reserved work-groups whose LDS assignment lies in
// each 64 KiB CU half.
func (r *CUResourceImpl) reservedCUsInHalf(halfUnits int) (int, int) {
	var counts [2]int
	for _, locations := range r.state().Reserved {
		if len(locations) == 0 || halfUnits == 0 {
			continue
		}
		// Find which half the allocation starts in. Locations of one
		// work-group share the same LDSOffset.
		off := locations[0].LDSOffset
		half := 0
		if lsu := r.config.LDSGranularity; lsu > 0 && off/lsu >= halfUnits {
			half = 1
		}
		counts[half]++
	}
	return counts[0], counts[1]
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

// FreeWaveVGPRs releases only the physical VGPR allocation of one wavefront
// in a still-resident work-group (RDNA 3.5 s_sendmsg(MSG_DEALLOC_VGPRS)),
// leaving its wave slot, SGPRs, LDS, and barrier reservation intact until
// work-group completion.
func (r *CUResourceImpl) FreeWaveVGPRs(wg *kernels.WorkGroup, wfUID uint64) {
	locations, found := r.state().Reserved[wg.UID]
	if !found || r.state().VGPRFreed[wfUID] {
		return
	}
	vgprGranularity := r.config.VectorGranularity
	if vgprGranularity <= 0 {
		vgprGranularity = 4
	}
	vgprUnits := r.unitsOccupy(int(wg.CodeObject.WIVgprCount), vgprGranularity)
	for _, location := range locations {
		if location.WavefrontID != wfUID {
			continue
		}
		r.state().Vector[location.SIMDID].setStatus(
			location.VGPROffset/4/vgprGranularity, vgprUnits,
			allocStatusFree)
		if r.state().VGPRFreed == nil {
			r.state().VGPRFreed = make(map[uint64]bool)
		}
		r.state().VGPRFreed[wfUID] = true
		return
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

		if !r.state().VGPRFreed[location.WavefrontID] {
			vgprUnits := r.unitsOccupy(int(co.WIVgprCount), vgprGranularity)
			r.state().Vector[location.SIMDID].setStatus(
				location.VGPROffset/4/vgprGranularity, vgprUnits,
				allocStatusFree)
		}
		delete(r.state().VGPRFreed, location.WavefrontID)
	}

	if r.wgNeedsBarrierResource(wg) {
		r.state().BarrierReserved--
	}

	delete(r.state().Reserved, wg.UID)
}
