package cu

import "github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"

// SchedulerPopulationTracker records ready and running wave populations for one
// compute unit. It is intended for timing-model calibration work.
type SchedulerPopulationTracker struct {
	cu *ComputeUnit

	totalSamples        uint64
	cuReadyWaveCycles   uint64
	cuRunWaveCycles     uint64
	cuBusyWaveCycles    uint64
	cuMaxReadyWaves     uint64
	cuMaxRunningWaves   uint64
	simdReadyWaveCycle  []uint64
	simdRunWaveCycle    []uint64
	simdMaxReadyWaves   []uint64
	simdMaxRunningWaves []uint64
}

// NewSchedulerPopulationTracker creates a tracker for one compute unit.
func NewSchedulerPopulationTracker(cu *ComputeUnit) *SchedulerPopulationTracker {
	simdCount := len(cu.WfPools)

	return &SchedulerPopulationTracker{
		cu:                  cu,
		simdReadyWaveCycle:  make([]uint64, simdCount),
		simdRunWaveCycle:    make([]uint64, simdCount),
		simdMaxReadyWaves:   make([]uint64, simdCount),
		simdMaxRunningWaves: make([]uint64, simdCount),
	}
}

// Tick samples all ready and running wave counts once.
func (t *SchedulerPopulationTracker) Tick() {
	t.totalSamples++

	var cuReady uint64
	var cuRunning uint64
	var cuBarrier uint64

	for simdID, wfPool := range t.cu.WfPools {
		var simdReady uint64
		var simdRunning uint64
		var simdBarrier uint64

		for _, wf := range wfPool.waves() {
			switch wf.execution().State {
			case wavefront.WfReady:
				simdReady++
			case wavefront.WfRunning:
				simdRunning++
			case wavefront.WfAtBarrier:
				simdBarrier++
			}
		}

		cuReady += simdReady
		cuRunning += simdRunning
		cuBarrier += simdBarrier
		t.simdReadyWaveCycle[simdID] += simdReady
		t.simdRunWaveCycle[simdID] += simdRunning

		if simdReady > t.simdMaxReadyWaves[simdID] {
			t.simdMaxReadyWaves[simdID] = simdReady
		}

		if simdRunning > t.simdMaxRunningWaves[simdID] {
			t.simdMaxRunningWaves[simdID] = simdRunning
		}
	}

	t.cuReadyWaveCycles += cuReady
	t.cuRunWaveCycles += cuRunning
	if cuReady+cuRunning+cuBarrier > 0 {
		t.cuBusyWaveCycles++
	}

	if cuReady > t.cuMaxReadyWaves {
		t.cuMaxReadyWaves = cuReady
	}

	if cuRunning > t.cuMaxRunningWaves {
		t.cuMaxRunningWaves = cuRunning
	}
}

// TotalSamples returns the number of scheduler samples collected.
func (t *SchedulerPopulationTracker) TotalSamples() uint64 {
	return t.totalSamples
}

// CUReadyWaveCycles returns the sum of ready waves seen at the CU level.
func (t *SchedulerPopulationTracker) CUReadyWaveCycles() uint64 {
	return t.cuReadyWaveCycles
}

// CURunningWaveCycles returns the sum of running waves seen at the CU level.
func (t *SchedulerPopulationTracker) CURunningWaveCycles() uint64 {
	return t.cuRunWaveCycles
}

// CUBusyWaveCycles returns the number of cycles in which at least one wave of
// the CU was ready or running, the population that hardware reports as
// SQ_BUSY_CYCLES.
func (t *SchedulerPopulationTracker) CUBusyWaveCycles() uint64 {
	return t.cuBusyWaveCycles
}

// CUMaxReadyWaves returns the maximum number of ready waves seen in a CU tick.
func (t *SchedulerPopulationTracker) CUMaxReadyWaves() uint64 {
	return t.cuMaxReadyWaves
}

// CUMaxRunningWaves returns the maximum number of running waves seen in a CU tick.
func (t *SchedulerPopulationTracker) CUMaxRunningWaves() uint64 {
	return t.cuMaxRunningWaves
}

// SIMDReadyWaveCycles returns a copy of the per-SIMD ready wave totals.
func (t *SchedulerPopulationTracker) SIMDReadyWaveCycles() []uint64 {
	return append([]uint64(nil), t.simdReadyWaveCycle...)
}

// SIMDRunningWaveCycles returns a copy of the per-SIMD running wave totals.
func (t *SchedulerPopulationTracker) SIMDRunningWaveCycles() []uint64 {
	return append([]uint64(nil), t.simdRunWaveCycle...)
}

// SIMDMaxReadyWaves returns a copy of the per-SIMD max ready counts.
func (t *SchedulerPopulationTracker) SIMDMaxReadyWaves() []uint64 {
	return append([]uint64(nil), t.simdMaxReadyWaves...)
}

// SIMDMaxRunningWaves returns a copy of the per-SIMD max running counts.
func (t *SchedulerPopulationTracker) SIMDMaxRunningWaves() []uint64 {
	return append([]uint64(nil), t.simdMaxRunningWaves...)
}
