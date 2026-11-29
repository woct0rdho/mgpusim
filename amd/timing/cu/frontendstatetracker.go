package cu

import "github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"

// FrontendStateTracker records front-end specific wave states and fetch traffic
// for one compute unit. It is intended for timing-model calibration work.
type FrontendStateTracker struct {
	cu *ComputeUnit

	stateCounts   map[string]uint64
	totalSamples  uint64
	fetchRequests uint64
	fetchedBytes  uint64
}

// NewFrontendStateTracker creates a tracker for one compute unit.
func NewFrontendStateTracker(cu *ComputeUnit) *FrontendStateTracker {
	return &FrontendStateTracker{
		cu:          cu,
		stateCounts: make(map[string]uint64),
	}
}

// Tick samples all resident wavefronts once.
func (t *FrontendStateTracker) Tick() {
	for _, wfPool := range t.cu.WfPools {
		for _, wf := range wfPool.waves() {
			state := classifyFrontEndState(wf)
			if state == "" {
				continue
			}

			t.stateCounts[state]++
			t.totalSamples++
		}
	}
}

// RecordFetchRequest increments the number of fetch requests issued.
func (t *FrontendStateTracker) RecordFetchRequest() {
	t.fetchRequests++
}

// RecordFetchedBytes increments the total number of bytes returned by the
// instruction fetch path.
func (t *FrontendStateTracker) RecordFetchedBytes(byteCount int) {
	if byteCount <= 0 {
		return
	}

	t.fetchedBytes += uint64(byteCount)
}

// StateCounts returns a copy of the recorded state counters.
func (t *FrontendStateTracker) StateCounts() map[string]uint64 {
	counts := make(map[string]uint64, len(t.stateCounts))
	for state, count := range t.stateCounts {
		counts[state] = count
	}

	return counts
}

// TotalSamples returns the total number of recorded front-end wave-cycles.
func (t *FrontendStateTracker) TotalSamples() uint64 {
	return t.totalSamples
}

// FetchRequests returns the number of fetch requests issued.
func (t *FrontendStateTracker) FetchRequests() uint64 {
	return t.fetchRequests
}

// FetchedBytes returns the total number of returned instruction bytes.
func (t *FrontendStateTracker) FetchedBytes() uint64 {
	return t.fetchedBytes
}

func classifyFrontEndState(wf *Wavefront) string {
	if wf.execution().State != wavefront.WfReady || wf.NextInst() != nil {
		return ""
	}

	if wf.execution().IsFetching {
		return "fetch_inflight"
	}

	if !wfHasAtLeast4BytesInInstBuffer(wf) {
		return "fetch_pending_issue"
	}

	return "decode_ready"
}

func wfHasAtLeast4BytesInInstBuffer(wf *Wavefront) bool {
	state := wf.execution()
	if wf.PC() < state.InstBufferStartPC {
		return false
	}

	offset := wf.PC() - state.InstBufferStartPC
	if offset > uint64(len(state.InstBuffer)) {
		return false
	}

	return len(state.InstBuffer[offset:]) >= 4
}
