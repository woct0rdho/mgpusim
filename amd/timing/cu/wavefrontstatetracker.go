package cu

import (
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

// WavefrontStateTracker records the aggregate wavefront state breakdown of a CU
// in wave-cycles. It is intended for timing-model calibration work.
type WavefrontStateTracker struct {
	cu *ComputeUnit

	stateCounts  map[string]uint64
	totalSamples uint64
}

// NewWavefrontStateTracker creates a tracker for one compute unit.
func NewWavefrontStateTracker(cu *ComputeUnit) *WavefrontStateTracker {
	return &WavefrontStateTracker{
		cu:          cu,
		stateCounts: make(map[string]uint64),
	}
}

// Tick samples all resident wavefronts once.
func (t *WavefrontStateTracker) Tick() {
	for _, wfPool := range t.cu.WfPools {
		for _, wf := range wfPool.wfs {
			state := t.classify(wf)
			if state == "" {
				continue
			}

			t.stateCounts[state]++
			t.totalSamples++
		}
	}
}

// StateCounts returns a copy of the recorded state counters.
func (t *WavefrontStateTracker) StateCounts() map[string]uint64 {
	counts := make(map[string]uint64, len(t.stateCounts))
	for state, count := range t.stateCounts {
		counts[state] = count
	}

	return counts
}

// TotalSamples returns the total number of recorded wave-cycles.
func (t *WavefrontStateTracker) TotalSamples() uint64 {
	return t.totalSamples
}

func (t *WavefrontStateTracker) classify(wf *wavefront.Wavefront) string {
	switch wf.State {
	case wavefront.WfDispatching:
		return "dispatching"
	case wavefront.WfReady:
		return t.classifyReadyWavefront(wf)
	case wavefront.WfRunning:
		return t.classifyRunningWavefront(wf)
	case wavefront.WfAtBarrier:
		return "barrier_wait"
	default:
		return ""
	}
}

func (t *WavefrontStateTracker) classifyReadyWavefront(
	wf *wavefront.Wavefront,
) string {
	if wf.InstToIssue != nil {
		return t.classifyIssueWait(wf)
	}

	switch classifyFrontEndState(wf) {
	case "fetch_inflight", "fetch_pending_issue":
		return "fetch_wait"
	case "decode_ready":
		return "decode_wait"
	}

	return "issue_wait_unknown"
}

func (t *WavefrontStateTracker) classifyIssueWait(
	wf *wavefront.Wavefront,
) string {
	if wf.InstToIssue == nil || wf.InstToIssue.Inst == nil {
		return "issue_wait_unknown"
	}

	if t.waveBlockedByDelayALU(wf) {
		return "delay_alu_wait"
	}

	if t.waveBlockedByOtherClause(wf) {
		return "clause_wait"
	}

	if t.hasScoreboardHazard(wf) {
		return "scoreboard_wait"
	}

	return "issue_wait_" + instMetricName(wf.InstToIssue.Inst)
}

func (t *WavefrontStateTracker) classifyRunningWavefront(
	wf *wavefront.Wavefront,
) string {
	inst := wf.Inst()
	if inst == nil {
		return "exec_unknown"
	}

	if wf.OutstandingVectorMemAccess > 0 {
		return vmemWaitMetricName(inst)
	}

	if inst.FormatType == insts.SMEM && wf.OutstandingScalarMemAccess > 0 {
		return "smem_wait"
	}

	if inst.ExeUnit == insts.ExeUnitSpecial {
		return classifySpecialInst(inst, wf)
	}

	return "exec_" + instMetricName(inst)
}

func instMetricName(inst *insts.Inst) string {
	if inst == nil {
		return "unknown"
	}

	if inst.ExeUnit == insts.ExeUnitVALU {
		return valuMetricName(inst)
	}

	if inst.ExeUnit == insts.ExeUnitVMem {
		return vmemMetricName(inst)
	}

	return execUnitMetricName(inst.ExeUnit)
}

func (t *WavefrontStateTracker) hasScoreboardHazard(
	wf *wavefront.Wavefront,
) bool {
	if t.cu == nil {
		return false
	}

	scheduler, ok := t.cu.Scheduler.(*SchedulerImpl)
	if !ok || !scheduler.scoreboardEnabled || wf.ScoreboardData == nil ||
		wf.InstToIssue == nil || wf.InstToIssue.Inst == nil {
		return false
	}

	sb, ok := wf.ScoreboardData.(*Scoreboard)
	if !ok {
		return false
	}

	return sb.HasHazard(wf.InstToIssue.Inst)
}

func (t *WavefrontStateTracker) waveBlockedByDelayALU(
	wf *wavefront.Wavefront,
) bool {
	if t.cu == nil || t.cu.comp == nil {
		return false
	}

	currentCycle := t.cu.comp.Spec().Freq.Cycle(t.cu.CurrentTime())
	for _, rule := range wf.DelayALURules {
		if rule.InstructionOffset == 0 && currentCycle < rule.ReadyCycle {
			return true
		}
	}

	return false
}

func (t *WavefrontStateTracker) waveBlockedByOtherClause(
	wf *wavefront.Wavefront,
) bool {
	if t.cu == nil {
		return false
	}

	for _, wfPool := range t.cu.WfPools {
		for _, other := range wfPool.wfs {
			if other == wf {
				continue
			}

			if other.State != wavefront.WfReady || other.InstToIssue == nil {
				continue
			}

			if other.PendingClauseLength > 0 || other.ActiveClauseLength > 0 {
				return true
			}
		}
	}

	return false
}

func wfHasAtLeast4BytesInInstBuffer(
	wf *wavefront.Wavefront,
) bool {
	if wf.PC() < wf.InstBufferStartPC {
		return false
	}

	offset := wf.PC() - wf.InstBufferStartPC
	if offset > uint64(len(wf.InstBuffer)) {
		return false
	}

	return len(wf.InstBuffer[offset:]) >= 4
}

func classifySpecialInst(inst *insts.Inst, wf *wavefront.Wavefront) string {
	switch inst.InstName {
	case "s_waitcnt":
		return "waitcnt"
	case "s_barrier":
		return "barrier_wait"
	case "s_endpgm":
		if wf.OutstandingScalarMemAccess > 0 || wf.OutstandingVectorMemAccess > 0 {
			return "endpgm_wait"
		}
		return "exec_endpgm"
	case "s_clause":
		return "special_clause"
	case "s_delay_alu":
		return "special_delay_alu"
	case "s_setprio":
		return "special_setprio"
	case "buffer_gl0_inv":
		return "special_buffer_gl0_inv"
	default:
		return "exec_special"
	}
}

func execUnitMetricName(exeUnit insts.ExeUnit) string {
	switch exeUnit {
	case insts.ExeUnitBranch:
		return "branch"
	case insts.ExeUnitLDS:
		return "lds"
	case insts.ExeUnitVALU:
		return "valu"
	case insts.ExeUnitVMem:
		return "vmem"
	case insts.ExeUnitScalar:
		return "scalar"
	case insts.ExeUnitSpecial:
		return "special"
	default:
		return "unknown"
	}
}
