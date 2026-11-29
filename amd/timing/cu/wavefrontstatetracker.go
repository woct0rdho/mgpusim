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
		for _, wf := range wfPool.waves() {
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

func (t *WavefrontStateTracker) classify(wf *Wavefront) string {
	switch wf.execution().State {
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
	wf *Wavefront,
) string {
	if wf.NextInst() != nil {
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
	wf *Wavefront,
) string {
	next := wf.NextInst()
	if next == nil {
		return "issue_wait_unknown"
	}

	if t.waveBlockedByDelayALU(wf) {
		return "delay_alu_wait"
	}

	if t.waveBlockedByWMMAPipe(wf) {
		return "issue_wait_wmma"
	}

	if t.waveBlockedByOtherClause(wf) {
		return "clause_wait"
	}

	if t.hasScoreboardHazard(wf) {
		// A register dependency inside an s_delay_alu region is reported as
		// a delay wait on hardware, even when the encoded rule's own ready
		// cycle has already passed. The rule and the scoreboard describe the
		// same planned stall; the counter follows the s_delay_alu.
		if t.waveInDelayALURegion(wf) {
			return "delay_alu_wait"
		}

		if isWMMAInst(next) {
			return "issue_wait_wmma"
		}

		return "scoreboard_wait"
	}

	return "issue_wait_" + instMetricName(next)
}

func (t *WavefrontStateTracker) classifyRunningWavefront(
	wf *Wavefront,
) string {
	inst := wf.Inst()
	if inst == nil {
		return "exec_unknown"
	}

	if wf.execution().OutstandingVectorMemAccess > 0 {
		return vmemWaitMetricName(inst)
	}

	if inst.FormatType == insts.SMEM &&
		wf.execution().OutstandingScalarMemAccess > 0 {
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
	wf *Wavefront,
) bool {
	if t.cu == nil {
		return false
	}

	sb := wf.scoreboard()
	next := wf.NextInst()
	if sb == nil || next == nil {
		return false
	}

	return sb.HasHazardWithCReuse(next, wmmaCReuse(wf.execution(), next))
}

func (t *WavefrontStateTracker) waveBlockedByWMMAPipe(
	wf *Wavefront,
) bool {
	next := wf.NextInst()
	if t.cu == nil || t.cu.comp == nil || !isWMMAInst(next) {
		return false
	}

	now := t.cu.comp.Spec.Freq.Cycle(t.cu.CurrentTime())
	simd := t.cu.simdUnit(wf.execution().SIMDID)
	return !simd.canAcceptWMMA(now)
}

func (t *WavefrontStateTracker) waveInDelayALURegion(wf *Wavefront) bool {
	return len(wf.execution().DelayALURules) > 0
}

func (t *WavefrontStateTracker) waveBlockedByDelayALU(
	wf *Wavefront,
) bool {
	if t.cu == nil || t.cu.comp == nil {
		return false
	}

	currentCycle := t.cu.comp.Spec.Freq.Cycle(t.cu.CurrentTime())
	for _, rule := range wf.execution().DelayALURules {
		if rule.InstructionOffset == 0 && currentCycle < rule.ReadyCycle {
			return true
		}
	}

	return false
}

func (t *WavefrontStateTracker) waveBlockedByOtherClause(
	wf *Wavefront,
) bool {
	if t.cu == nil {
		return false
	}

	for _, wfPool := range t.cu.WfPools {
		for _, other := range wfPool.waves() {
			if other.handle == wf.handle {
				continue
			}

			if other.execution().State != wavefront.WfReady ||
				other.NextInst() == nil {
				continue
			}

			if other.execution().PendingClauseLength > 0 ||
				other.execution().ActiveClauseLength > 0 {
				return true
			}
		}
	}

	return false
}

func classifySpecialInst(inst *insts.Inst, wf *Wavefront) string {
	switch inst.InstName {
	case "s_waitcnt":
		return "waitcnt"
	case "s_barrier":
		return "barrier_wait"
	case "s_endpgm":
		if wf.execution().OutstandingScalarMemAccess > 0 ||
			wf.execution().OutstandingVectorMemAccess > 0 {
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
