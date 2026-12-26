package cu

import (
	"github.com/sarchlab/mgpusim/v5/amd/arch"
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

	redirectUntil := wf.execution().BranchRedirectNotBefore
	if wf.execution().FetchWaitNotBefore != 0 {
		redirectUntil = wf.execution().FetchWaitNotBefore
	}
	if t.cu.CurrentTime() < redirectUntil {
		return "fetch_wait"
	}

	switch classifyFrontEndState(wf) {
	case "fetch_inflight", "fetch_pending_issue":
		return "fetch_wait"
	case "decode_ready":
		return "decode_wait"
	}

	return "issue_wait_unknown"
}

//nolint:funlen // The wait-state classifier checks each pipeline hold in order.
func (t *WavefrontStateTracker) classifyIssueWait(
	wf *Wavefront,
) string {
	next := wf.NextInst()
	if next == nil {
		return "issue_wait_unknown"
	}

	redirectUntil := wf.execution().BranchRedirectNotBefore
	if wf.execution().FetchWaitNotBefore != 0 {
		redirectUntil = wf.execution().FetchWaitNotBefore
	}
	if t.cu.CurrentTime() < redirectUntil {
		return "fetch_wait"
	}

	// Stage 1 (pre-issue sequencer holds, SQ_WAIT_ANY) precedes Stage 2
	// (post-selection SIMD FIFO and operand stalls, SQ_WAIT_INST_VALU).
	if t.cu.comp.Spec.ArchitectureType == arch.RDNA35 {
		nowCycle := t.cu.comp.Spec.Freq.Cycle(t.cu.CurrentTime())
		if nowCycle < wf.state().BarrierWakeNotBefore {
			return "stage1_wait"
		}
	}
	if t.cu.CurrentTime() < wf.execution().VALUToScalarNotBefore {
		return "stage1_wait"
	}
	if t.waveBlockedByDelayALU(wf) {
		return "delay_alu_wait"
	}

	if t.waveBlockedByOtherClause(wf) {
		return "clause_wait"
	}

	if t.waveBlockedByWMMAPipe(wf) {
		return "issue_wait_wmma"
	}

	if t.waveBlockedByLDSWriteback(wf) {
		now := t.cu.comp.Spec.Freq.Cycle(t.cu.CurrentTime())
		if now < wf.state().WMMAWritebackNotBefore {
			return "issue_wait_wmma"
		}
		return "issue_wait_valu"
	}

	if t.waveBlockedByVALUPipe(wf) {
		return "issue_wait_valu"
	}

	if t.cu.comp.Spec.ArchitectureType == arch.RDNA35 && isSALUFIFOInst(next) {
		now := t.cu.comp.Spec.Freq.Cycle(t.cu.CurrentTime())
		if scalar := t.cu.scalarUnit(wf.execution().SIMDID); scalar != nil && !scalar.canAcceptSALU(now) {
			return "issue_wait_scalar"
		}
	}

	if t.hasScoreboardHazard(wf) {
		if isWMMAInst(next) {
			return "issue_wait_wmma"
		}

		return "stage1_wait"
	}

	if next.ExeUnit == insts.ExeUnitLDS {
		// A selected LDS instruction normally issues on this edge; this is
		// active issue state, not Stage-2 SQ_WAIT_INST_LDS backpressure.
		return "issue_ready_lds"
	}
	return "issue_wait_" + instMetricName(next)
}

func (t *WavefrontStateTracker) classifySpecialWait(wf *Wavefront, inst *insts.Inst) string {
	exec := wf.execution()
	now := wf.state().VectorReadVisibleAt
	if t.cu != nil {
		now = t.cu.CurrentTime()
	}
	switch specialInstName(inst) {
	case "s_waitcnt":
		if exec.OutstandingVectorMemAccess > inst.VMCNT ||
			(inst.VMCNT == 0 && t.cu != nil && wf.state().VectorReadVisibleAt > now) {
			return "vmem_wait"
		}
		if exec.OutstandingScalarMemAccess > inst.LKGMCNT {
			if t.cu.waveHasOutstandingLDS(wf) {
				return "lgkm_wait"
			}
			return "waitcnt"
		}
	case "s_waitcnt_vmcnt":
		if exec.OutstandingVectorMemAccess > inst.VMCNT ||
			(inst.VMCNT == 0 && t.cu != nil && wf.state().VectorReadVisibleAt > now) {
			return "vmem_wait"
		}
	case "s_waitcnt_vscnt":
		if exec.OutstandingVectorMemStore > inst.VSCNT {
			return "vmem_wait"
		}
	case "s_waitcnt_lgkmcnt":
		if exec.OutstandingScalarMemAccess > inst.LKGMCNT {
			if t.cu.waveHasOutstandingLDS(wf) {
				return "lgkm_wait"
			}
			return "waitcnt"
		}
	case "s_waitcnt_expcnt":
		if exec.OutstandingExportAccess > inst.EXPCNT {
			return "waitcnt"
		}
	case "s_waitcnt_depctr":
		if exec.DepCtrVaSdstReady > now || exec.DepCtrVaVccReady > now ||
			exec.DepCtrSaSdstReady > now || exec.DepCtrVaSsrcReady > now ||
			exec.WaitCntDepCtrDelay > 0 {
			return "scoreboard_wait"
		}
	}
	return ""
}

func (t *WavefrontStateTracker) classifyRunningWavefront(
	wf *Wavefront,
) string {
	inst := wf.Inst()
	if inst == nil {
		return "exec_unknown"
	}

	if inst.ExeUnit == insts.ExeUnitVMem {
		return vmemWaitMetricName(inst)
	}

	if inst.ExeUnit == insts.ExeUnitSpecial {
		if reason := t.classifySpecialWait(wf, inst); reason != "" {
			return reason
		}
		return classifySpecialInst(inst, wf)
	}

	if inst.FormatType == insts.SMEM &&
		wf.execution().OutstandingScalarMemAccess > 0 {
		return "smem_wait"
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

func (t *WavefrontStateTracker) waveBlockedByLDSWriteback(
	wf *Wavefront,
) bool {
	next := wf.NextInst()
	if t.cu == nil || t.cu.comp == nil || next == nil ||
		t.cu.comp.Spec.ArchitectureType != arch.RDNA35 ||
		next.ExeUnit != insts.ExeUnitLDS {
		return false
	}

	now := t.cu.comp.Spec.Freq.Cycle(t.cu.CurrentTime())
	return t.cu.ldsIssueReadyCycleForWave(wf, now) > now
}

func (t *WavefrontStateTracker) waveBlockedByVALUPipe(
	wf *Wavefront,
) bool {
	next := wf.NextInst()
	if t.cu == nil || t.cu.comp == nil || next == nil ||
		t.cu.comp.Spec.ArchitectureType != arch.RDNA35 ||
		next.ExeUnit != insts.ExeUnitVALU || isWMMAInst(next) {
		return false
	}

	now := t.cu.comp.Spec.Freq.Cycle(t.cu.CurrentTime())
	if wf.state().LDSVALUNotBefore > now {
		return true
	}
	simd := t.cu.simdUnit(wf.execution().SIMDID)
	return simd != nil && !simd.canAcceptVALU(now)
}

func (t *WavefrontStateTracker) waveBlockedByDelayALU(
	wf *Wavefront,
) (blocked bool) {
	if t.cu == nil || t.cu.comp == nil {
		return false
	}

	currentCycle := t.cu.comp.Spec.Freq.Cycle(t.cu.CurrentTime())
	exec := wf.execution()
	for _, rule := range exec.DelayALURules {
		if rule.InstructionOffset != 0 {
			continue
		}

		if ready, ok := delayALURuleReady(exec, rule); ok && currentCycle < ready {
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

	next := wf.NextInst()
	if next == nil || wf.execution().SIMDID < 0 ||
		wf.execution().SIMDID >= len(t.cu.WfPools) {
		return false
	}

	wfPool := t.cu.WfPools[wf.execution().SIMDID]
	for _, other := range wfPool.waves() {
		if other.handle == wf.handle {
			continue
		}

		exec := other.execution()
		if exec.State != wavefront.WfReady || other.NextInst() == nil {
			continue
		}

		if exec.ActiveClauseLength > 0 {
			return true
		}

		if exec.PendingClauseLength > 0 &&
			exec.State == wavefront.WfReady && other.NextInst() != nil {
			return true
		}
	}

	return false
}

func classifySpecialInst(inst *insts.Inst, wf *Wavefront) string {
	switch specialInstName(inst) {
	case "s_waitcnt", "s_waitcnt_vmcnt", "s_waitcnt_lgkmcnt",
		"s_waitcnt_vscnt", "s_waitcnt_expcnt":
		return "waitcnt"
	case "s_barrier":
		if wf.state().BarrierEnterCycle != 0 {
			// Running s_barrier in its active pipeline stage, before
			// entering WfAtBarrier barrier wait.
			return "exec_special"
		}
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
