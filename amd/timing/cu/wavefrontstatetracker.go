package cu

import (
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

// WavefrontStateTracker records the aggregate wavefront state breakdown of a CU
// in wave-cycles. It is strictly read-only over simulator state and intended
// for timing-model calibration work.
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

const issueReadyCandidate = "__issue_ready__"

// Tick samples all resident wavefronts once without mutating simulator state.
func (t *WavefrontStateTracker) Tick() {
	nowCycle := uint64(0)
	if t.cu != nil && t.cu.comp != nil {
		nowCycle = t.cu.comp.Spec.Freq.Cycle(t.cu.CurrentTime())
	}
	for _, wfPool := range t.cu.WfPools {
		for _, wf := range wfPool.waves() {
			state := t.classify(wf)
			if state == "" {
				continue
			}
			if state == issueReadyCandidate {
				next := wf.NextInst()
				if t.otherWaveIssuedSameUnitPrevCycle(wf, next, nowCycle) {
					state = issueWaitStateForInst(next, next.ExeUnit)
				} else {
					state = "stage1_wait"
				}
			}
			t.stateCounts[state]++
			t.totalSamples++
		}
	}
}

func (t *WavefrontStateTracker) otherWaveIssuedSameUnitPrevCycle(
	wf *Wavefront, next *insts.Inst, nowCycle uint64,
) bool {
	if nowCycle == 0 || next == nil || t.cu == nil {
		return false
	}
	simd := wf.execution().SIMDID
	if simd < 0 || simd >= len(t.cu.WfPools) {
		return false
	}
	prevCycle := nowCycle - 1
	isRDNA35 := t.cu.comp != nil && t.cu.comp.Spec.ArchitectureType == arch.RDNA35
	nextUnit := rdna35ArbUnit(next.ExeUnit, isRDNA35)
	for _, other := range t.cu.WfPools[simd].waves() {
		if other.handle == wf.handle {
			continue
		}
		oe := other.execution()
		if oe.LastIssueCycle == prevCycle &&
			rdna35ArbUnit(oe.LastIssuedExeUnit, isRDNA35) == nextUnit {
			return true
		}
	}
	return false
}

func issueWaitStateForInst(inst *insts.Inst, unit insts.ExeUnit) string {
	if inst != nil && unit == insts.ExeUnitVALU {
		return "issue_wait_" + valuMetricName(inst)
	}
	return "issue_wait_" + execUnitMetricName(unit)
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
	if t.cu != nil && t.cu.CurrentTime() < wf.execution().LaunchReadyAt {
		return ""
	}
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

	if t.cu.comp.Spec.ArchitectureType == arch.RDNA35 {
		if t.cu.CurrentTime() < wf.state().BranchResolveNotBefore {
			return "stage1_wait"
		}
		if t.cu.CurrentTime() < wf.execution().FetchWaitNotBefore {
			return "fetch_wait"
		}
	} else {
		redirectUntil := wf.execution().BranchRedirectNotBefore
		if wf.execution().FetchWaitNotBefore != 0 {
			redirectUntil = wf.execution().FetchWaitNotBefore
		}
		if t.cu.CurrentTime() < redirectUntil {
			return "fetch_wait"
		}
	}

	switch classifyFrontEndState(wf) {
	case "fetch_inflight", "fetch_pending_issue":
		return "fetch_wait"
	case "decode_ready":
		return "decode_wait"
	}

	if t.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
		t.cu.CurrentTime() < wf.execution().BranchRedirectNotBefore {
		return "stage1_wait"
	}

	return "issue_wait_unknown"
}

//nolint:gocognit,gocyclo,funlen // The wait-state classifier checks each pipeline hold in order.
func (t *WavefrontStateTracker) classifyIssueWait(
	wf *Wavefront,
) string {
	next := wf.NextInst()
	if next == nil {
		return "issue_wait_unknown"
	}

	if t.cu.comp.Spec.ArchitectureType == arch.RDNA35 {
		if t.cu.CurrentTime() < wf.state().BranchResolveNotBefore {
			return "stage1_wait"
		}
		if t.cu.CurrentTime() < wf.execution().FetchWaitNotBefore {
			return "fetch_wait"
		}
		if t.cu.CurrentTime() < wf.execution().BranchRedirectNotBefore {
			return "stage1_wait"
		}
	} else {
		redirectUntil := wf.execution().BranchRedirectNotBefore
		if wf.execution().FetchWaitNotBefore != 0 {
			redirectUntil = wf.execution().FetchWaitNotBefore
		}
		if t.cu.CurrentTime() < redirectUntil {
			return "fetch_wait"
		}
	}

	exec := wf.execution()
	// Stage 1 (pre-issue sequencer holds, SQ_WAIT_ANY) precedes Stage 2
	// (post-selection SIMD FIFO, operand and special-pipe stalls,
	// SQ_WAIT_INST_*).
	if t.cu.comp.Spec.ArchitectureType == arch.RDNA35 {
		nowCycle := t.cu.comp.Spec.Freq.Cycle(t.cu.CurrentTime())
		if (next.ExeUnit == insts.ExeUnitLDS || next.ExeUnit == insts.ExeUnitVMem ||
			specialInstName(next) == "buffer_gl0_inv") &&
			nowCycle < wf.state().VA_VDSTNotBefore {
			return "stage1_wait"
		}
		if next.ExeUnit == insts.ExeUnitLDS {
			if nowCycle < wf.state().VMemToLDSNotBefore {
				return "stage1_wait"
			}
			if vmem, ok := t.cu.VectorMemUnit.(*VectorMemoryUnit); ok &&
				vmem.waveHasPendingBus(wf.handle, exec.SIMDID) {
				return "stage1_wait"
			}
		}
		if next.ExeUnit == insts.ExeUnitVALU && nowCycle < wf.state().VM_VSRCNotBefore {
			return "stage1_wait"
		}
		if t.cu.vmemBlockedByCntLimit(wf, next) {
			return "stage1_wait"
		}
		if rdna35VALUVCCHazardWait(wf, next) > 0 {
			return "stage1_wait"
		}
		if next.InstName == "s_getreg_b32" {
			if t.cu.CurrentTime() < exec.GetregNotBefore ||
				nowCycle < wf.state().VA_VDSTNotBefore {
				return "stage1_wait"
			}
			if simd := t.cu.simdUnit(exec.SIMDID); simd != nil &&
				simd.waveVALUFIFOReady(wf.handle, nowCycle) > nowCycle {
				return "stage1_wait"
			}
			if scalar := t.cu.scalarUnit(exec.SIMDID); scalar != nil &&
				scalar.waveSALUFIFOReady(wf.handle, nowCycle) > nowCycle {
				return "stage1_wait"
			}
			if vmem, ok := t.cu.VectorMemUnit.(*VectorMemoryUnit); ok &&
				vmem.waveVMEMFIFOReady(wf.handle, exec.SIMDID, nowCycle) > nowCycle {
				return "stage1_wait"
			}
		}
	}
	if t.cu.sccBranchWaits(wf, next) {
		return "stage1_wait"
	}
	if t.cu.waitsForOrderedVector(wf, next) {
		return "stage1_wait"
	}
	if t.cu.matrixCoreWaits(wf, next) {
		return "stage1_wait"
	}
	if next.ExeUnit == insts.ExeUnitScalar &&
		t.cu.CurrentTime() < exec.VALUToScalarNotBefore {
		return "stage1_wait"
	}
	if delayState := t.delayALUWaitState(wf); delayState != "" {
		return delayState
	}

	if t.waveBlockedByOtherClause(wf) {
		return "clause_wait"
	}

	if t.hasScoreboardHazard(wf) && !t.scoreboardBypass(wf, next) {
		if isWMMAInst(next) {
			return "issue_wait_wmma"
		}
		return "stage1_wait"
	}

	// WavefrontStateTracker.Tick runs at the start of tick nowCycle before
	// runPipeline, accounting for the elapsed cycle [nowCycle-1, nowCycle].
	// Evaluate Stage-1 precedence and Stage-2 queue occupancy at checkCycle =
	// nowCycle-1 (when nowCycle > 0) so 1-cycle and final-cycle Stage-2 stalls
	// are attributed accurately without blaming Stage 2 for Stage-1 holds.
	nowCycle := t.cu.comp.Spec.Freq.Cycle(t.cu.CurrentTime())
	checkCycle := nowCycle
	if nowCycle > 0 {
		checkCycle = nowCycle - 1
		if t.stage1HeldAtCycle(wf, next, checkCycle) {
			return "stage1_wait"
		}
	}

	if t.waveBlockedByWMMAPipeAt(wf, checkCycle) {
		return "issue_wait_wmma"
	}

	if t.waveBlockedByVALUPipeAt(wf, checkCycle) {
		return "issue_wait_" + valuMetricName(next)
	}

	if t.cu.comp.Spec.ArchitectureType == arch.RDNA35 && isSALUFIFOInst(next) {
		if simd := t.cu.simdUnitOrNil(exec.SIMDID); simd != nil &&
			!simd.canAcceptSALUFromVALUQueueAt(wf, checkCycle) {
			return "issue_wait_scalar"
		}
		if scalar := t.cu.scalarUnit(exec.SIMDID); scalar != nil &&
			!scalar.canAcceptSALUAt(checkCycle) {
			return "issue_wait_scalar"
		}
	}

	if next.ExeUnit == insts.ExeUnitLDS && !t.cu.ldsCanAcceptWaveAt(wf, checkCycle) {
		return "issue_wait_lds"
	}

	if t.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
		next.ExeUnit == insts.ExeUnitVMem && !t.cu.vmemCanAcceptWaveFor(wf, next) {
		return "issue_wait_vmem"
	}

	if t.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
		specialInstName(next) == "s_barrier" {
		st := t.cu.comp.State.Scheduler
		if exec.SIMDID >= 0 && exec.SIMDID < len(st.BarrierFreeUntil) &&
			checkCycle < st.BarrierFreeUntil[exec.SIMDID] {
			inWindow := exec.SIMDID < len(st.BarrierWindowCycle) &&
				st.BarrierWindowCycle[exec.SIMDID] != 0 &&
				checkCycle == st.BarrierWindowCycle[exec.SIMDID]
			if !inWindow {
				return "issue_wait_special"
			}
		}
	}

	return issueReadyCandidate
}

func (t *WavefrontStateTracker) stage1HeldAtCycle(
	wf *Wavefront, next *insts.Inst, cycle uint64,
) bool {
	exec := wf.execution()
	freq := t.cu.comp.Spec.Freq
	if exec.BranchRedirectNotBefore > 0 && cycle < freq.Cycle(exec.BranchRedirectNotBefore) {
		return true
	}
	if next.ExeUnit == insts.ExeUnitScalar && exec.VALUToScalarNotBefore > 0 &&
		cycle < freq.Cycle(exec.VALUToScalarNotBefore) {
		return true
	}
	if next.ExeUnit == insts.ExeUnitBranch && exec.SCCBranchNotBefore > 0 &&
		cycle < freq.Cycle(exec.SCCBranchNotBefore) {
		return true
	}
	if t.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
		t.rdna35Stage1HeldAtCycle(wf, next, cycle) {
		return true
	}
	return delayALUHeldAtCycle(t.cu, wf, cycle)
}

func (t *WavefrontStateTracker) rdna35Stage1HeldAtCycle(
	wf *Wavefront, next *insts.Inst, cycle uint64,
) bool {
	if (next.ExeUnit == insts.ExeUnitLDS || next.ExeUnit == insts.ExeUnitVMem ||
		specialInstName(next) == "buffer_gl0_inv") &&
		cycle < wf.state().VA_VDSTNotBefore {
		return true
	}
	if next.ExeUnit == insts.ExeUnitLDS {
		if cycle < wf.state().VMemToLDSNotBefore {
			return true
		}
		if vmem, ok := t.cu.VectorMemUnit.(*VectorMemoryUnit); ok &&
			vmem.waveHasPendingBus(wf.handle, wf.execution().SIMDID) {
			return true
		}
	}
	if next.ExeUnit == insts.ExeUnitVALU && cycle < wf.state().VM_VSRCNotBefore {
		return true
	}
	if t.cu.vmemBlockedByCntLimit(wf, next) {
		return true
	}
	if rdna35VALUVCCHazardWait(wf, next) > 0 {
		return true
	}
	if next.InstName != "s_getreg_b32" {
		return false
	}
	exec := wf.execution()
	if (exec.GetregNotBefore > 0 &&
		cycle < t.cu.comp.Spec.Freq.Cycle(exec.GetregNotBefore)) ||
		cycle < wf.state().VA_VDSTNotBefore {
		return true
	}
	if simd := t.cu.simdUnit(exec.SIMDID); simd != nil &&
		simd.waveVALUFIFOReady(wf.handle, cycle) > cycle {
		return true
	}
	scalar := t.cu.scalarUnit(exec.SIMDID)
	return scalar != nil && scalar.waveSALUFIFOReady(wf.handle, cycle) > cycle
}

func delayALUHeldAtCycle(cu *ComputeUnit, wf *Wavefront, cycle uint64) bool {
	exec := wf.execution()
	for _, rule := range exec.DelayALURules {
		if rule.InstructionOffset != 0 {
			continue
		}
		if ready, ok := delayALURuleReadyForWave(cu, wf, rule, cycle); ok && cycle < ready {
			return true
		}
	}
	return false
}

func (t *WavefrontStateTracker) scoreboardBypass(
	wf *Wavefront, next *insts.Inst,
) bool {
	if t.cu.comp.Spec.ArchitectureType != arch.RDNA35 ||
		wf.scoreboard() == nil {
		return false
	}
	if next.ExeUnit == insts.ExeUnitVALU &&
		wf.scoreboard().hazardOnlyFromVALUVGPR(next) {
		return true
	}
	return isSALUFIFOInst(next) && wf.scoreboard().hazardOnlyFromSALU(next)
}

//nolint:gocognit // Special wait classification covers waitcnt and barrier states.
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
		if t.cu != nil && t.cu.comp != nil &&
			t.cu.comp.Spec.ArchitectureType == arch.RDNA35 {
			return "exec_" + vmemMetricName(inst)
		}
		return vmemWaitMetricName(inst)
	}

	if inst.ExeUnit == insts.ExeUnitSpecial {
		if reason := t.classifySpecialWait(wf, inst); reason != "" {
			return reason
		}
		if specialInstName(inst) == "s_barrier" &&
			t.cu != nil && t.cu.comp != nil &&
			t.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
			t.cu.CurrentTime() >= 0 {
			now := t.cu.comp.Spec.Freq.Cycle(t.cu.CurrentTime())
			enter := wf.state().BarrierEnterCycle
			issue := wf.state().BarrierIssueCycle
			if enter != 0 && now > issue+1 {
				return "stage1_wait"
			}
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

func (t *WavefrontStateTracker) waveBlockedByWMMAPipeAt(
	wf *Wavefront, cycle uint64,
) bool {
	next := wf.NextInst()
	if t.cu == nil || t.cu.comp == nil || !isWMMAInst(next) {
		return false
	}

	simd := t.cu.simdUnit(wf.execution().SIMDID)
	return !simd.canAcceptWMMAAt(cycle)
}

func (t *WavefrontStateTracker) waveBlockedByVALUPipeAt(
	wf *Wavefront, cycle uint64,
) bool {
	next := wf.NextInst()
	if t.cu == nil || t.cu.comp == nil || next == nil ||
		t.cu.comp.Spec.ArchitectureType != arch.RDNA35 ||
		next.ExeUnit != insts.ExeUnitVALU || isWMMAInst(next) {
		return false
	}

	simd := t.cu.simdUnit(wf.execution().SIMDID)
	if simd == nil {
		return false
	}
	return !simd.canAcceptVALUForAt(next, cycle)
}

func (t *WavefrontStateTracker) delayALUWaitState(
	wf *Wavefront,
) string {
	if t.cu == nil || t.cu.comp == nil {
		return ""
	}

	currentCycle := t.cu.comp.Spec.Freq.Cycle(t.cu.CurrentTime())
	exec := wf.execution()
	saluBlocked := false
	for _, rule := range exec.DelayALURules {
		if rule.InstructionOffset != 0 {
			continue
		}

		if ready, ok := delayALURuleReadyForWave(t.cu, wf, rule, currentCycle); ok &&
			currentCycle < ready {
			if rule.DependencyCode >= 9 && rule.DependencyCode <= 11 {
				// Hardware PMCs (pipe_l0v_mff_l1_w1/w2) show SALU_CYCLE_*
				// delays do not increment SQ_WAIT_DELAY_ALU; they attribute
				// to Stage-1 SQ_WAIT_ANY.
				saluBlocked = true
				continue
			}
			return "delay_alu_wait"
		}
	}
	if saluBlocked {
		return "stage1_wait"
	}
	return ""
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
			wf.execution().OutstandingVectorMemAccess > 0 ||
			wf.execution().OutstandingVectorMemStore > 0 {
			return "endpgm_wait"
		}
		return "exec_endpgm"
	case "s_sendmsg":
		return "exec_special"
	case "s_sleep":
		if wf.state().SleepUntil > 0 {
			return "sleep_wait"
		}
		return "exec_special"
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
