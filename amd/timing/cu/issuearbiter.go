package cu

import "github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"

// An IssueArbiter decides which wavefront can issue instruction
type IssueArbiter struct {
	cu                *ComputeUnit
	lastSIMDID        int
	scoreboardEnabled bool
}

// NewIssueArbiter returns a newly created IssueArbiter
func NewIssueArbiter() *IssueArbiter {
	a := new(IssueArbiter)
	a.lastSIMDID = 0
	return a
}

// Arbitrate will take a round-robin fashion at SIMD level. For wavefronts
// in each SIMD, oldest first.
func (a *IssueArbiter) Arbitrate(
	wfPools []*WavefrontPool,
) []*wavefront.Wavefront {
	if a.isAllWfPoolsEmpty(wfPools) {
		return []*wavefront.Wavefront{}
	}

	if clauseWave := a.findClauseWavefront(wfPools); clauseWave != nil {
		if a.canIssueWave(clauseWave) {
			return []*wavefront.Wavefront{clauseWave}
		}

		return []*wavefront.Wavefront{}
	}

	wfToIssue := make([]*wavefront.Wavefront, 0)
	for i := 0; i < len(wfPools); i++ {
		simdID := (a.lastSIMDID + i) % len(wfPools)

		selectedByType := make([]*wavefront.Wavefront, 7)
		wfPool := wfPools[simdID]
		for _, wf := range wfPool.wfs {
			if !a.canIssueWave(wf) {
				continue
			}

			exeUnit := wf.InstToIssue.ExeUnit
			candidate := selectedByType[exeUnit]
			if candidate == nil || wf.UserPriority > candidate.UserPriority {
				selectedByType[exeUnit] = wf
			}
		}

		for _, wf := range selectedByType {
			if wf != nil {
				wfToIssue = append(wfToIssue, wf)
			}
		}
	}

	a.lastSIMDID = (a.lastSIMDID + 1) % len(wfPools)

	return wfToIssue
}

func (a *IssueArbiter) canIssueWave(wf *wavefront.Wavefront) bool {
	if wf.State != wavefront.WfReady || wf.InstToIssue == nil {
		return false
	}

	if wf.ActiveClauseLength > 0 && wf.InstToIssue.ExeUnit != wf.ActiveClauseExeUnit {
		return false
	}

	if a.scoreboardEnabled && wf.ScoreboardData != nil {
		sb := wf.ScoreboardData.(*Scoreboard)
		if sb.HasHazard(wf.InstToIssue.Inst) {
			return false
		}
	}

	return !a.waveBlockedByDelayALU(wf)
}

func (a *IssueArbiter) findClauseWavefront(
	wfPools []*WavefrontPool,
) *wavefront.Wavefront {
	for i := 0; i < len(wfPools); i++ {
		simdID := (a.lastSIMDID + i) % len(wfPools)
		for _, wf := range wfPools[simdID].wfs {
			if !a.waveHasClauseLock(wf) {
				continue
			}

			return wf
		}
	}

	return nil
}

func (a *IssueArbiter) waveHasClauseLock(wf *wavefront.Wavefront) bool {
	return wf.PendingClauseLength > 0 || wf.ActiveClauseLength > 0
}

func (a *IssueArbiter) waveBlockedByDelayALU(
	wf *wavefront.Wavefront,
) bool {
	currentCycle := a.currentCycle()
	for _, rule := range wf.DelayALURules {
		if rule.InstructionOffset == 0 && currentCycle < rule.ReadyCycle {
			return true
		}
	}

	return false
}

func (a *IssueArbiter) currentCycle() uint64 {
	if a.cu == nil {
		return 0
	}

	return a.cu.comp.Spec().Freq.Cycle(a.cu.CurrentTime())
}

func (a *IssueArbiter) moveToNextSIMD(wfPools []*WavefrontPool) {
	a.lastSIMDID++
	if a.lastSIMDID >= len(wfPools) {
		a.lastSIMDID = 0
	}
}

func (a *IssueArbiter) isAllWfPoolsEmpty(wfPools []*WavefrontPool) bool {
	for _, wfPool := range wfPools {
		if len(wfPool.wfs) != 0 {
			return false
		}
	}
	return true
}
