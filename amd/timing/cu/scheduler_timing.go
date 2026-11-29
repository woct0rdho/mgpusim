package cu

import (
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

// The RDNA3.5 dependency counters are architectural waits: the SC waitcnt
// pair decodes the instruction, and these constants give each counter a small
// conservative drain time when its mask is satisfied. They are not calibration
// values.
const (
	waitCntDepCtrVaVdstLatency      = 3
	delayALUVectorDependencyLatency = 5
)

// evalSWaitCntDepCtr handles the RDNA3.5 dependency-counter wait. A wait that
// names only VA_VDST drains the vector ALU results; the other counters are
// treated as satisfied, because vector-memory dependencies are covered by
// s_waitcnt vmcnt.
func (s *SchedulerImpl) evalSWaitCntDepCtr(
	wf *Wavefront,
) (madeProgress bool, instCompleted bool) {
	inst := wf.Inst()
	usesOnlyVaVdst := inst.DepCtrHoldCnt == 1 &&
		inst.DepCtrSaSdst == 1 &&
		inst.DepCtrVaSdst == 7 &&
		inst.DepCtrVaSsrc == 1 &&
		inst.DepCtrVaVcc == 1 &&
		inst.DepCtrVmVsrc == 7

	if usesOnlyVaVdst && inst.DepCtrVaVdst == 0 {
		if sb := wf.scoreboard(); sb != nil && sb.AnyVGPRBusy() {
			wf.execution().WaitCntDepCtrDelay = 0
			return false, false
		}

		if wf.execution().WaitCntDepCtrDelay == 0 {
			wf.execution().WaitCntDepCtrDelay = waitCntDepCtrVaVdstLatency
			return false, false
		}

		wf.execution().WaitCntDepCtrDelay--
		if wf.execution().WaitCntDepCtrDelay > 0 {
			return false, false
		}
	}

	wf.execution().WaitCntDepCtrDelay = 0
	s.cu.UpdatePCAndSetReady(wf)
	return true, true
}

func (s *SchedulerImpl) evalSClause(
	wf *Wavefront,
) (madeProgress bool, instCompleted bool) {
	length := 0
	if wf.Inst().SImm16 != nil {
		length = int(uint16(wf.Inst().SImm16.IntValue)&0x3f) + 1
	}

	if length >= 2 && length <= 63 {
		wf.execution().PendingClauseLength = length
		wf.execution().ActiveClauseLength = 0
	}

	s.cu.UpdatePCAndSetReady(wf)
	return true, true
}

func (s *SchedulerImpl) evalSDelayALU(
	wf *Wavefront,
) (madeProgress bool, instCompleted bool) {
	wf.execution().DelayALURules = s.decodeDelayALURules(wf)
	s.cu.UpdatePCAndSetReady(wf)
	return true, true
}

func (s *SchedulerImpl) evalSSetPrio(
	wf *Wavefront,
) (madeProgress bool, instCompleted bool) {
	if wf.Inst().SImm16 != nil {
		wf.execution().UserPriority =
			uint8(uint16(wf.Inst().SImm16.IntValue) & 0x3)
	}

	s.cu.UpdatePCAndSetReady(wf)
	return true, true
}

func (s *SchedulerImpl) evalBufferGL0Inv(
	wf *Wavefront,
) (madeProgress bool, instCompleted bool) {
	s.cu.UpdatePCAndSetReady(wf)
	return true, true
}

// recordWaveIssue updates the clause and s_delay_alu state and remembers the
// issue cycles the dependency codes refer to.
func (s *SchedulerImpl) recordWaveIssue(wf *Wavefront, instID uint64) {
	inst := s.cu.instruction(instID)
	if inst == nil {
		return
	}

	exec := wf.execution()
	if exec.PendingClauseLength > 0 {
		s.startPendingClause(wf, inst)
	}

	s.consumeDelayALURules(wf)
	currentCycle := s.cu.comp.Spec.Freq.Cycle(s.cu.CurrentTime())
	exec.LastIssueCycle = currentCycle
	exec.HasIssued = true

	switch inst.ExeUnit {
	case insts.ExeUnitVALU:
		s.recordVALUIssueCycle(wf, currentCycle)
	case insts.ExeUnitScalar, insts.ExeUnitBranch, insts.ExeUnitSpecial:
		exec.LastScalarIssueCycle = currentCycle
		exec.HasScalarIssue = true
	}

	if exec.ActiveClauseLength > 0 {
		if inst.ExeUnit == exec.ActiveClauseExeUnit {
			exec.ActiveClauseLength--
			if exec.ActiveClauseLength == 0 {
				exec.ActiveClauseExeUnit = 0
			}
		} else {
			s.clearClauseState(wf)
		}
	}
}

func (s *SchedulerImpl) startPendingClause(wf *Wavefront, inst *insts.Inst) {
	exec := wf.execution()
	if inst == nil || inst.ExeUnit == insts.ExeUnitSpecial ||
		inst.ExeUnit == insts.ExeUnitScalar || inst.ExeUnit == insts.ExeUnitBranch {
		exec.PendingClauseLength = 0
		return
	}

	exec.ActiveClauseExeUnit = inst.ExeUnit
	exec.ActiveClauseLength = exec.PendingClauseLength
	exec.PendingClauseLength = 0
}

func (s *SchedulerImpl) clearClauseState(wf *Wavefront) {
	exec := wf.execution()
	exec.PendingClauseLength = 0
	exec.ActiveClauseLength = 0
	exec.ActiveClauseExeUnit = 0
}

func (s *SchedulerImpl) recordVALUIssueCycle(
	wf *Wavefront,
	cycle uint64,
) {
	exec := wf.execution()
	if exec.RecentVALUIssueCount < len(exec.RecentVALUIssueCycles) {
		exec.RecentVALUIssueCount++
	}

	for i := exec.RecentVALUIssueCount - 1; i > 0; i-- {
		exec.RecentVALUIssueCycles[i] = exec.RecentVALUIssueCycles[i-1]
	}

	exec.RecentVALUIssueCycles[0] = cycle
}

func (s *SchedulerImpl) decodeDelayALURules(
	wf *Wavefront,
) []wavefront.DelayALURule {
	inst := wf.Inst()
	if inst == nil || inst.SImm16 == nil {
		return nil
	}

	encoded := uint16(inst.SImm16.IntValue)
	instID0 := int(encoded & 0xf)
	instSkip := int((encoded >> 4) & 0x7)
	instID1 := int((encoded >> 7) & 0xf)

	rules := make([]wavefront.DelayALURule, 0, 2)
	if readyCycle, ok := s.delayALUReadyCycle(wf, instID0); ok {
		rules = append(rules, wavefront.DelayALURule{
			InstructionOffset: 0, ReadyCycle: readyCycle})
	}

	if readyCycle, ok := s.delayALUReadyCycle(wf, instID1); ok {
		rules = append(rules, wavefront.DelayALURule{
			InstructionOffset: delayALUInstructionOffset(instSkip),
			ReadyCycle:        readyCycle,
		})
	}

	return rules
}

func (s *SchedulerImpl) delayALUReadyCycle(
	wf *Wavefront,
	depCode int,
) (uint64, bool) {
	exec := wf.execution()
	latency := uint64(delayALUVectorDependencyLatency)

	switch {
	case depCode == 0:
		return 0, false
	case depCode >= 1 && depCode <= 4:
		if depCode > exec.RecentVALUIssueCount {
			return 0, false
		}
		return exec.RecentVALUIssueCycles[depCode-1] + latency, true
	case depCode >= 5 && depCode <= 7:
		index := depCode - 4
		if index > exec.RecentVALUIssueCount {
			return 0, false
		}
		return exec.RecentVALUIssueCycles[index-1] + latency, true
	case depCode >= 9 && depCode <= 11:
		if !exec.HasScalarIssue {
			return 0, false
		}
		return exec.LastScalarIssueCycle + uint64(depCode-8), true
	default:
		return 0, false
	}
}

func (s *SchedulerImpl) consumeDelayALURules(wf *Wavefront) {
	exec := wf.execution()
	if len(exec.DelayALURules) == 0 {
		return
	}

	remaining := make([]wavefront.DelayALURule, 0, len(exec.DelayALURules))
	for _, rule := range exec.DelayALURules {
		if rule.InstructionOffset == 0 {
			continue
		}

		rule.InstructionOffset--
		remaining = append(remaining, rule)
	}

	exec.DelayALURules = remaining
}

func delayALUInstructionOffset(instSkip int) int {
	switch instSkip {
	case 0:
		return 1
	case 1:
		return 2
	case 2:
		return 3
	case 3:
		return 4
	case 4:
		return 5
	case 5:
		return 6
	case 6:
		return 7
	default:
		return 8
	}
}
