package cu

import (
	"github.com/sarchlab/akita/v5/sim/timing"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

// The RDNA3.5 dependency counters are architectural waits: the SC waitcnt
// pair decodes the instruction, and these constants give each counter a small
// conservative drain time when its mask is satisfied. They are not calibration
// values.
const (
	waitCntDepCtrVaVdstLatency = 12
	depCtrWaitDrainCycles      = 1
	depCtrVaSdstCycles         = 18
	depCtrVaVccCycles          = 16
	depCtrSaSdstCycles         = 7
	depCtrVaSsrcCycles         = 7
)

// evalSWaitCntDepCtr handles the RDNA3.5 dependency-counter wait. A wait that
// names only VA_VDST drains the vector ALU results; the other counters are
// treated as satisfied, because vector-memory dependencies are covered by
// s_waitcnt vmcnt.
func (s *SchedulerImpl) evalSWaitCntDepCtr(
	wf *Wavefront,
) (madeProgress bool, instCompleted bool) {
	inst := wf.Inst()
	exec := wf.execution()
	now := s.cu.CurrentTime()

	if inst.DepCtrVaSdst == 0 && now < exec.DepCtrVaSdstReady {
		s.cu.comp.TickAt(exec.DepCtrVaSdstReady)
		return false, false
	}
	if inst.DepCtrVaVcc == 0 && now < exec.DepCtrVaVccReady {
		s.cu.comp.TickAt(exec.DepCtrVaVccReady)
		return false, false
	}
	if inst.DepCtrSaSdst == 0 && now < exec.DepCtrSaSdstReady {
		s.cu.comp.TickAt(exec.DepCtrSaSdstReady)
		return false, false
	}
	if inst.DepCtrVaSsrc == 0 && now < exec.DepCtrVaSsrcReady {
		s.cu.comp.TickAt(exec.DepCtrVaSsrcReady)
		return false, false
	}

	usesOnlyVaVdst := inst.DepCtrHoldCnt == 1 &&
		inst.DepCtrSaSdst == 1 &&
		inst.DepCtrVaSdst == 7 &&
		inst.DepCtrVaSsrc == 1 &&
		inst.DepCtrVaVcc == 1 &&
		inst.DepCtrVmVsrc == 7

	if usesOnlyVaVdst && inst.DepCtrVaVdst == 0 {
		if sb := wf.scoreboard(); sb != nil && sb.AnyVGPRBusy() {
			exec.WaitCntDepCtrDelay = 0
			return false, false
		}

		if exec.WaitCntDepCtrDelay == 0 {
			exec.WaitCntDepCtrDelay = waitCntDepCtrVaVdstLatency
			return false, false
		}
	} else if exec.WaitCntDepCtrDelay == 0 {
		// RDNA3.5 dependency-counter waits occupy their issue/retire slot
		// for at least the drain cycle even when every producer has already
		// reached its deadline.
		exec.WaitCntDepCtrDelay = depCtrWaitDrainCycles
		return false, false
	}

	exec.WaitCntDepCtrDelay--
	if exec.WaitCntDepCtrDelay > 0 {
		return false, false
	}

	exec.WaitCntDepCtrDelay = 0
	s.cu.UpdatePCAndSetReady(wf)
	return true, true
}

// noteDepCtrProducer arms the dependency-counter deadlines from an issued
// producer instruction.
func (s *SchedulerImpl) noteDepCtrProducer(wf *Wavefront, inst *insts.Inst) {
	if s.cu.comp.Spec.ArchitectureType != arch.RDNA35 || inst == nil {
		return
	}
	now := s.cu.CurrentTime()
	exec := wf.execution()
	after := func(n int) timing.VTimeInPicoSec {
		return s.cu.comp.Spec.Freq.NCyclesLater(n, now)
	}
	if inst.ExeUnit == insts.ExeUnitVALU && inst.Dst != nil &&
		inst.Dst.Register != nil && inst.Dst.Register.IsSReg() {
		exec.DepCtrVaSdstReady = after(depCtrVaSdstCycles)
	}
	if inst.FormatType == insts.VOPC {
		exec.DepCtrVaVccReady = after(depCtrVaVccCycles)
	}
	if inst.ExeUnit == insts.ExeUnitScalar && inst.Dst != nil &&
		inst.Dst.Register != nil && inst.Dst.Register.IsSReg() {
		exec.DepCtrSaSdstReady = after(depCtrSaSdstCycles)
	}
	if inst.ExeUnit == insts.ExeUnitVALU && scalarSourceOperand(inst) {
		exec.DepCtrVaSsrcReady = after(depCtrVaSsrcCycles)
	}
}

func scalarSourceOperand(inst *insts.Inst) bool {
	for _, op := range []*insts.Operand{inst.Src0, inst.Src1, inst.Src2} {
		if op != nil && op.OperandType == insts.RegOperand &&
			op.Register != nil && op.Register.IsSReg() {
			return true
		}
	}
	return false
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

func (s *SchedulerImpl) evalSPrefetchDistance(
	wf *Wavefront,
) (madeProgress bool, instCompleted bool) {
	if wf.Inst().SImm16 != nil {
		d := int(uint16(wf.Inst().SImm16.IntValue) & 0x3)
		if d >= 1 && d <= 3 {
			wf.execution().PrefetchDistance = d
		}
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
// issue cycles the dependency codes refer to. readyCycle is the cycle at which
// the instruction's result becomes available: the WMMA pipe completion for a
// WMMA, or the architecture result latency for other instructions.
func (s *SchedulerImpl) recordWaveIssue(
	wf *Wavefront, instID uint64, readyCycle uint64,
) {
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
	s.noteDepCtrProducer(wf, inst)

	exec.LastIssuedExeUnit = inst.ExeUnit
	switch inst.ExeUnit {
	case insts.ExeUnitVALU:
		exec.LastVALUIssueCycle = currentCycle
		s.recordVALUIssueCycle(wf, readyCycle)
	case insts.ExeUnitScalar:
		exec.LastScalarIssueCycle = currentCycle
		exec.HasScalarIssue = true
	}

	if isWMMAInst(inst) {
		exec.LastIssuedWasWMMA = true
		exec.LastWMMADstReg = operandRegIndex(inst.Dst)
		exec.LastWMMADstRegCount = operandRegCount(inst.Dst)
	} else if !isZeroCycleSpecial(inst) {
		// A zero-cycle special, notably s_delay_alu, does not break the
		// hardware C-reuse forwarding edge between adjacent WMMAs.
		exec.LastIssuedWasWMMA = false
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

func isZeroCycleSpecial(inst *insts.Inst) bool {
	if inst == nil || inst.ExeUnit != insts.ExeUnitSpecial {
		return false
	}

	switch inst.InstName {
	case "s_delay_alu", "s_nop", "s_clause", "s_setprio", "buffer_gl0_inv":
		return true
	default:
		return false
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
	readyCycle uint64,
) {
	exec := wf.execution()
	if exec.RecentVALUIssueCount < len(exec.RecentVALUReadyCycles) {
		exec.RecentVALUIssueCount++
	}

	for i := exec.RecentVALUIssueCount - 1; i > 0; i-- {
		exec.RecentVALUReadyCycles[i] = exec.RecentVALUReadyCycles[i-1]
	}

	exec.RecentVALUReadyCycles[0] = readyCycle
}

func (s *SchedulerImpl) decodeDelayALURules(
	wf *Wavefront,
) []wavefront.DelayALURule {
	return decodeDelayALURulesForInst(wf.Inst())
}

func decodeDelayALURulesForInst(inst *insts.Inst) []wavefront.DelayALURule {
	if inst == nil || inst.SImm16 == nil {
		return nil
	}

	encoded := uint16(inst.SImm16.IntValue)
	instID0 := int(encoded & 0xf)
	instSkip := int((encoded >> 4) & 0x7)
	instID1 := int((encoded >> 7) & 0xf)

	rules := make([]wavefront.DelayALURule, 0, 2)
	if instID0 != 0 {
		rules = append(rules, wavefront.DelayALURule{
			InstructionOffset: 0,
			DependencyCode:    instID0,
		})
	}

	if instID1 != 0 {
		rules = append(rules, wavefront.DelayALURule{
			InstructionOffset: delayALUInstructionOffset(instSkip),
			DependencyCode:    instID1,
		})
	}

	return rules
}

// delayALUReadyCycle resolves an s_delay_alu dependency against the wave's
// current VALU/scalar issue history. It is evaluated when the target
// instruction reaches the head of the wave, not when the marker executes, so
// intervening VALU instructions are counted from the target's perspective.
func delayALUReadyCycle(
	exec *wavefront.ExecutionState,
	depCode int,
) (uint64, bool) {
	switch {
	case depCode == 0:
		return 0, false
	case depCode >= 1 && depCode <= 4:
		if depCode > exec.RecentVALUIssueCount {
			return 0, false
		}
		return exec.RecentVALUReadyCycles[depCode-1], true
	case depCode >= 5 && depCode <= 7:
		// TRANS32 producers are not distinguished from ordinary VALU
		// producers yet. The WMMA probe uses VALU_DEP codes.
		index := depCode - 4
		if index > exec.RecentVALUIssueCount {
			return 0, false
		}
		return exec.RecentVALUReadyCycles[index-1], true
	case depCode >= 9 && depCode <= 11:
		if !exec.HasScalarIssue {
			return 0, false
		}
		return exec.LastScalarIssueCycle + uint64(depCode-8), true
	default:
		return 0, false
	}
}

func delayALURuleReady(exec *wavefront.ExecutionState, rule wavefront.DelayALURule) (uint64, bool) {
	return delayALUReadyCycle(exec, rule.DependencyCode)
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
	// INSTSKIP is the number of instructions between s_delay_alu and the
	// target. SAME (0) targets the next instruction, NEXT (1) the second,
	// SKIP_1 (2) the third, and so on. Values 6 and 7 are reserved; clamping
	// to SKIP_4 is the conservative choice.
	return min(instSkip, 5)
}

// wmmaCReuse reports whether the next WMMA forwards its accumulator from the
// immediately preceding WMMA. The pipe forwards the C fragment in place, so the
// tied Src2 read is not a register-file dependency. An intervening instruction
// breaks the forwarding edge.
func wmmaCReuse(exec *wavefront.ExecutionState, next *insts.Inst) bool {
	if !exec.LastIssuedWasWMMA || !isWMMAInst(next) || next.Src2 == nil {
		return false
	}

	return operandRegIndex(next.Src2) == exec.LastWMMADstReg &&
		operandRegCount(next.Src2) == exec.LastWMMADstRegCount
}

// wmmaHasDistinctMatrixOperands reports whether a WMMA reads two distinct VGPR
// ranges for its A (Src0) and B (Src1) matrix fragments.
func wmmaHasDistinctMatrixOperands(inst *insts.Inst) bool {
	if !isWMMAInst(inst) || inst.Src0 == nil || inst.Src1 == nil {
		return false
	}

	return operandRegIndex(inst.Src0) != operandRegIndex(inst.Src1) ||
		operandRegCount(inst.Src0) != operandRegCount(inst.Src1)
}

func operandRegIndex(op *insts.Operand) int {
	if op == nil || op.Register == nil {
		return -1
	}

	return op.Register.RegIndex()
}

func operandRegCount(op *insts.Operand) int {
	if op == nil {
		return 0
	}
	if op.RegCount < 1 {
		return 1
	}

	return op.RegCount
}
