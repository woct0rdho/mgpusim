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
	depCtrWaitDrainCycles = 1
	depCtrVaSdstCycles    = 18
	depCtrVaVccCycles     = 16
	depCtrSaSdstCycles    = 7
	depCtrVaSsrcCycles    = 7
)

// evalSWaitCntDepCtr handles the RDNA3.5 dependency-counter wait. Each
// zero-masked counter waits for its producer deadline (VA_VDST uses the wave's
// VA_VDSTNotBefore counter, which clears without extra delay once all prior
// VALU/WMMA VGPR writebacks have retired).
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

	if inst.DepCtrVaVdst == 0 {
		nowCycle := s.cu.comp.Spec.Freq.Cycle(now)
		if sb := wf.scoreboard(); sb != nil && sb.AnyVGPRBusy() {
			exec.WaitCntDepCtrDelay = 0
			return false, false
		}
		if simd := s.cu.simdUnitOrNil(exec.SIMDID); simd != nil &&
			simd.waveWMMAPipeWritebackReady(wf.handle, nowCycle) > nowCycle {
			exec.WaitCntDepCtrDelay = 0
			return false, false
		}
		if s.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
			nowCycle < wf.state().VA_VDSTNotBefore {
			s.cu.comp.TickAt(s.cu.comp.Spec.Freq.NCyclesLater(
				int(wf.state().VA_VDSTNotBefore-nowCycle), now))
			exec.WaitCntDepCtrDelay = 0
			return false, false
		}
	}

	if exec.WaitCntDepCtrDelay == 0 {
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

// instWritesNonVCCSDst reports whether a VALU instruction uses the non-VCC
// scalar-destination path that arms VA_SDST on RDNA 3.5 (SGPR-writing VALU or
// VOP3b with non-VCC SDst including null, verified by gfx1151 hardware sweeps).
func instWritesNonVCCSDst(inst *insts.Inst) bool {
	if inst == nil {
		return false
	}
	if instWritesSGPR(inst) {
		return true
	}
	return inst.FormatType == insts.VOP3b && !instWritesVCC(inst)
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
	if inst.ExeUnit == insts.ExeUnitVALU && instWritesNonVCCSDst(inst) {
		exec.DepCtrVaSdstReady = after(depCtrVaSdstCycles)
	}
	if inst.ExeUnit == insts.ExeUnitVALU && instWritesVCC(inst) {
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
	if s.cu.comp.Spec.ArchitectureType == arch.RDNA35 {
		partition := s.cu.vectorIssuePartition(wf.execution().SIMDID)
		s.cu.triggerGL0Inv(partition)
	}
	// Completing in evalInternal (1 cycle after issue, next issue 1 cycle
	// later) yields the silicon-measured 2.00-cycle buffer_gl0_inv latency
	// (Study 1D: 2.31 cy standalone with loop, 124.88 = 122.88 GL1 + 2.00 cy).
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
		if isTrans32VALU(inst) {
			s.recordTransIssueCycle(wf, readyCycle)
		} else {
			s.recordVALUIssueCycle(wf, readyCycle)
		}
	case insts.ExeUnitScalar:
		exec.LastScalarIssueCycle = currentCycle
		exec.HasScalarIssue = true
	}

	if isWMMAInst(inst) {
		exec.LastIssuedWasWMMA = true
		exec.LastWMMADstReg = operandRegIndex(inst.Dst)
		exec.LastWMMADstRegCount = operandRegCount(inst.Dst)
	} else if inst.ExeUnit == insts.ExeUnitVALU {
		exec.LastIssuedWasWMMA = false
	}

	if exec.ActiveClauseLength > 0 {
		matches := inst.ExeUnit == exec.ActiveClauseExeUnit &&
			(exec.ActiveClauseExeUnit != insts.ExeUnitScalar || inst.FormatType == insts.SMEM)
		if matches {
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
	case "s_delay_alu", "s_nop", "s_clause", "s_setprio":
		return true
	default:
		return false
	}
}

func (s *SchedulerImpl) startPendingClause(wf *Wavefront, inst *insts.Inst) {
	exec := wf.execution()
	if inst == nil || inst.ExeUnit == insts.ExeUnitSpecial ||
		inst.ExeUnit == insts.ExeUnitBranch ||
		(inst.ExeUnit == insts.ExeUnitScalar && inst.FormatType != insts.SMEM) {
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

func (s *SchedulerImpl) recordTransIssueCycle(
	wf *Wavefront,
	readyCycle uint64,
) {
	exec := wf.execution()
	if exec.RecentTransIssueCount < len(exec.RecentTransReadyCycles) {
		exec.RecentTransIssueCount++
	}

	for i := exec.RecentTransIssueCount - 1; i > 0; i-- {
		exec.RecentTransReadyCycles[i] = exec.RecentTransReadyCycles[i-1]
	}

	exec.RecentTransReadyCycles[0] = readyCycle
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
		index := depCode - 4
		if index > exec.RecentTransIssueCount {
			return 0, false
		}
		return exec.RecentTransReadyCycles[index-1], true
	case depCode >= 9 && depCode <= 11:
		if !exec.HasScalarIssue {
			return 0, false
		}
		// SALU_CYCLE_N inserts N idle cycles after the preceding scalar issue
		// (gfx1151 ATT: s_add_i32 -> SALU_CYCLE_1 -> s_cmp_eq_u32 issues at dt=2).
		return exec.LastScalarIssueCycle + uint64(depCode-8) + 1, true
	default:
		return 0, false
	}
}

func delayALURuleReady(exec *wavefront.ExecutionState, rule wavefront.DelayALURule) (uint64, bool) {
	return delayALUReadyCycle(exec, rule.DependencyCode)
}

// delayALURuleReadyForWave resolves an s_delay_alu dependency against both
// the wave's recent-VALU history and its 4-entry hardware tracker window:
// when a wave has >= valuDelayTrackedDepth (5) own ops in flight, its 4-entry
// VALU_DEP_1..4 tracker overflows and saturates to the most recent op's ready
// cycle.
func delayALURuleReadyForWave(
	cu *ComputeUnit,
	wf *Wavefront,
	rule wavefront.DelayALURule,
	cycle uint64,
) (uint64, bool) {
	exec := wf.execution()
	ready, ok := delayALUReadyCycle(exec, rule.DependencyCode)
	if !ok {
		return 0, false
	}
	if cu != nil && cu.comp != nil &&
		cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
		rule.DependencyCode >= 1 && rule.DependencyCode <= 4 &&
		exec.RecentVALUIssueCount > 0 {
		if simd := cu.simdUnitOrNil(exec.SIMDID); simd != nil &&
			simd.waveVALUCreditsAt(wf.handle, cycle) >= valuDelayTrackedDepth &&
			exec.RecentVALUReadyCycles[0] > ready {
			ready = exec.RecentVALUReadyCycles[0]
		}
	}
	return ready, true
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
// tied Src2 read is not a register-file dependency. An intervening VALU
// instruction breaks the forwarding edge.
func wmmaCReuse(exec *wavefront.ExecutionState, next *insts.Inst) bool {
	if !exec.LastIssuedWasWMMA || !isWMMAInst(next) || next.Src2 == nil {
		return false
	}

	return operandRegIndex(next.Src2) == exec.LastWMMADstReg &&
		operandRegCount(next.Src2) == exec.LastWMMADstRegCount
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
