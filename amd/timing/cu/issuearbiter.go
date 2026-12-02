package cu

import (
	"strings"

	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

// An IssueArbiter decides which wavefront can issue instruction
type IssueArbiter struct {
	cu                *ComputeUnit
	scoreboardEnabled bool

	// rotation serves one SIMD per cycle instead of all of them.
	rotation bool
}

// NewIssueArbiter returns a newly created IssueArbiter
func NewIssueArbiter(cu *ComputeUnit) *IssueArbiter { return &IssueArbiter{cu: cu} }
func (a *IssueArbiter) state() *SchedulerState      { return &a.cu.comp.State.Scheduler }

// Arbitrate will take a round-robin fashion at SIMD level. For wavefronts
// in each SIMD, oldest first. With rotation, only the SIMD whose turn it is
// in this cycle is served, and its turn has two VALU slots.
func (a *IssueArbiter) Arbitrate(
	wfPools []*WavefrontPool,
) []*Wavefront {
	if a.isAllWfPoolsEmpty(wfPools) {
		return []*Wavefront{}
	}

	wfToIssue := make([]*Wavefront, 0)
	if a.rotation {
		return a.arbitratePool(wfPools[a.cu.servedSIMD()], wfToIssue)
	}

	for i := 0; i < len(wfPools); i++ {
		simdID := (a.state().LastSIMD + i) % len(wfPools)
		wfToIssue = a.arbitratePool(wfPools[simdID], wfToIssue)
	}

	a.state().LastSIMD = (a.state().LastSIMD + 1) % len(wfPools)

	return wfToIssue
}

// simdTurnVALUSlots is the number of VALU slots in one issue turn of a SIMD
// under issue rotation. A fast VALU instruction takes one slot and any other
// takes both, so a turn issues two fast VALU instructions or one slow one.
const simdTurnVALUSlots = 2

// arbitratePool picks the wavefronts of one SIMD: at most one per type of
// execution unit, with two exceptions. A special instruction, such as s_nop,
// runs in no execution unit, so every ready one issues. The arbiter serves the
// wavefront that has waited longest since its last issue, not merely the oldest
// wavefront, so one wavefront cannot starve the others by keeping the shared
// decoder full. With rotation, the VALU instructions share the VALU slots of
// the SIMD's turn.
func (a *IssueArbiter) arbitratePool(
	wfPool *WavefrontPool,
	wfToIssue []*Wavefront,
) []*Wavefront {
	// A clause only locks issue on its own SIMD, and only while the clause
	// owner is ready to issue. A wave already running in a pipeline must not
	// freeze the other SIMDs or unrelated execution units.
	if clauseWave := a.findClauseWavefront(wfPool); clauseWave != nil &&
		a.canIssueWave(clauseWave) {
		return append(wfToIssue, clauseWave)
	}

	typeMask := make([]bool, 7)
	selectedByType := make([]*Wavefront, 7)
	valuSlots := simdTurnVALUSlots
	for _, handle := range wfPool.ids() {
		wf := wfPool.cu.wave(handle)
		if !a.canIssueWave(wf) {
			continue
		}

		next := wf.NextInst()
		switch {
		case next.ExeUnit == insts.ExeUnitSpecial:
			wfToIssue = append(wfToIssue, wf)
		case a.rotation && next.ExeUnit == insts.ExeUnitVALU:
			if slots := valuSlotsTaken(next); slots <= valuSlots {
				wfToIssue = append(wfToIssue, wf)
				valuSlots -= slots
			}
		case !typeMask[next.ExeUnit]:
			if a.rotation {
				wfToIssue = append(wfToIssue, wf)
			} else {
				selectedByType[next.ExeUnit] = wf
			}
			typeMask[next.ExeUnit] = true
		default:
			if a.rotation {
				break
			}

			candidate := selectedByType[next.ExeUnit]
			if candidate == nil || issueBefore(wf, candidate) {
				selectedByType[next.ExeUnit] = wf
			}
		}
	}

	if !a.rotation {
		for _, wf := range selectedByType {
			if wf != nil {
				wfToIssue = append(wfToIssue, wf)
			}
		}
	}

	return wfToIssue
}

// issueBefore reports whether a should issue before b at the same execution
// unit. A higher user priority wins; otherwise a wavefront that has never
// issued, or that has waited longer since its last issue, goes first. The UID
// makes the order deterministic when issue times tie.
func issueBefore(a, b *Wavefront) bool {
	aexec, bexec := a.execution(), b.execution()
	if aexec.UserPriority != bexec.UserPriority {
		return aexec.UserPriority > bexec.UserPriority
	}

	if aexec.HasIssued != bexec.HasIssued {
		return !aexec.HasIssued
	}

	if aexec.LastIssueCycle != bexec.LastIssueCycle {
		return aexec.LastIssueCycle < bexec.LastIssueCycle
	}

	return a.UID < b.UID
}

// canIssueWave reports whether a wavefront's next instruction may issue now.
func (a *IssueArbiter) canIssueWave(wf *Wavefront) bool {
	if wf.execution().State != wavefront.WfReady {
		return false
	}

	next := wf.NextInst()
	if next == nil {
		return false
	}

	if a.cu.sccBranchWaits(wf, next) {
		return false
	}

	exec := wf.execution()
	if a.cu.CurrentTime() < exec.BranchRedirectNotBefore {
		return false
	}

	if exec.ActiveClauseLength > 0 && next.ExeUnit != exec.ActiveClauseExeUnit {
		return false
	}

	if a.scoreboardEnabled && wf.scoreboard() != nil {
		cReuse := wmmaCReuse(exec, next)
		if wf.scoreboard().HasHazardWithCReuse(next, cReuse) {
			return false
		}
	}

	if a.waveBlockedByDelayALU(wf) {
		return false
	}

	if isWMMAInst(next) {
		now := a.cu.comp.Spec.Freq.Cycle(a.cu.CurrentTime())
		simd := a.cu.simdUnit(exec.SIMDID)
		if !simd.canAcceptWMMA(now) {
			return false
		}
	} else if a.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
		next.ExeUnit == insts.ExeUnitVALU {
		now := a.cu.comp.Spec.Freq.Cycle(a.cu.CurrentTime())
		simd := a.cu.simdUnit(exec.SIMDID)
		if !simd.canAcceptVALU(now) {
			return false
		}
	}

	return true
}

func (a *IssueArbiter) findClauseWavefront(
	wfPool *WavefrontPool,
) *Wavefront {
	for _, wf := range wfPool.waves() {
		if !a.waveHasClauseLock(wf) {
			continue
		}

		return wf
	}

	return nil
}

func (a *IssueArbiter) waveHasClauseLock(wf *Wavefront) bool {
	exec := wf.execution()
	if exec.ActiveClauseLength > 0 {
		return true
	}

	// A pending clause only locks issue once its owner can actually enter the
	// clause. A wave waiting in s_waitcnt must not starve the other waves.
	return exec.PendingClauseLength > 0 &&
		exec.State == wavefront.WfReady && wf.NextInst() != nil
}

func (a *IssueArbiter) waveBlockedByDelayALU(wf *Wavefront) bool {
	currentCycle := a.cu.comp.Spec.Freq.Cycle(a.cu.CurrentTime())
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

// valuSlotsTaken returns how many of the VALU slots of a SIMD's turn the
// instruction takes.
func valuSlotsTaken(inst *insts.Inst) int {
	if isFastVALU(inst) {
		return 1
	}

	return simdTurnVALUSlots
}

// isFastVALU reports whether a VALU instruction is of the fast class, two of
// which issue in one turn of a SIMD: all it reads is two sources, each one
// 32-bit vector register, and all it writes is one 32-bit vector register of
// 32-bit elements, as v_add_f32 v2, v2, v6 and v_mul_lo_u32 v2, v2, v4 do.
// Anything else is slow: an instruction with three sources (v_fma_f32), with
// a 64-bit operand (v_mov_b64, v_fma_f64, v_pk_fma_f32), with a scalar
// register or a constant as a source (v_add_u32 v1, s6, v1), with VCC as an
// implicit operand (v_cndmask_b32, v_addc_co_u32), with a second, scalar
// result (v_sub_co_u32 v2, s[10:11], v2, v6), or with packed, 16-bit or 8-bit
// elements (v_pk_add_f16, v_and_b32_sdwa with a word select).
func isFastVALU(inst *insts.Inst) bool {
	if inst.Src0 == nil || inst.Src1 == nil || inst.Src2 != nil || inst.SDst != nil {
		return false
	}

	return isOneVReg(inst.Src0) && isOneVReg(inst.Src1) && isOneVReg(inst.Dst) &&
		!usesVCCImplicitly(inst) && !hasNarrowElements(inst)
}

// usesVCCImplicitly reports whether the instruction reads or writes VCC
// without naming it as an operand. These are the VOP2 encodings of
// v_cndmask_b32, which selects on VCC, and of the carry instructions
// v_add_co_u32, v_sub_co_u32, v_subrev_co_u32, v_addc_co_u32, v_subb_co_u32
// and v_subbrev_co_u32, which write the carry to VCC and, the last three,
// read it. Their VOP3 encodings name the scalar operand as Src2 or SDst.
func usesVCCImplicitly(inst *insts.Inst) bool {
	if inst.FormatType != insts.VOP2 {
		return false
	}

	return inst.Opcode == 0 || (inst.Opcode >= 25 && inst.Opcode <= 30)
}

// hasNarrowElements reports whether the instruction works on elements
// narrower than its 32-bit registers. An SDWA instruction says so when it
// selects a word or a byte of a source or of the destination. For the other
// opcodes with 16-bit elements, or several elements packed into a register,
// the decode table records the width of the operand registers only, so the
// instruction's name has to tell.
func hasNarrowElements(inst *insts.Inst) bool {
	if inst.IsSdwa && (inst.Src0Sel != insts.SDWASelectDWord ||
		inst.Src1Sel != insts.SDWASelectDWord || inst.DstSel != insts.SDWASelectDWord) {
		return true
	}

	name := inst.InstName

	return strings.Contains(name, "16") || strings.Contains(name, "_pk_") ||
		strings.Contains(name, "_pack_")
}

// isOneVReg reports whether the operand is a single 32-bit vector register.
func isOneVReg(o *insts.Operand) bool {
	return o != nil && o.OperandType == insts.RegOperand && o.Register != nil &&
		o.Register.IsVReg() && o.RegCount <= 1
}

// sccBranchWaits reports whether the instruction is a conditional branch on
// SCC that must still wait after a scalar ALU instruction. The compute unit
// then wakes when the wait is over, so that it can go idle meanwhile. Issue
// and the wake-ups for issue turns both ask it.
func (cu *ComputeUnit) sccBranchWaits(wf *Wavefront, next *insts.Inst) bool {
	notBefore := wf.execution().SCCBranchNotBefore
	if !isSCCBranch(next) || cu.CurrentTime() >= notBefore {
		return false
	}

	cu.comp.TickAt(notBefore)

	return true
}

func (a *IssueArbiter) moveToNextSIMD(wfPools []*WavefrontPool) {
	a.state().LastSIMD++
	if a.state().LastSIMD >= len(wfPools) {
		a.state().LastSIMD = 0
	}
}

func (a *IssueArbiter) isAllWfPoolsEmpty(wfPools []*WavefrontPool) bool {
	for _, wfPool := range wfPools {
		if len(wfPool.ids()) != 0 {
			return false
		}
	}
	return true
}
