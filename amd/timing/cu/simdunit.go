package cu

import (
	"strings"

	"github.com/sarchlab/akita/v5/sim/hooking"
	"github.com/sarchlab/akita/v5/sim/tasks"
	"github.com/sarchlab/akita/v5/sim/timing"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/emu"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

// A SIMDUnit performs branch operations
type SIMDUnit struct {
	hooking.HookableBase

	cu    *ComputeUnit
	index int

	name      string
	taskNames unitNames

	alu emu.ALU

	// Pipeline mode fields (used when scoreboardEnabled)
	pipelineCapacity int

	scoreboardEnabled bool

	// issueOverlap releases the wavefront for its next issue during the last
	// execute cycle of an instruction (pipeline mode only).
	issueOverlap bool

	// uniformCycles gives f64 instructions the same execution time as others.
	uniformCycles bool

	NumSinglePrecisionUnit int
}

// NewSIMDUnit creates a new branch unit, injecting the dependency of
// the compute unit.
func NewSIMDUnit(
	cu *ComputeUnit,
	name string,
	alu emu.ALU,
) *SIMDUnit {
	u := new(SIMDUnit)
	u.name = name
	u.taskNames = makeUnitNames(name)
	u.cu = cu
	u.alu = alu

	u.NumSinglePrecisionUnit = 16

	return u
}

// CanAcceptWave checks if the buffer of the read stage is occupied or not
func (u *SIMDUnit) CanAcceptWave() bool {
	if u.scoreboardEnabled {
		return len(u.state().Slots) < u.pipelineCapacity
	}
	return u.state().Exec == 0
}

// IsIdle checks if the buffer of the read stage is occupied or not
func (u *SIMDUnit) IsIdle() bool {
	if u.scoreboardEnabled {
		u.state().Idle = len(u.state().Slots) == 0
		return u.state().Idle
	}
	u.state().Idle = (u.state().Exec == 0)
	return u.state().Idle
}

// AcceptWave moves one wavefront into the read buffer of the branch unit
func (u *SIMDUnit) AcceptWave(wave *Wavefront) {
	cycleLeft := 64 / u.NumSinglePrecisionUnit
	if u.cu.comp.Spec.ArchitectureType == arch.RDNA35 {
		// RDNA3.5 issues one VALU instruction per SIMD per cycle, including a
		// wave32 VOPD. The four-cycle value is the dependency latency used by
		// the GCN3 model, not the independent-instruction throughput.
		cycleLeft = 1
	}
	if !u.uniformCycles && strings.Contains(wave.Inst().InstName, "f64") {
		cycleLeft = 64 / (u.NumSinglePrecisionUnit / 2)
	}
	if isWMMAInst(wave.Inst()) {
		cycleLeft = wmmaExecutionCycles
	}
	if isVOPDInst(wave.Inst()) {
		cycleLeft = vopdExecutionCycles
	}

	if u.scoreboardEnabled {
		slot := SIMDSlotState{
			WF:     u.cu.useWave(wave),
			Cycles: cycleLeft,
			Inst:   wave.InstID(),
		}
		u.state().Slots = append(u.state().Slots, slot)
		u.state().Slots[len(u.state().Slots)-1].Task = u.logPipelineTaskStart(wave.InstID())
		return
	}

	u.state().Exec = u.cu.useWave(wave)
	u.state().Cycles = cycleLeft
	u.state().Task = u.logPipelineTaskStart(u.cu.wave(u.state().Exec).InstID())
}

// canAcceptWMMA reports whether the SIMD's shared 8-entry post-issue vector
// FIFO and main VALU/TRANS32 execution array can accept another WMMA at now.
func (u *SIMDUnit) canAcceptWMMA(now uint64) bool {
	u.pruneWMMAPipe(now)
	u.pruneVALUCredits(now)
	st := u.state()
	return now >= st.VALUIssueFreeAt &&
		now >= st.TransIssueFreeAt &&
		len(st.VALUCredits) < valuPostIssueDepth
}

// canAcceptWMMAAt is the read-only counterpart of canAcceptWMMA for
// diagnostic sampling without mutating FIFO slices.
func (u *SIMDUnit) canAcceptWMMAAt(cycle uint64) bool {
	st := u.state()
	return cycle >= st.VALUIssueFreeAt &&
		cycle >= st.TransIssueFreeAt &&
		u.valuCreditsAt(cycle) < valuPostIssueDepth
}

// canAcceptSALUFromVALUQueue reports whether wf may dispatch a scalar ALU
// instruction past the SIMD's 8-entry post-issue vector queue (7 buffered
// entries + 1 front-end staging slot). Silicon ATT (a_b6_dly1md_m11,
// b2_nodly_m01, vmov7_w2_m11) and Study A/B1 PMCs show that when all 8 vector
// credits are occupied, only the wave whose own vector op sits in the 8th
// staging slot stalls on a following SALU (SQ_WAIT_INST_SCA); peer waves and
// subsequent SALUs after that staging slot drains issue without stalling.
func (u *SIMDUnit) canAcceptSALUFromVALUQueue(wf *Wavefront, now uint64) bool {
	u.pruneWMMAPipe(now)
	u.pruneVALUCredits(now)
	credits := u.state().VALUCredits
	if len(credits) < valuPostIssueDepth || wf == nil {
		return true
	}
	return credits[len(credits)-1].WF != wf.handle
}

// canAcceptSALUFromVALUQueueAt is the read-only counterpart for diagnostics.
func (u *SIMDUnit) canAcceptSALUFromVALUQueueAt(wf *Wavefront, cycle uint64) bool {
	if wf == nil {
		return true
	}
	active := 0
	var lastWF waveHandle
	for _, c := range u.state().VALUCredits {
		if c.FreeCycle > cycle {
			active++
			lastWF = c.WF
		}
	}
	if active < valuPostIssueDepth {
		return true
	}
	return lastWF != wf.handle
}

// nextVALUCreditFreeCycle returns the earliest cycle at which a credit in the
// shared 8-entry post-issue FIFO frees, or now if a slot is already available.
func (u *SIMDUnit) nextVALUCreditFreeCycle(now uint64) uint64 {
	u.pruneVALUCredits(now)
	credits := u.state().VALUCredits
	if len(credits) < valuPostIssueDepth {
		return now
	}
	earliest := credits[0].FreeCycle
	for _, c := range credits[1:] {
		if c.FreeCycle < earliest {
			earliest = c.FreeCycle
		}
	}
	return earliest
}

// valuCreditsAt counts active post-issue vector FIFO credits at cycle without
// mutating state.
func (u *SIMDUnit) valuCreditsAt(cycle uint64) int {
	credits := 0
	for _, c := range u.state().VALUCredits {
		if c.FreeCycle > cycle {
			credits++
		}
	}
	return credits
}

// waveVALUCreditsAt counts active post-issue vector FIFO credits owned by wf
// at cycle without mutating state.
func (u *SIMDUnit) waveVALUCreditsAt(wf waveHandle, cycle uint64) int {
	credits := 0
	for _, c := range u.state().VALUCredits {
		if c.FreeCycle > cycle && c.WF == wf {
			credits++
		}
	}
	return credits
}

// waveWMMAPipeWritebackReady returns the latest VGPR writeback completion
// cycle among in-flight WMMAs owned by wf on this SIMD.
func (u *SIMDUnit) waveWMMAPipeWritebackReady(wf waveHandle, now uint64) uint64 {
	ready := now
	for _, e := range u.state().WMMAPipe {
		if e.WF == wf {
			wb := e.End + wmmaWritebackTailCycles
			if wb > ready {
				ready = wb
			}
		}
	}
	return ready
}

// canAcceptVALU reports whether the SIMD's main-pipe post-issue FIFO has a
// free slot for a non-WMMA VALU or VOPD instruction at the given cycle.
func (u *SIMDUnit) canAcceptVALU(now uint64) bool {
	return u.canAcceptVALUFor(nil, now)
}

// canAcceptVALUFor reports whether the SIMD can accept the specific non-WMMA
// VALU, VOPD, or TRANS32 instruction at now. TRANS32 instructions use their
// own 4-pass issue port and TransFIFO in parallel with the main VALU pipe.
func (u *SIMDUnit) canAcceptVALUFor(inst *insts.Inst, now uint64) bool {
	u.pruneWMMAPipe(now)
	u.pruneVALUCredits(now)
	u.pruneVALUFIFO(now)
	u.pruneTransFIFO(now)
	st := u.state()
	if isTrans32VALU(inst) {
		if now < st.TransIssueFreeAt {
			return false
		}
		if len(st.WMMAPipe) > 0 && st.WMMAPipeReady > now {
			return len(st.VALUCredits) < valuPostIssueDepth
		}
		pending := 0
		for _, entry := range st.TransFIFO {
			if entry.ExecCycle > now {
				pending++
			}
		}
		return pending < valuFIFODepth
	}
	if now < st.VALUIssueFreeAt || len(st.VALUCredits) >= valuPostIssueDepth {
		return false
	}
	if len(st.WMMAPipe) > 0 && st.WMMAPipeReady > now {
		// While the shared pipe is servicing a WMMA, VALU/VOPD instructions
		// share the 8-credit post-issue queue rather than being double-gated
		// by the ordinary-VALU RAW backlog.
		return true
	}
	pending := 0
	for _, entry := range st.VALUFIFO {
		if entry.ExecCycle > now {
			pending++
		}
	}
	return pending < valuFIFODepth
}

// canAcceptVALUAt is the read-only counterpart of canAcceptVALU for
// diagnostic sampling without mutating FIFO slices.
func (u *SIMDUnit) canAcceptVALUAt(cycle uint64) bool {
	return u.canAcceptVALUForAt(nil, cycle)
}

// canAcceptVALUForAt is the read-only counterpart of canAcceptVALUFor.
func (u *SIMDUnit) canAcceptVALUForAt(inst *insts.Inst, cycle uint64) bool {
	st := u.state()
	if isTrans32VALU(inst) {
		if cycle < st.TransIssueFreeAt {
			return false
		}
		wmma := 0
		for _, e := range st.WMMAPipe {
			if e.End > cycle {
				wmma++
			}
		}
		if wmma > 0 && st.WMMAPipeReady > cycle {
			return u.valuCreditsAt(cycle) < valuPostIssueDepth
		}
		pending := 0
		for _, entry := range st.TransFIFO {
			if entry.ReadyCycle > cycle && entry.ExecCycle > cycle {
				pending++
			}
		}
		return pending < valuFIFODepth
	}
	if cycle < st.VALUIssueFreeAt || u.valuCreditsAt(cycle) >= valuPostIssueDepth {
		return false
	}
	wmma := 0
	for _, e := range st.WMMAPipe {
		if e.End > cycle {
			wmma++
		}
	}
	if wmma > 0 && st.WMMAPipeReady > cycle {
		return true
	}
	pending := 0
	for _, entry := range st.VALUFIFO {
		if entry.ReadyCycle > cycle && entry.ExecCycle > cycle {
			pending++
		}
	}
	return pending < valuFIFODepth
}

// nextVALUIssueReadyCycle returns the earliest cycle at which the multi-pass
// issue port for inst becomes free, or now if already free.
func (u *SIMDUnit) nextVALUIssueReadyCycle(inst *insts.Inst, now uint64) uint64 {
	st := u.state()
	if isTrans32VALU(inst) {
		if st.TransIssueFreeAt > now {
			return st.TransIssueFreeAt
		}
		return now
	}
	ready := now
	if st.VALUIssueFreeAt > ready {
		ready = st.VALUIssueFreeAt
	}
	if isWMMAInst(inst) && st.TransIssueFreeAt > ready {
		ready = st.TransIssueFreeAt
	}
	return ready
}

// pruneVALUFIFO releases entries whose result is ready at or before now.
func (u *SIMDUnit) pruneVALUFIFO(now uint64) {
	fifo := u.state().VALUFIFO
	kept := fifo[:0]
	for _, entry := range fifo {
		if entry.ReadyCycle > now {
			kept = append(kept, entry)
		}
	}
	u.state().VALUFIFO = kept
}

// pruneTransFIFO releases TRANS32 entries whose result is ready at or before now.
func (u *SIMDUnit) pruneTransFIFO(now uint64) {
	fifo := u.state().TransFIFO
	kept := fifo[:0]
	for _, entry := range fifo {
		if entry.ReadyCycle > now {
			kept = append(kept, entry)
		}
	}
	u.state().TransFIFO = kept
}

// waveVALUFIFOReady returns the latest result-ready cycle among the in-flight
// VALU FIFO, TRANS32 FIFO, and WMMA pipe entries of one wave (drain point for
// s_getreg_b32).
func (u *SIMDUnit) waveVALUFIFOReady(wf waveHandle, now uint64) uint64 {
	ready := now
	for _, entry := range u.state().VALUFIFO {
		if entry.WF == wf && entry.ReadyCycle > ready {
			ready = entry.ReadyCycle
		}
	}
	for _, entry := range u.state().TransFIFO {
		if entry.WF == wf && entry.ReadyCycle > ready {
			ready = entry.ReadyCycle
		}
	}
	if wmmaReady := u.waveWMMAPipeWritebackReady(wf, now); wmmaReady > ready {
		ready = wmmaReady
	}
	return ready
}

// valuDelayALUReady computes the s_delay_alu VALU_DEP_* release cycle for an
// instruction admitted behind k older occupied credits in the 8-entry vector
// FIFO. The back-end execution queue holds valuDelayTrackedDepth (5) entries;
// ops admitted directly into it release after opDelayLatency, while ops sitting
// in the 3-entry front-end admission buffer release when the (k-4)-th oldest
// credit frees and promotes them into the 5-entry queue.
func (u *SIMDUnit) valuDelayALUReady(now uint64, k int, opDelayLatency uint64) uint64 {
	delayReady := now + opDelayLatency
	if k >= valuDelayTrackedDepth {
		freeAt := u.state().VALUCredits[k-valuDelayTrackedDepth].FreeCycle
		promoteTail := valuDelayQueueTailCycles - (wmmaDelayALULatency - opDelayLatency)
		if q := freeAt + promoteTail; q > delayReady {
			delayReady = q
		}
	}
	return delayReady
}

// chargeVALUInstruction admits an ordinary VALU or VOPD instruction into the
// per-SIMD post-issue FIFO. Stage 1 may issue dependent VALU instructions
// ahead of their producer (including behind a WMMA); Stage 2 enforces the
// in-order pipe, operand readiness, and 5-cycle result latency.
func (u *SIMDUnit) chargeVALUInstruction(
	wf *Wavefront, inst *insts.Inst, now uint64,
) (ready uint64, delayReady uint64, ok bool) {
	_, ready, delayReady, ok = u.chargeVALUInstructionWithExec(wf, inst, now)
	return ready, delayReady, ok
}

func (u *SIMDUnit) chargeVALUInstructionWithExec(
	wf *Wavefront, inst *insts.Inst, now uint64,
) (execEnd uint64, ready uint64, delayReady uint64, ok bool) {
	if !u.canAcceptVALUFor(inst, now) {
		return 0, 0, 0, false
	}
	var wfHandle waveHandle
	var instID uint64
	depReady := now
	nonWMMADepReady := now
	if wf != nil {
		wfHandle = wf.handle
		instID = wf.InstID()
		if wf.scoreboard() != nil {
			depReady, nonWMMADepReady = wf.scoreboard().VALUDependencyCycles(inst, now)
		}
	}
	if isTrans32VALU(inst) {
		execEnd, ready, delayReady = u.chargeTrans32Instruction(
			wfHandle, instID, inst, now, depReady,
		)
		return execEnd, ready, delayReady, true
	}

	passes := valuPipePasses(inst)
	opDelayLatency := passes - 1 + valuFIFOLatency
	if passes > 1 {
		u.state().VALUIssueFreeAt = now + passes
	}

	if len(u.state().WMMAPipe) > 0 && u.state().WMMAPipeReady > now {
		execEnd, ready, delayReady = u.chargeQueuedVALUInstruction(
			wfHandle, instID, inst, now, depReady, nonWMMADepReady, passes, opDelayLatency,
		)
		return execEnd, ready, delayReady, true
	}

	u.chargeVALUCredit(wfHandle, now, passes)
	u.state().LastOpWasVALU = true
	u.invalidateWMMACReuseIfOverwritten(wfHandle, inst)
	exec := max(now, depReady)
	pipeEnd := max(now, nonWMMADepReady) + passes
	if fifo := u.state().VALUFIFO; len(fifo) > 0 {
		last := fifo[len(fifo)-1]
		exec = max(exec, last.ExecCycle+1)
		pipeEnd = max(pipeEnd, last.PipeEnd+passes)
	}
	execEnd = exec + passes - 1
	ready = execEnd + valuFIFOLatency
	u.state().VALUFIFO = append(u.state().VALUFIFO, VALUFIFOEntry{
		WF: wfHandle, Inst: instID, ExecCycle: execEnd, PipeEnd: pipeEnd, ReadyCycle: ready,
	})
	return execEnd, ready, ready, true
}

func valuPipePasses(inst *insts.Inst) uint64 {
	switch {
	case isQuarterRateVALU(inst):
		return quarterRateVALUPasses
	case isHalfRateVALU(inst):
		return halfRateVALUPasses
	default:
		return 1
	}
}

func (u *SIMDUnit) chargeTrans32Instruction(
	wfHandle waveHandle, instID uint64, inst *insts.Inst,
	now, depReady uint64,
) (execEnd, ready, delayReady uint64) {
	st := u.state()
	st.TransIssueFreeAt = now + trans32PipePasses
	u.invalidateWMMACReuseIfOverwritten(wfHandle, inst)
	behindWMMA := len(st.WMMAPipe) > 0 && st.WMMAPipeReady > now
	exec := now
	if st.TransPipeReady > exec {
		exec = st.TransPipeReady
	}
	if behindWMMA {
		// On RDNA 3.5, WMMA occupies the SIMD vector/matrix execution array
		// and prevents TRANS32 from overlapping with it (attn-pipe-probe
		// Study 1 ATT s1_m10/m12/m18/m19: TRANS32 issues into the shared
		// 8-entry post-issue vector FIFO at the 4-cycle Stage-1 port rate,
		// executes after WMMAPipeReady + 1 switch cycle, overlaps freely with
		// ordinary VALU, and serializes with subsequent WMMAs via TransPipeReady).
		if afterWMMA := st.WMMAPipeReady + wmmaVALUSwitchCycles; afterWMMA > exec {
			exec = afterWMMA
		}
	}
	if fifo := st.TransFIFO; len(fifo) > 0 && fifo[len(fifo)-1].ExecCycle+1 > exec {
		exec = fifo[len(fifo)-1].ExecCycle + 1
	}
	if depReady > exec {
		exec = depReady
	}
	execEnd = exec + trans32PipePasses - 1
	st.TransPipeReady = execEnd + 1
	if behindWMMA {
		st.VALUCredits = append(st.VALUCredits, VALUCreditEntry{
			WF:        wfHandle,
			FreeCycle: execEnd + 1 + valuCreditTailCycles,
		})
	}
	ready = exec + trans32ResultLatency
	delayReady = ready
	st.TransFIFO = append(st.TransFIFO, VALUFIFOEntry{
		WF: wfHandle, Inst: instID, ExecCycle: execEnd, ReadyCycle: ready,
	})
	return execEnd, ready, delayReady
}

func (u *SIMDUnit) chargeQueuedVALUInstruction(
	wfHandle waveHandle, instID uint64, inst *insts.Inst,
	now, depReady, nonWMMADepReady, passes, opDelayLatency uint64,
) (execEnd, ready, delayReady uint64) {
	st := u.state()
	delayReady = u.valuDelayALUReady(now, len(st.VALUCredits), opDelayLatency)
	pipeBase := st.WMMAPipeReady
	exec := max(pipeBase, depReady)
	execEnd = exec + passes - 1
	// An in-order VALU->VALU RAW stall behind WMMA holds the back-end VALU
	// pipe (attn-pipe-probe Study 1 ATT s1_m19 and Study 2 ATT s2_m16/m18),
	// whereas a private WMMA->VALU writeback tail does not stall peer waves
	// (wmma-hazard dep_valu_0_m11).
	pipeEnd := pipeBase + passes
	if nonWMMADepReady > pipeBase {
		pipeEnd = nonWMMADepReady + passes
	}
	st.WMMAPipeReady = pipeEnd
	st.VALUCredits = append(st.VALUCredits, VALUCreditEntry{
		WF:        wfHandle,
		FreeCycle: pipeEnd + valuCreditTailCycles,
	})
	ready = execEnd + valuFIFOLatency
	st.LastOpWasVALU = true
	u.invalidateWMMACReuseIfOverwritten(wfHandle, inst)
	st.VALUFIFO = append(st.VALUFIFO, VALUFIFOEntry{
		WF: wfHandle, Inst: instID, ExecCycle: execEnd, PipeEnd: pipeEnd, ReadyCycle: ready,
	})
	return execEnd, ready, delayReady
}

// reserveWMMA admits a WMMA to the shared 8-entry post-issue FIFO and matrix
// pipe, returning its pipe completion cycle and s_delay_alu ready cycle.
// Native execution takes 32 cycles plus 0..2 VGPR 4-bank conflict cycles;
// back-to-back same-wave C-reuse with >=1 bank conflict takes 34 cycles.
func (u *SIMDUnit) reserveWMMA(
	wf *Wavefront, inst *insts.Inst, now uint64,
) (completion uint64, delayReady uint64, ok bool) {
	if !u.canAcceptWMMA(now) {
		return 0, 0, false
	}

	st := u.state()
	var wfHandle waveHandle
	if wf != nil {
		wfHandle = wf.handle
	}

	k := len(st.VALUCredits)
	base, cAccumulatorForward := u.wmmaPipeStartAndForward(wf, wfHandle, inst, now)

	conflicts := wmmaOperandBankConflicts(inst)
	interval := uint64(wmmaPipeInterval + conflicts)
	if !st.LastOpWasVALU && cAccumulatorForward && conflicts > 0 {
		interval = wmmaPipeInterval + wmmaMaxBankConflictCycles
	}

	completion = base + interval
	delayReady = u.valuDelayALUReady(now, k, wmmaDelayALULatency)

	st.WMMAPipe = append(st.WMMAPipe, WMMAPipeEntry{
		WF:    wfHandle,
		Start: base,
		End:   completion,
	})
	st.LastOpWasVALU = false
	st.LastWMMAWF = wfHandle
	u.recordLastWMMADst(inst)
	st.WMMAPipeReady = completion
	st.VALUCredits = append(st.VALUCredits, VALUCreditEntry{
		WF:        wfHandle,
		FreeCycle: completion + valuCreditTailCycles,
	})

	return completion, delayReady, true
}

func (u *SIMDUnit) wmmaPipeStartAndForward(
	wf *Wavefront, wfHandle waveHandle, inst *insts.Inst, now uint64,
) (base uint64, cAccumulatorForward bool) {
	st := u.state()
	base = now
	pipeBusy := false
	if st.WMMAPipeReady > base {
		base = st.WMMAPipeReady
		pipeBusy = true
	}
	if len(st.WMMAPipe) > 0 {
		if last := st.WMMAPipe[len(st.WMMAPipe)-1].End; last > base {
			base = last
			pipeBusy = true
		}
	}
	if fifo := st.VALUFIFO; len(fifo) > 0 {
		if lastEnd := fifo[len(fifo)-1].PipeEnd; lastEnd > base {
			base = lastEnd
			pipeBusy = true
		}
	}
	if pipeBusy && st.LastOpWasVALU {
		base += wmmaVALUSwitchCycles
	}
	if st.TransPipeReady > base {
		base = st.TransPipeReady
	}

	cAccumulatorForward = wfHandle != 0 &&
		st.LastWMMAWF == wfHandle &&
		inst != nil && inst.Src2 != nil &&
		st.LastWMMADstReg >= 0 &&
		st.LastWMMADstReg == operandRegIndex(inst.Src2) &&
		st.LastWMMADstRegCount == operandRegCount(inst.Src2)

	if wf != nil && wf.scoreboard() != nil && inst != nil {
		depReady := wf.scoreboard().WMMADependencyCycle(inst, now, cAccumulatorForward)
		if depReady > base+wmmaOperandReadLeadCycles {
			base = depReady - wmmaOperandReadLeadCycles
		}
	}
	return base, cAccumulatorForward
}

func (u *SIMDUnit) recordLastWMMADst(inst *insts.Inst) {
	st := u.state()
	if inst != nil && inst.Dst != nil {
		st.LastWMMADstReg = operandRegIndex(inst.Dst)
		st.LastWMMADstRegCount = operandRegCount(inst.Dst)
		return
	}
	st.LastWMMADstReg = -1
	st.LastWMMADstRegCount = 0
}

// invalidateWMMACReuseIfOverwritten clears the SIMD's C-reuse forwarding state
// when an ordinary VALU/VOPD instruction from the same wave writes into the
// preceding WMMA's accumulator VGPR range.
func (u *SIMDUnit) invalidateWMMACReuseIfOverwritten(wfHandle waveHandle, inst *insts.Inst) {
	st := u.state()
	if wfHandle == 0 || inst == nil || st.LastWMMAWF != wfHandle || st.LastWMMADstReg < 0 {
		return
	}
	wmmaLo := st.LastWMMADstReg
	wmmaHi := wmmaLo + max(1, st.LastWMMADstRegCount)
	for _, op := range []*insts.Operand{inst.Dst, inst.VOPDDstX, inst.VOPDDstY} {
		if op == nil || op.OperandType != insts.RegOperand || op.Register == nil || !op.Register.IsVReg() {
			continue
		}
		lo := op.Register.RegIndex()
		hi := lo + operandRegCount(op)
		if lo < wmmaHi && hi > wmmaLo {
			st.LastWMMADstReg = -1
			st.LastWMMADstRegCount = 0
			return
		}
	}
}

// wmmaOperandBankConflicts returns the 4-bank SIMD VGPR read conflict count
// (0, 1, or 2) for a v_wmma_f32_16x16x16_f16 instruction. The 4-bank VGPR file
// (reg % 4) reads A (a%4), B (b%4, broadcast with zero extra read when A==B),
// and the FP32 accumulator C across two consecutive banks {c%4, (c+1)%4}.
// Confirmed across all 40 cells of the gfx1151 Study 4B 4x4 A/B/C bank matrix.
func wmmaOperandBankConflicts(inst *insts.Inst) int {
	if !isWMMAInst(inst) || inst.Src0 == nil || inst.Src1 == nil || inst.Src2 == nil {
		return 0
	}
	a := operandRegIndex(inst.Src0)
	b := operandRegIndex(inst.Src1)
	c := operandRegIndex(inst.Src2)
	var reads [4]int
	if a >= 0 {
		reads[a&3]++
	}
	if b >= 0 && b != a {
		reads[b&3]++
	}
	if c >= 0 {
		reads[c&3]++
		reads[(c+1)&3]++
	}
	maxReads := 0
	for i := 0; i < 4; i++ {
		if reads[i] > maxReads {
			maxReads = reads[i]
		}
	}
	if maxReads <= 1 {
		return 0
	}
	return maxReads - 1
}

// chargeVALUCredit reserves one post-issue FIFO credit for an uncongested
// ordinary VALU/VOPD instruction.
func (u *SIMDUnit) chargeVALUCredit(wfHandle waveHandle, now, passes uint64) {
	u.pruneWMMAPipe(now)
	u.pruneVALUCredits(now)
	pipeEnd := now + passes
	if u.state().WMMAPipeReady > now {
		pipeEnd = u.state().WMMAPipeReady + passes
	}
	u.state().WMMAPipeReady = pipeEnd
	u.state().VALUCredits = append(u.state().VALUCredits, VALUCreditEntry{
		WF:        wfHandle,
		FreeCycle: pipeEnd + valuCreditTailCycles,
	})
}

func (u *SIMDUnit) pruneWMMAPipe(now uint64) {
	pipe := u.state().WMMAPipe
	n := 0
	for n < len(pipe) && pipe[n].End <= now {
		n++
	}
	if n > 0 {
		u.state().WMMAPipe = pipe[n:]
	}
}

// noteVGPRPortAccess records a same-SIMD LDS/VMEM VGPR-port access (load
// return writeback or store data read). If cycle falls inside an active WMMA's
// contiguous VGPR-access window [Start+8, Start+13), the LDS/VMEM access wins
// arbitration with zero deferral and the active WMMA slips by one cycle along
// with all dependent pipe, credit, FIFO, and VA_VDST holdoff deadlines.
func (u *SIMDUnit) noteVGPRPortAccess(cycle uint64, write bool) {
	_ = write
	st := u.state()
	for i := range st.WMMAPipe {
		if st.WMMAPipe[i].Collision {
			continue
		}
		start := st.WMMAPipe[i].Start
		end := st.WMMAPipe[i].End
		if cycle < start+wmmaVGPRWindowStart ||
			cycle >= start+wmmaVGPRWindowStart+wmmaVGPRWindowWidth ||
			cycle >= end {
			continue
		}
		u.slipWMMAPipeFrom(i, end)
		return
	}
}

func (u *SIMDUnit) slipWMMAPipeFrom(idx int, oldEnd uint64) {
	st := u.state()
	st.WMMAPipe[idx].End = oldEnd + 1
	st.WMMAPipe[idx].Collision = true
	for j := idx + 1; j < len(st.WMMAPipe); j++ {
		st.WMMAPipe[j].Start++
		st.WMMAPipe[j].End++
	}
	if st.WMMAPipeReady >= oldEnd {
		st.WMMAPipeReady++
	}
	for j := range st.VALUCredits {
		if st.VALUCredits[j].FreeCycle >= oldEnd {
			st.VALUCredits[j].FreeCycle++
		}
	}
	for j := range st.VALUFIFO {
		if st.VALUFIFO[j].ExecCycle >= oldEnd {
			st.VALUFIFO[j].ExecCycle++
			if u.cu != nil && st.VALUFIFO[j].WF != 0 {
				w := u.cu.wave(st.VALUFIFO[j].WF)
				if hold := st.VALUFIFO[j].ExecCycle + valuToDSIssueCycles; hold > w.state().VA_VDSTNotBefore {
					w.state().VA_VDSTNotBefore = hold
				}
			}
		}
		if st.VALUFIFO[j].PipeEnd >= oldEnd {
			st.VALUFIFO[j].PipeEnd++
		}
		if st.VALUFIFO[j].ReadyCycle >= oldEnd {
			st.VALUFIFO[j].ReadyCycle++
		}
	}
	if st.TransPipeReady >= oldEnd {
		st.TransPipeReady++
	}
	for j := range st.TransFIFO {
		if st.TransFIFO[j].ExecCycle >= oldEnd {
			st.TransFIFO[j].ExecCycle++
		}
		if st.TransFIFO[j].ReadyCycle >= oldEnd {
			st.TransFIFO[j].ReadyCycle++
		}
	}
	u.extendWMMAPipeVAVDST(idx)
}

func (u *SIMDUnit) extendWMMAPipeVAVDST(startIdx int) {
	if u.cu == nil {
		return
	}
	st := u.state()
	for j := startIdx; j < len(st.WMMAPipe); j++ {
		if st.WMMAPipe[j].WF == 0 {
			continue
		}
		w := u.cu.wave(st.WMMAPipe[j].WF)
		hold := st.WMMAPipe[j].End + wmmaToDSCompletionHoldoffCycles
		if hold > w.state().VA_VDSTNotBefore {
			w.state().VA_VDSTNotBefore = hold
		}
	}
}

func (u *SIMDUnit) pruneVALUCredits(now uint64) {
	credits := u.state().VALUCredits
	kept := credits[:0]
	for _, c := range credits {
		if c.FreeCycle > now {
			kept = append(kept, c)
		}
	}
	u.state().VALUCredits = kept
}

func (u *SIMDUnit) currentCycle() uint64 {
	return u.cu.comp.Spec.Freq.Cycle(u.cu.CurrentTime())
}

// simdUnit returns the typed SIMD unit at an index. The compute unit stores
// its subcomponents as interfaces for checkpointable construction orders.
func (cu *ComputeUnit) simdUnit(index int) *SIMDUnit {
	u, ok := cu.SIMDUnit[index].(*SIMDUnit)
	if !ok {
		panic("cu: SIMD slot does not hold a SIMD unit")
	}

	return u
}

// simdUnitOrNil returns the typed SIMD unit at index when the slot is
// populated with a SIMDUnit; fixtures with placeholder subcomponents skip the
// optional VGPR-port hooks instead of panicking.
func (cu *ComputeUnit) simdUnitOrNil(index int) *SIMDUnit {
	if index < 0 || index >= len(cu.SIMDUnit) {
		return nil
	}
	u, ok := cu.SIMDUnit[index].(*SIMDUnit)
	if !ok {
		return nil
	}
	return u
}

// Run executes three pipeline stages that are controlled by the SIMDUnit
func (u *SIMDUnit) Run() bool {
	if u.scoreboardEnabled {
		madeProgress := u.runPipelined()
		return u.cu.finishMatrixCore(u.index) || madeProgress
	}
	return u.runExecStage()
}

func (u *SIMDUnit) runPipelined() bool {
	if len(u.state().Slots) == 0 {
		return false
	}

	madeProgress := false
	remaining := u.state().Slots[:0]

	for _, slot := range u.state().Slots {
		slot.Cycles--
		madeProgress = true
		wave := u.cu.wave(slot.WF)

		lastCycle := u.issueOverlap && slot.Cycles == 1
		if !slot.Released && (slot.Cycles <= 0 || lastCycle) {
			// The result is usable from here on, so the wavefront can issue
			// its next instruction while this one finishes its last cycle.
			u.alu.Run(wave.emulation())
			u.cu.UpdatePCAndSetReady(wave)
			slot.Released = true
		}

		if slot.Cycles <= 0 {
			u.logPipelineTaskEnd(slot.Task)
			// An MFMA completes when the matrix core finishes it.
			if !u.cu.holdsMatrixInstruction(u.index, slot.Inst) {
				u.cu.completeInstruction(wave, slot.Inst)
			}
		} else {
			remaining = append(remaining, slot)
		}
	}

	u.state().Slots = remaining
	return madeProgress
}

func (u *SIMDUnit) runExecStage() bool {
	if u.state().Exec == 0 {
		return false
	}

	u.state().Cycles--
	if u.state().Cycles > 0 {
		return true
	}

	u.alu.Run(u.cu.wave(u.state().Exec).emulation())
	u.cu.UpdatePCAndSetReady(u.cu.wave(u.state().Exec))

	u.logPipelineTaskEnd(u.state().Task)
	u.cu.completeInstruction(u.cu.wave(u.state().Exec), u.cu.wave(u.state().Exec).InstID())

	u.state().Exec = 0
	return true
}

// logPipelineTaskStart starts the per-SIMD pipeline task for the given
// instruction and returns the task ID (v4 used the string ID
// inst+"_simd_exec").
//
// The task keeps the SIMD's owner name and What label for trace identity.
// SIMD views are not registered simulation entities. The sample reporter uses
// one simulation observer to route completed pipeline tasks by their SIMD name
// to per-SIMD BusyTimeTracers; it does not subscribe on the SIMD view itself.
// The parent instruction task belongs to the CU component.
func (u *SIMDUnit) logPipelineTaskStart(inst uint64) uint64 {
	taskID := u.cu.comp.TaskTracker().StartTask(u, tasks.StartInfo{
		ParentID: u.cu.comp.State.InstTasks[inst],
		Kind:     "pipeline",
		What:     u.taskNames[u.cu.instruction(inst).ExeUnit],
	})

	return taskID
}

func (u *SIMDUnit) logPipelineTaskEnd(taskID uint64) {
	u.cu.comp.TaskTracker().EndTask(taskID)
}

// Name names the unit
func (u *SIMDUnit) Name() string {
	return u.name
}

// CurrentTime returns the current time of the compute unit the SIMD unit
// belongs to. It makes the SIMD unit a tracing domain.
func (u *SIMDUnit) CurrentTime() timing.VTimeInPicoSec {
	return u.cu.comp.CurrentTime()
}

func (u *SIMDUnit) TaskTracker() *tasks.Tracker { return u.cu.comp.TaskTracker() }

func (u *SIMDUnit) state() *SIMDState { return &u.cu.comp.State.SIMDs[u.index] }
