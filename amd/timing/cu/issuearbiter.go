package cu

import (
	"strings"

	"github.com/sarchlab/akita/v5/sim/timing"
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

	// fairVectorMem lets only the waiting wavefront that least recently issued
	// a vector memory instruction issue the next one, on its SIMD's turn.
	fairVectorMem bool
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
		return a.arbitratePool(wfPools, a.cu.servedSIMD(), wfToIssue)
	}

	for i := 0; i < len(wfPools); i++ {
		simdID := (a.state().LastSIMD + i) % len(wfPools)
		wfToIssue = a.arbitratePool(wfPools, simdID, wfToIssue)
	}

	a.state().LastSIMD = (a.state().LastSIMD + 1) % len(wfPools)

	return wfToIssue
}

// simdTurnVALUSlots is the number of VALU slots in one issue turn of a SIMD
// under issue rotation. By default a fast instruction takes one slot and any other
// takes both, so a turn issues two fast VALU instructions or one slow one.
const simdTurnVALUSlots = 2

// arbitratePool picks the wavefronts of one SIMD that issue. The RDNA 3.5
// scheduler selects one wave per execution unit by wave priority
// {min(3, SysPrio + UserPrio), WaveAge} and then checks the selected
// instruction's register and pipe hazards. A hazard on the selected wave stalls
// that unit's slot instead of falling back to a lower-priority wave. Clauses
// lock their execution unit to the clause owner.
//
//nolint:gocognit,gocyclo,funlen
func (a *IssueArbiter) arbitratePool(
	wfPools []*WavefrontPool,
	simdID int,
	wfToIssue []*Wavefront,
) []*Wavefront {
	wfPool := wfPools[simdID]
	clauseWave := a.findClauseWavefront(wfPool)
	var clauseExe insts.ExeUnit
	if clauseWave != nil {
		exec := clauseWave.execution()
		if exec.ActiveClauseLength > 0 {
			clauseExe = exec.ActiveClauseExeUnit
		} else if next := clauseWave.NextInst(); next != nil {
			clauseExe = next.ExeUnit
		}
	}
	isRDNA35 := a.cu.comp.Spec.ArchitectureType == arch.RDNA35
	clauseUnit := rdna35ArbUnit(clauseExe, isRDNA35)
	var vectorTurn waveHandle
	typeMask := make([]bool, 7)
	selectedByType := make([]*Wavefront, 7)
	var tiedByType [7][]*Wavefront
	var turn valuTurn
	for _, handle := range a.issueOrder(wfPool) {
		wf := wfPool.cu.wave(handle)
		if wf.execution().State != wavefront.WfReady {
			continue
		}

		next := wf.NextInst()
		if next == nil {
			continue
		}
		if a.cu.sccBranchWaits(wf, next) || a.cu.waitsForOrderedVector(wf, next) ||
			a.cu.matrixCoreWaits(wf, next) {
			continue
		}
		if a.rotation && a.issueBlocked(wf, next) {
			continue
		}
		if !a.rotation && a.stage1Blocked(wf, next) {
			continue
		}
		if clauseWave != nil && wf.handle != clauseWave.handle &&
			rdna35ArbUnit(next.ExeUnit, isRDNA35) == clauseUnit &&
			(clauseExe != insts.ExeUnitScalar || next.FormatType == insts.SMEM) {
			continue
		}

		// Only compare all SIMDs if this turn can issue vector memory.
		if a.rotation && a.fairVectorMem && next.ExeUnit == insts.ExeUnitVMem {
			if vectorTurn == 0 {
				vectorTurn = a.fairVectorWave(wfPools)
			}
			if handle != vectorTurn {
				continue
			}
		}

		switch {
		case next.ExeUnit == insts.ExeUnitSpecial:
			if !a.rotation && isRDNA35 {
				unit := rdna35ArbUnit(next.ExeUnit, true)
				a.collectRDNA35Candidate(unit, wf, &tiedByType)
				typeMask[unit] = true
				break
			}
			wfToIssue = append(wfToIssue, wf)
		case a.rotation && next.ExeUnit == insts.ExeUnitVALU:
			if turn.take(next, a.cu.comp.Spec.IssueTiming.AsymmetricVALU) {
				wfToIssue = append(wfToIssue, wf)
			}
		case !a.rotation:
			unit := rdna35ArbUnit(next.ExeUnit, isRDNA35)
			if isRDNA35 {
				a.collectRDNA35Candidate(unit, wf, &tiedByType)
			} else {
				candidate := selectedByType[unit]
				if candidate == nil || issueBefore(wf, candidate) {
					selectedByType[unit] = wf
				}
			}
			typeMask[unit] = true
		case !typeMask[next.ExeUnit]:
			wfToIssue = append(wfToIssue, wf)
			typeMask[next.ExeUnit] = true
		default:
			break
		}
	}

	if !a.rotation {
		for unit := range selectedByType {
			if !typeMask[unit] {
				continue
			}
			chosen := selectedByType[unit]
			if a.cu.comp.Spec.ArchitectureType == arch.RDNA35 {
				chosen = a.selectRDNA35Winner(simdID, unit, tiedByType[unit])
			}
			if chosen == nil {
				continue
			}
			next := chosen.NextInst()
			if next == nil || a.stage2Blocked(chosen, next) {
				continue
			}
			wfToIssue = append(wfToIssue, chosen)
		}
	}

	return wfToIssue
}

// rdna35ArbUnit maps an execution unit to its per-SIMD issue arbitration port.
// On RDNA 3.5, VMEM and LDS instructions share one per-SIMD MEM/LDS issue port
// (confirmed by ATT l0v_m0f_l4_w4_setprio and SQ_WAIT_INST_VMEM >= SQ_WAIT_INST_LDS).
func rdna35ArbUnit(exe insts.ExeUnit, isRDNA35 bool) int {
	if isRDNA35 && exe == insts.ExeUnitLDS {
		return int(insts.ExeUnitVMem)
	}
	return int(exe)
}

// rdna35ArbQuantumCycles is the 4-cycle arbitration window directly observed in
// gfx1151 ATT traces across SALU, VALU, and clause workloads (contested switches
// occur on a 4-cycle grid with geometric run-length distribution (1/2)^k for 2
// waves and uniform 25% transitions across 4 waves on base-512).
const rdna35ArbQuantumCycles = 4

// collectRDNA35Candidate retains all eligible wavefronts tied at the highest
// RDNA 3.5 priority key {min(3, SysPrio + UserPrio), WaveAge}.
func (a *IssueArbiter) collectRDNA35Candidate(
	unit int, wf *Wavefront, tiedByType *[7][]*Wavefront,
) {
	list := tiedByType[unit]
	if len(list) == 0 {
		tiedByType[unit] = append(list, wf)
		return
	}
	cmp := compareRDNA35Priority(wf, list[0])
	switch {
	case cmp > 0:
		tiedByType[unit] = append(list[:0], wf)
	case cmp == 0:
		tiedByType[unit] = append(list, wf)
	}
}

// compareRDNA35Priority compares the RDNA 3.5 priority key
// {min(3, SysPrio + UserPrio), WaveAge[3:0]} (ISA §4.3).
func compareRDNA35Priority(a, b *Wavefront) int {
	ae, be := a.execution(), b.execution()
	if ae.UserPriority != be.UserPriority {
		if ae.UserPriority > be.UserPriority {
			return 1
		}
		return -1
	}
	if ae.WaveAge != be.WaveAge {
		if ae.WaveAge > be.WaveAge {
			return 1
		}
		return -1
	}
	return 0
}

// selectRDNA35Winner selects one wave among the highest-priority contenders for
// (simdID, unit). While the current unit owner remains eligible within its
// 4-cycle quantum it holds the unit; when the quantum expires or the owner
// leaves eligibility, a deterministic per-SIMD LFSR selects uniformly among
// the tied contenders and opens a new 4-cycle quantum.
func (a *IssueArbiter) selectRDNA35Winner(
	simdID, unit int, contenders []*Wavefront,
) *Wavefront {
	if len(contenders) == 0 {
		return nil
	}
	st := a.state()
	a.ensureRDNA35ArbState(simdID)
	now := a.cu.comp.Spec.Freq.Cycle(a.cu.CurrentTime())

	owner := st.UnitOwner[simdID][unit]
	if owner != 0 && now < st.UnitQuantumUntil[simdID][unit] {
		for _, wf := range contenders {
			if wf.handle == owner {
				return wf
			}
		}
	}

	var chosen *Wavefront
	if len(contenders) == 1 || unit == int(insts.ExeUnitSpecial) {
		// Sequencer-local control instructions (s_clause, s_delay_alu, s_nop,
		// s_waitcnt, s_barrier, etc.) do not consume the execution-unit LFSR.
		chosen = contenders[0]
	} else {
		r := a.nextSIMDArbRand(simdID)
		chosen = contenders[int(r%uint32(len(contenders)))]
	}
	st.UnitOwner[simdID][unit] = chosen.handle
	st.UnitQuantumUntil[simdID][unit] = now + rdna35ArbQuantumCycles
	return chosen
}

// rdna35ArbLFSRResetSeed is the base SQG reset seed for WGP 0. Distinct
// physical WGPs (SE, SA, WGP) mix their hardware coordinates into the WGP's
// SQG LFSR so 20 concurrent WGPs do not run lockstep-identical tie-break
// sequences, while the four SIMD32s within one WGP preserve uniform reset
// alignment.
const rdna35ArbLFSRResetSeed uint32 = 0x9e3779b9

func rdna35WGPLFSRSeed(spec Spec) uint32 {
	wgpID := uint32((spec.HardwareShaderEngineID << 6) |
		(spec.HardwareShaderArrayID << 4) |
		spec.HardwareWGPID)
	if wgpID == 0 {
		return rdna35ArbLFSRResetSeed
	}
	seed := rdna35ArbLFSRResetSeed ^ (wgpID * 0x85ebca6b)
	seed ^= seed >> 13
	seed *= 0xc2b2ae35
	seed ^= seed >> 16
	if seed == 0 {
		return rdna35ArbLFSRResetSeed
	}
	return seed
}

func (a *IssueArbiter) ensureRDNA35ArbState(simdID int) {
	st := a.state()
	for len(st.UnitOwner) <= simdID {
		st.UnitOwner = append(st.UnitOwner, [7]waveHandle{})
	}
	for len(st.UnitQuantumUntil) <= simdID {
		st.UnitQuantumUntil = append(st.UnitQuantumUntil, [7]uint64{})
	}
	seed := rdna35WGPLFSRSeed(a.cu.comp.Spec)
	for len(st.ArbitrationLFSR) <= simdID {
		st.ArbitrationLFSR = append(st.ArbitrationLFSR, seed)
	}
}

func (a *IssueArbiter) nextSIMDArbRand(simdID int) uint32 {
	x := a.state().ArbitrationLFSR[simdID]
	if x == 0 {
		x = rdna35ArbLFSRResetSeed
	}
	// 32-bit Galois/xorshift LFSR (no short-period aliasing with loop counts).
	x ^= x << 13
	x ^= x >> 17
	x ^= x << 5
	a.state().ArbitrationLFSR[simdID] = x
	return x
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

func (a *IssueArbiter) issueBlocked(wf *Wavefront, next *insts.Inst) bool {
	return a.stage1Blocked(wf, next) || a.stage2Blocked(wf, next)
}

func (a *IssueArbiter) rdna35GetregBlocked(wf *Wavefront) bool {
	exec := wf.execution()
	now := a.cu.CurrentTime()
	nowCycle := a.cu.comp.Spec.Freq.Cycle(now)
	notBefore := exec.GetregNotBefore
	raiseCycle := func(target uint64) {
		if target > nowCycle {
			if at := a.cu.comp.Spec.Freq.NCyclesLater(int(target-nowCycle), now); at > notBefore {
				notBefore = at
			}
		}
	}
	raiseCycle(wf.state().VA_VDSTNotBefore)
	if simd := a.cu.simdUnitOrNil(exec.SIMDID); simd != nil {
		raiseCycle(simd.waveVALUFIFOReady(wf.handle, nowCycle))
	}
	if scalar := a.cu.scalarUnit(exec.SIMDID); scalar != nil {
		raiseCycle(scalar.waveSALUFIFOReady(wf.handle, nowCycle))
	}
	if vmem, ok := a.cu.VectorMemUnit.(*VectorMemoryUnit); ok {
		raiseCycle(vmem.waveVMEMFIFOReady(wf.handle, exec.SIMDID, nowCycle))
	}
	if now < notBefore {
		a.cu.comp.TickAt(notBefore)
		return true
	}
	return false
}

//nolint:gocognit,funlen // Stage-1 holdoffs are enumerated per architecture in issue order.
func (a *IssueArbiter) stage1Blocked(wf *Wavefront, next *insts.Inst) bool {
	exec := wf.execution()
	if a.cu.CurrentTime() < exec.LaunchReadyAt {
		a.cu.comp.TickAt(exec.LaunchReadyAt)
		return true
	}
	if a.cu.CurrentTime() < exec.BranchRedirectNotBefore {
		return true
	}
	if a.cu.comp.Spec.ArchitectureType == arch.RDNA35 {
		nowCycle := a.cu.comp.Spec.Freq.Cycle(a.cu.CurrentTime())
		var deadline uint64
		switch next.ExeUnit {
		case insts.ExeUnitLDS:
			deadline = max(wf.state().VA_VDSTNotBefore, wf.state().VMemToLDSNotBefore)
			if vmem, ok := a.cu.VectorMemUnit.(*VectorMemoryUnit); ok &&
				vmem.waveHasPendingBus(wf.handle, exec.SIMDID) {
				if ready := vmem.waveVMEMFIFOReady(wf.handle, exec.SIMDID, nowCycle); ready > nowCycle {
					a.cu.comp.TickAt(a.cu.comp.Spec.Freq.NCyclesLater(
						int(ready-nowCycle), a.cu.CurrentTime()))
				} else {
					a.cu.comp.TickLater()
				}
				return true
			}
		case insts.ExeUnitVMem:
			deadline = wf.state().VA_VDSTNotBefore
		case insts.ExeUnitSpecial:
			// buffer_gl0_inv is an MUBUF/VMEM cache-control instruction on
			// RDNA 3.5 (ATT lev_mwg_lds16 g40 and 8x(gl0_inv+v_add)=190 cy):
			// it waits for prior VALU/WMMA VGPR writebacks (VA_VDST).
			if specialInstName(next) == "buffer_gl0_inv" {
				deadline = wf.state().VA_VDSTNotBefore
			}
		case insts.ExeUnitVALU:
			deadline = wf.state().VM_VSRCNotBefore
			if vmem, ok := a.cu.VectorMemUnit.(*VectorMemoryUnit); ok &&
				vmem.waveHasPendingBusWAR(wf.handle, exec.SIMDID, next) {
				if ready := vmem.waveVMEMFIFOReady(wf.handle, exec.SIMDID, nowCycle); ready > nowCycle {
					a.cu.comp.TickAt(a.cu.comp.Spec.Freq.NCyclesLater(
						int(ready-nowCycle), a.cu.CurrentTime()))
				} else {
					a.cu.comp.TickLater()
				}
				return true
			}
		}
		if nowCycle < deadline {
			a.cu.comp.TickAt(a.cu.comp.Spec.Freq.NCyclesLater(
				int(deadline-nowCycle), a.cu.CurrentTime()))
			return true
		}
		if a.cu.vmemBlockedByCntLimit(wf, next) {
			return true
		}
		if wait := rdna35VALUVCCHazardWait(wf, next); wait > 0 {
			a.cu.comp.TickAt(a.cu.comp.Spec.Freq.NCyclesLater(wait, a.cu.CurrentTime()))
			return true
		}
		if next.InstName == "s_getreg_b32" && a.rdna35GetregBlocked(wf) {
			return true
		}
	}
	if exec.ActiveClauseLength > 0 && next.ExeUnit != exec.ActiveClauseExeUnit {
		return true
	}
	if a.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
		next.ExeUnit == insts.ExeUnitScalar &&
		a.cu.CurrentTime() < exec.VALUToScalarNotBefore {
		a.cu.comp.TickAt(exec.VALUToScalarNotBefore)
		return true
	}
	if a.waveBlockedByDelayALU(wf) {
		return true
	}
	return a.cu.issueDelayed(wf, next)
}

//nolint:gocognit,gocyclo,funlen
func (a *IssueArbiter) stage2Blocked(wf *Wavefront, next *insts.Inst) bool {
	exec := wf.execution()
	if a.scoreboardEnabled && wf.scoreboard() != nil {
		cReuse := wmmaCReuse(exec, next)
		if wf.scoreboard().HasHazardWithCReuse(next, cReuse) {
			valuBypass := a.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
				next.ExeUnit == insts.ExeUnitVALU &&
				wf.scoreboard().hazardOnlyFromVALUVGPR(next)
			saluBypass := a.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
				isSALUFIFOInst(next) && wf.scoreboard().hazardOnlyFromSALU(next)
			if !valuBypass && !saluBypass {
				return true
			}
		}
	}

	if a.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
		next.ExeUnit == insts.ExeUnitLDS && !a.cu.ldsCanAcceptWaveFor(wf) {
		return true
	}

	if a.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
		next.ExeUnit == insts.ExeUnitVMem && !a.cu.vmemCanAcceptWaveFor(wf, next) {
		return true
	}

	if a.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
		specialInstName(next) == "s_barrier" {
		now := a.cu.comp.Spec.Freq.Cycle(a.cu.CurrentTime())
		simd := exec.SIMDID
		st := a.state()
		for len(st.BarrierFreeUntil) <= simd {
			st.BarrierFreeUntil = append(st.BarrierFreeUntil, 0)
		}
		for len(st.BarrierWindowCycle) <= simd {
			st.BarrierWindowCycle = append(st.BarrierWindowCycle, 0)
		}
		if now < st.BarrierFreeUntil[simd] &&
			(st.BarrierWindowCycle[simd] == 0 || now != st.BarrierWindowCycle[simd]) {
			a.cu.comp.TickAt(a.cu.comp.Spec.Freq.NCyclesLater(
				int(st.BarrierFreeUntil[simd]-now), a.cu.CurrentTime()))
			return true
		}
	}

	if isWMMAInst(next) {
		now := a.cu.comp.Spec.Freq.Cycle(a.cu.CurrentTime())
		simd := a.cu.simdUnit(exec.SIMDID)
		if !simd.canAcceptWMMA(now) {
			if freeAt := simd.nextVALUIssueReadyCycle(next, now); freeAt > now {
				a.cu.comp.TickAt(a.cu.comp.Spec.Freq.NCyclesLater(
					int(freeAt-now), a.cu.CurrentTime()))
			}
			return true
		}
	} else if a.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
		next.ExeUnit == insts.ExeUnitVALU {
		now := a.cu.comp.Spec.Freq.Cycle(a.cu.CurrentTime())
		simd := a.cu.simdUnit(exec.SIMDID)
		if simd == nil || !simd.canAcceptVALUFor(next, now) {
			if simd != nil {
				if freeAt := simd.nextVALUIssueReadyCycle(next, now); freeAt > now {
					a.cu.comp.TickAt(a.cu.comp.Spec.Freq.NCyclesLater(
						int(freeAt-now), a.cu.CurrentTime()))
				}
			}
			return true
		}
	} else if a.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
		isSALUFIFOInst(next) {
		now := a.cu.comp.Spec.Freq.Cycle(a.cu.CurrentTime())
		if simd := a.cu.simdUnitOrNil(exec.SIMDID); simd != nil &&
			!simd.canAcceptSALUFromVALUQueue(wf, now) {
			if freeAt := simd.nextVALUCreditFreeCycle(now); freeAt > now {
				a.cu.comp.TickAt(a.cu.comp.Spec.Freq.NCyclesLater(
					int(freeAt-now), a.cu.CurrentTime()))
			}
			return true
		}
		if scalar := a.cu.scalarUnit(exec.SIMDID); scalar != nil && !scalar.canAcceptSALU(now) {
			freeAt := scalar.nextSALUFIFOFreeCycle(now)
			if freeAt > now {
				a.cu.comp.TickAt(a.cu.comp.Spec.Freq.NCyclesLater(
					int(freeAt-now), a.cu.CurrentTime()))
			}
			return true
		}
	}

	return false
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
	if a.cu.sccBranchWaits(wf, next) || a.cu.waitsForOrderedVector(wf, next) ||
		a.cu.matrixCoreWaits(wf, next) {
		return false
	}

	return !a.issueBlocked(wf, next)
}

func (a *IssueArbiter) findClauseWavefront(wfPool *WavefrontPool) *Wavefront {
	// An active clause owns the SIMD's execution unit until its count ends,
	// unless the wave is stalled waiting on an I-cache miss (NextInst == nil),
	// which breaks the clause on RDNA 3.5 hardware.
	for _, wf := range wfPool.waves() {
		exec := wf.execution()
		if exec.ActiveClauseLength > 0 {
			if exec.State == wavefront.WfReady && wf.NextInst() == nil {
				exec.ActiveClauseLength = 0
				exec.ActiveClauseExeUnit = 0
				continue
			}
			return wf
		}
	}
	var best *Wavefront
	for _, wf := range wfPool.waves() {
		exec := wf.execution()
		if exec.PendingClauseLength == 0 || exec.State != wavefront.WfReady ||
			wf.NextInst() == nil || !a.canIssueWave(wf) {
			continue
		}
		if best == nil || issueBefore(wf, best) {
			best = wf
		}
	}

	return best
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

		if ready, ok := delayALURuleReadyForWave(a.cu, wf, rule, currentCycle); ok &&
			currentCycle < ready {
			a.cu.comp.TickAt(a.cu.comp.Spec.Freq.NCyclesLater(
				int(ready-currentCycle), a.cu.CurrentTime()))
			return true
		}
	}

	return false
}

// fairVectorWave returns the wavefront, among those ready to issue a vector
// memory instruction, whose previous one issued longest ago. The SIMD served
// now breaks ties, so an uncontended wavefront never waits for another's turn.
func (a *IssueArbiter) fairVectorWave(wfPools []*WavefrontPool) waveHandle {
	var best waveHandle
	var bestAt timing.VTimeInPicoSec
	served := a.cu.servedSIMD()
	for i := range wfPools {
		pool := wfPools[(served+i)%len(wfPools)]
		for _, handle := range pool.ids() {
			wf := pool.cu.wave(handle)
			if wf.execution().State != wavefront.WfReady {
				continue
			}
			next := wf.NextInst()
			if next == nil || next.ExeUnit != insts.ExeUnitVMem || a.cu.waitsForOrderedVector(wf, next) ||
				a.cu.matrixCoreWaits(wf, next) {
				continue
			}
			if a.issueBlocked(wf, next) {
				continue
			}
			if at := wf.state().VectorIssuedAt; best == 0 || at < bestAt {
				best, bestAt = handle, at
			}
		}
	}
	return best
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
	reads := readsScalarALUResult(next)
	if !reads && cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
		next.ExeUnit == insts.ExeUnitBranch {
		// RDNA 3.5 scalar EXEC/VCC writes also feed conditional branches.
		reads = instReadsVCC(next) || instReadsEXEC(next)
	}
	if !reads || cu.CurrentTime() >= notBefore {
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
