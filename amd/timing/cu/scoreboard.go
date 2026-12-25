package cu

import (
	"strings"

	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

// Scoreboard tracks per-wavefront register availability for hazard detection.
// Each entry stores the number of cycles until the register becomes available.
//
// Every counter falls by one per Tick, so the whole scoreboard is idle exactly
// when its largest counter reaches zero. MaxBusy holds that largest counter,
// which lets AnyBusy and an idle Tick answer without scanning the registers.
// MarkBusy raises MaxBusy only when it raises a counter, so an instruction
// that writes no tracked register leaves the scoreboard idle.
// The counters must therefore only be written through MarkBusy, Tick and
// Clear (or by replacing the whole Scoreboard); a counter written directly
// leaves MaxBusy stale and is not ticked.
type Scoreboard struct {
	AccumulatorOffset int       // first physical AGPR in the unified VGPR file
	VGPRBusyUntil     [512]int  // cycle counter for each VGPR
	VGPRFromVALU      [512]bool // busy entry was set by an ordinary VALU
	// VALU early-issue burst counts writes per destination since the last
	// non-VALU issue. RDNA 3.5 can issue a short burst of dependent VALU
	// instructions into its execution queue before the writeback scoreboard
	// becomes visible to the issue stage.
	VALUBurstWrites   [256]uint8
	VALUBurstDistinct int
	VALUBurstTotal    int
	VALUBurstEnabled  bool
	SGPRBusyUntil     [102]int // cycle counter for each SGPR
	// SGPRVALUUntil tracks scalar results that a VALU source port cannot
	// consume yet; SALU consumers use the shorter SGPRBusyUntil latency.
	SGPRVALUUntil [102]int
	SCCBusyUntil  int
	VCCBusyUntil  int
	EXECBusyUntil int
	// MaxBusy is the largest of the counters above.
	MaxBusy int
}

// NewScoreboard creates a new Scoreboard with all counters at zero.
func NewScoreboard() *Scoreboard {
	return &Scoreboard{}
}

// Tick decrements all non-zero counters by 1 each cycle. It does nothing on
// an idle scoreboard.
func (s *Scoreboard) Tick() {
	if s.MaxBusy == 0 {
		return
	}

	s.MaxBusy--

	for i := range s.VGPRBusyUntil {
		if s.VGPRBusyUntil[i] > 0 {
			s.VGPRBusyUntil[i]--
			if s.VGPRBusyUntil[i] == 0 {
				s.VGPRFromVALU[i] = false
			}
		}
	}

	for i := range s.SGPRBusyUntil {
		if s.SGPRBusyUntil[i] > 0 {
			s.SGPRBusyUntil[i]--
		}
	}
	for i := range s.SGPRVALUUntil {
		if s.SGPRVALUUntil[i] > 0 {
			s.SGPRVALUUntil[i]--
		}
	}

	if s.SCCBusyUntil > 0 {
		s.SCCBusyUntil--
	}

	if s.VCCBusyUntil > 0 {
		s.VCCBusyUntil--
	}

	if s.EXECBusyUntil > 0 {
		s.EXECBusyUntil--
	}
}

// MarkBusy marks destination registers of the instruction as busy for the
// given number of cycles. It examines Dst (VGPR/SGPR), SDst, and implicit
// SCC/VCC writes.
func (s *Scoreboard) MarkBusy(inst *insts.Inst, latency int) {
	if latency <= 0 {
		return
	}

	fromVALU := inst.ExeUnit == insts.ExeUnitVALU && !isWMMAInst(inst)
	s.markOperandBusy(destination(inst), latency, fromVALU)
	s.markOperandBusy(inst.SDst, latency, false)

	// Scalar ALU instructions that set flags implicitly write SCC.
	if inst.ExeUnit == insts.ExeUnitScalar && writesSCC(inst) {
		s.raise(&s.SCCBusyUntil, latency)
	}

	// VOPC comparison instructions implicitly write VCC.
	if inst.Format != nil && inst.FormatType == insts.VOPC {
		s.raise(&s.VCCBusyUntil, latency)
	}

	if instWritesEXEC(inst) {
		s.raise(&s.EXECBusyUntil, latency)
	}
}

// raise keeps a counter busy for at least latency cycles and keeps MaxBusy
// the largest counter.
func (s *Scoreboard) raise(counter *int, latency int) {
	*counter = max(*counter, latency)
	s.MaxBusy = max(s.MaxBusy, latency)
}

func (s *Scoreboard) markOperandBusy(op *insts.Operand, latency int, fromVALU bool) {
	if op == nil || op.OperandType != insts.RegOperand || op.Register == nil {
		return
	}

	reg := op.Register
	regCount := op.RegCount
	if regCount < 1 {
		regCount = 1
	}

	if reg.IsVReg() {
		base := reg.RegIndex()
		if op.Accumulator {
			base += s.AccumulatorOffset
		}
		for i := 0; i < regCount && reg.RegIndex()+i < 256; i++ {
			idx := base + i
			if idx >= len(s.VGPRBusyUntil) {
				break
			}
			if latency >= s.VGPRBusyUntil[idx] {
				s.VGPRFromVALU[idx] = fromVALU && latency == valuDelayLatency
			}
			s.raise(&s.VGPRBusyUntil[idx], latency)
		}
		return
	}

	if reg.IsSReg() {
		base := reg.RegIndex()
		for i := 0; i < regCount && base+i < 102; i++ {
			s.raise(&s.SGPRBusyUntil[base+i], latency)
		}
		return
	}

	switch reg.RegType {
	case insts.SCC:
		s.raise(&s.SCCBusyUntil, latency)
	case insts.VCC, insts.VCCLO, insts.VCCHI:
		s.raise(&s.VCCBusyUntil, latency)
	case insts.EXEC, insts.EXECLO, insts.EXECHI:
		s.raise(&s.EXECBusyUntil, latency)
	}
}

// vgprSpan returns the physical registers of a vector operand in the unified
// register file, where AGPRs start at AccumulatorOffset. It reports false for
// any other operand.
func (s *Scoreboard) vgprSpan(op *insts.Operand) (first, count int, ok bool) {
	if op == nil || op.OperandType != insts.RegOperand || op.Register == nil || !op.Register.IsVReg() {
		return 0, 0, false
	}
	index := op.Register.RegIndex()
	first, count = index, min(max(op.RegCount, 1), 256-index)
	if op.Accumulator {
		first += s.AccumulatorOffset
	}
	return first, count, true
}

// isFLATLoad and isFLATStore classify FLAT, GLOBAL and SCRATCH loads and
// stores. Their decoder fills both the data and the destination field: a
// load has no data operand, and a store has no destination.
func isFLATLoad(inst *insts.Inst) bool {
	return inst.Format != nil && inst.FormatType == insts.FLAT && inst.Opcode >= 16 && inst.Opcode <= 23
}

func isFLATStore(inst *insts.Inst) bool {
	return inst.Format != nil && inst.FormatType == insts.FLAT && inst.Opcode >= 24 && inst.Opcode <= 31
}

// destination returns the vector destination the instruction writes, if any.
func destination(inst *insts.Inst) *insts.Operand {
	if isFLATStore(inst) || inst.InstName == "v_nop" {
		return nil
	}
	return inst.Dst
}

// HasHazard checks if any source operand reads a register that is still busy.
func (s *Scoreboard) HasHazard(inst *insts.Inst) bool {
	return s.hasHazard(inst, nil)
}

// HasHazardWithCReuse checks the same hazards as HasHazard, but when the
// current WMMA forwards its accumulator from the preceding WMMA, its tied C
// operand (Src2) is not a register-file dependency.
func (s *Scoreboard) HasHazardWithCReuse(inst *insts.Inst, cReuse bool) bool {
	if !cReuse {
		return s.HasHazard(inst)
	}

	return s.hasHazard(inst, inst.Src2)
}

// MarkSGPRVALUHazard raises the VALU-read hazard for scalar destination
// registers written by an instruction.
func (s *Scoreboard) MarkSGPRVALUHazard(inst *insts.Inst, latency int) {
	if latency <= 0 || inst == nil {
		return
	}
	for _, op := range []*insts.Operand{inst.Dst, inst.SDst} {
		if op == nil || op.OperandType != insts.RegOperand || op.Register == nil ||
			!op.Register.IsSReg() {
			continue
		}
		base := op.Register.RegIndex()
		cnt := max(op.RegCount, 1)
		for i := 0; i < cnt && base+i < len(s.SGPRVALUUntil); i++ {
			if s.SGPRVALUUntil[base+i] < latency {
				s.SGPRVALUUntil[base+i] = latency
			}
			s.MaxBusy = max(s.MaxBusy, latency)
		}
	}
}

func (s *Scoreboard) hasHazard(inst *insts.Inst, skip *insts.Operand) bool {
	if inst != nil && inst.InstType != nil && inst.ExeUnit == insts.ExeUnitVALU {
		for _, op := range []*insts.Operand{inst.Src0, inst.Src1, inst.Src2} {
			if op == nil || op == skip || op.OperandType != insts.RegOperand ||
				op.Register == nil || !op.Register.IsSReg() {
				continue
			}
			base := op.Register.RegIndex()
			cnt := max(op.RegCount, 1)
			for i := 0; i < cnt && base+i < len(s.SGPRVALUUntil); i++ {
				if s.SGPRVALUUntil[base+i] > 0 {
					return true
				}
			}
		}
	}
	data := inst.Data
	if isFLATLoad(inst) {
		data = nil
	}
	operands := []*insts.Operand{
		inst.Src0, inst.Src1, inst.Src2,
		inst.Addr, data, inst.Data1, inst.Base, inst.Offset,
	}

	for _, op := range operands {
		if op == nil || op == skip {
			continue
		}

		if s.operandHasHazard(op) {
			return true
		}
	}

	if instReadsSCC(inst) && s.SCCBusyUntil > 0 {
		return true
	}

	if instReadsVCC(inst) && s.VCCBusyUntil > 0 {
		return true
	}

	if instReadsEXEC(inst) && s.EXECBusyUntil > 0 {
		return true
	}

	return false
}

func (s *Scoreboard) operandHasHazard(op *insts.Operand) bool {
	if op == nil || op.OperandType != insts.RegOperand || op.Register == nil {
		return false
	}

	reg := op.Register
	regCount := op.RegCount
	if regCount < 1 {
		regCount = 1
	}

	if reg.IsVReg() {
		base := reg.RegIndex()
		if op.Accumulator {
			base += s.AccumulatorOffset
		}
		for i := 0; i < regCount && reg.RegIndex()+i < 256; i++ {
			if s.VGPRBusyUntil[base+i] > 0 {
				return true
			}
		}
		return false
	}

	if reg.IsSReg() {
		base := reg.RegIndex()
		for i := 0; i < regCount && base+i < 102; i++ {
			if s.SGPRBusyUntil[base+i] > 0 {
				return true
			}
		}
		return false
	}

	switch reg.RegType {
	case insts.SCC:
		return s.SCCBusyUntil > 0
	case insts.VCC, insts.VCCLO, insts.VCCHI:
		return s.VCCBusyUntil > 0
	case insts.EXEC, insts.EXECLO, insts.EXECHI:
		return s.EXECBusyUntil > 0
	}

	return false
}

// AnyBusy returns true if any register counter is still > 0.
func (s *Scoreboard) AnyBusy() bool {
	return s.MaxBusy > 0
}

// ResetVALUBurst ends an early-issue VALU run. A non-VALU instruction or a
// branch redirect starts a new VALU stream on the wave.
func (s *Scoreboard) ResetVALUBurst() {
	s.VALUBurstWrites = [256]uint8{}
	s.VALUBurstDistinct = 0
	s.VALUBurstTotal = 0
	s.VALUBurstEnabled = false
}

// PrimeVALUBurst opens a fresh issue-ahead window at a control-flow
// redirect, matching the measured burst after a taken branch target.
func (s *Scoreboard) PrimeVALUBurst() {
	s.VALUBurstWrites = [256]uint8{}
	s.VALUBurstDistinct = 0
	s.VALUBurstTotal = 0
	s.VALUBurstEnabled = true
}

// SetVCCBusy raises the VCC busy counter to at least latency cycles.
func (s *Scoreboard) SetVCCBusy(latency int) {
	s.raise(&s.VCCBusyUntil, latency)
}

// AnyVCCBusy reports whether a VALU or scalar VCC write is still pending.
func (s *Scoreboard) AnyVCCBusy() bool {
	return s.VCCBusyUntil > 0
}

// VALUCanBypassRAW reports whether an ordinary VALU RAW hazard can enter the
// RDNA 3.5 early-issue queue. The queue accepts roughly one burst per active
// destination chain; once a destination has used its burst slots, dependent
// writes wait for the normal writeback scoreboard.
func (s *Scoreboard) VALUCanBypassRAW(inst *insts.Inst) bool {
	if !s.VALUBurstEnabled || !s.hazardOnlyFromVALUVGPR(inst) {
		return false
	}
	reg := inst.Dst
	if reg == nil || reg.OperandType != insts.RegOperand || reg.Register == nil || !reg.Register.IsVReg() {
		return true
	}
	idx := reg.Register.RegIndex()
	if idx < 0 || idx >= len(s.VALUBurstWrites) {
		return true
	}
	limit := uint8(7)
	if s.VALUBurstDistinct <= 1 && s.VALUBurstWrites[idx] > 0 {
		limit = 6
	}
	return s.VALUBurstWrites[idx] < limit
}

// NoteVALUIssue records a VALU issue for the early-issue burst window.
func (s *Scoreboard) NoteVALUIssue(inst *insts.Inst) {
	if inst == nil {
		return
	}
	if inst.ExeUnit == insts.ExeUnitBranch ||
		inst.ExeUnit == insts.ExeUnitScalar {
		s.PrimeVALUBurst()
		return
	}
	if inst.ExeUnit != insts.ExeUnitVALU || isWMMAInst(inst) {
		s.ResetVALUBurst()
		return
	}
	if !s.VALUBurstEnabled {
		return
	}
	s.VALUBurstTotal++
	reg := inst.Dst
	if reg == nil || reg.OperandType != insts.RegOperand || reg.Register == nil || !reg.Register.IsVReg() {
		return
	}
	idx := reg.Register.RegIndex()
	if idx >= 0 && idx < len(s.VALUBurstWrites) {
		if s.VALUBurstWrites[idx] == 0 {
			s.VALUBurstDistinct++
		}
		if s.VALUBurstWrites[idx] < 255 {
			s.VALUBurstWrites[idx]++
		}
	}
}

// hazardOnlyFromVALUVGPR reports that the instruction's hazard is limited to
// ordinary VALU VGPR writebacks (no scalar, VCC, SCC, EXEC, or memory hazard).
//
//nolint:gocognit,gocyclo,funlen
func (s *Scoreboard) hazardOnlyFromVALUVGPR(inst *insts.Inst) bool {
	if inst == nil {
		return false
	}
	if instReadsSCC(inst) && s.SCCBusyUntil > 0 {
		return false
	}
	vccHazard := false
	if s.VCCBusyUntil > 0 {
		if inst.FormatType == insts.VOPC {
			return false
		}
		for _, op := range []*insts.Operand{inst.Src0, inst.Src1, inst.Src2} {
			if op != nil && op.OperandType == insts.RegOperand && op.Register != nil {
				switch op.Register.RegType {
				case insts.VCC, insts.VCCLO, insts.VCCHI:
					vccHazard = true
				}
			}
		}
	}
	if instReadsEXEC(inst) && s.EXECBusyUntil > 0 {
		return false
	}
	data := inst.Data
	if isFLATLoad(inst) {
		data = nil
	}
	ops := []*insts.Operand{
		inst.Src0, inst.Src1, inst.Src2,
		inst.Addr, data, inst.Data1, inst.Base, inst.Offset,
	}
	foundVALU := false
	for _, op := range ops {
		if op == nil || op.OperandType != insts.RegOperand || op.Register == nil {
			continue
		}
		reg := op.Register
		cnt := op.RegCount
		if cnt < 1 {
			cnt = 1
		}
		if reg.IsVReg() {
			base := reg.RegIndex()
			if op.Accumulator {
				base += s.AccumulatorOffset
			}
			for i := 0; i < cnt && reg.RegIndex()+i < 256; i++ {
				idx := base + i
				if idx < 0 || idx >= len(s.VGPRBusyUntil) {
					continue
				}
				if s.VGPRBusyUntil[idx] > 0 {
					if !s.VGPRFromVALU[idx] {
						return false
					}
					foundVALU = true
				}
			}
		} else if reg.IsSReg() {
			base := reg.RegIndex()
			for i := 0; i < cnt && base+i < len(s.SGPRBusyUntil); i++ {
				if s.SGPRBusyUntil[base+i] > 0 {
					return false
				}
			}
		} else {
			switch reg.RegType {
			case insts.SCC:
				if s.SCCBusyUntil > 0 {
					return false
				}
			case insts.VCC, insts.VCCLO, insts.VCCHI:
				if s.VCCBusyUntil > 0 {
					vccHazard = true
				}
			case insts.EXEC, insts.EXECLO, insts.EXECHI:
				if s.EXECBusyUntil > 0 {
					return false
				}
			}
		}
	}
	return foundVALU || vccHazard
}

// Clear resets all counters to 0.
func (s *Scoreboard) Clear() {
	s.VGPRBusyUntil = [512]int{}
	s.VGPRFromVALU = [512]bool{}
	s.ResetVALUBurst()
	s.SGPRBusyUntil = [102]int{}
	s.SGPRVALUUntil = [102]int{}
	s.SCCBusyUntil = 0
	s.VCCBusyUntil = 0
	s.EXECBusyUntil = 0
	s.MaxBusy = 0
}

// isSCCBranch reports whether the instruction is a conditional branch on SCC.
func isSCCBranch(inst *insts.Inst) bool {
	return inst.FormatType == insts.SOPP &&
		(inst.InstName == "s_cbranch_scc0" || inst.InstName == "s_cbranch_scc1")
}

// isIndirectJump reports whether the instruction jumps to an address held in
// SGPRs.
func isIndirectJump(inst *insts.Inst) bool {
	return inst.FormatType == insts.SOP1 && (inst.InstName == "s_setpc_b64" || inst.InstName == "s_swappc_b64")
}

// readsScalarALUResult reports whether the branch unit reads a result of the
// scalar ALU to resolve the instruction: SCC for a conditional branch on SCC,
// or the SGPR pair that holds the target of s_setpc_b64.
func readsScalarALUResult(inst *insts.Inst) bool {
	return isSCCBranch(inst) || isIndirectJump(inst)
}

// writesSCC reports whether a scalar ALU instruction updates SCC. Plain
// scientific moves and getreg do not, so they do not arm the SCC->branch wait.
func writesSCC(inst *insts.Inst) bool {
	if inst == nil || inst.ExeUnit != insts.ExeUnitScalar || inst.ExeUnit == insts.ExeUnitSpecial {
		return false
	}
	switch inst.FormatType {
	case insts.SOPC:
		return true
	case insts.SOP2:
		return true
	case insts.SOPK:
		name := inst.InstName
		return strings.HasPrefix(name, "s_cmpk_") || name == "s_addk_i32"
	case insts.SOP1:
		name := inst.InstName
		return name != "s_mov_b32" && name != "s_mov_b64" && name != "s_getreg_b32"
	default:
		return false
	}
}

// isScalarALU reports whether the instruction runs on the scalar ALU, which
// covers every instruction that writes SCC. Scalar memory instructions do not.
func isScalarALU(inst *insts.Inst) bool {
	switch inst.FormatType {
	case insts.SOP1, insts.SOP2, insts.SOPK, insts.SOPC:
		return true
	default:
		return false
	}
}

// scoreboardLatency returns the number of cycles an instruction keeps its
// destination registers busy, based on its execution unit. f64 VALU
// instructions take twice as long as other VALU instructions unless
// uniformVALUCycles is set. LDS/VMem instructions return 0 (not tracked by
// scoreboard; handled by s_waitcnt).
func scoreboardLatency(inst *insts.Inst, uniformVALUCycles bool) int {
	if isWMMAInst(inst) {
		return wmmaPipeInterval
	}
	if isVOPDInst(inst) {
		return vopdExecutionCycles
	}

	switch inst.ExeUnit {
	case insts.ExeUnitVALU:
		if !uniformVALUCycles && strings.Contains(inst.InstName, "f64") {
			return 8
		}
		return 4
	case insts.ExeUnitScalar:
		return 2
	case insts.ExeUnitBranch:
		return 3
	default:
		return 0 // LDS/VMem/Special - don't track
	}
}

// rdna35ScoreboardLatency returns the RDNA3.5 result latency used by the
// scoreboard. WMMA completion is normally supplied by the SIMD's WMMA pipe;
// this value is only the fallback for a WMMA not admitted through that path.
func rdna35ScoreboardLatency(inst *insts.Inst) int {
	if inst == nil {
		return 0
	}
	if isWMMAInst(inst) {
		return wmmaPipeInterval
	}
	if isVOPDInst(inst) {
		return valuResultLatency
	}
	if inst.InstName == "s_getreg_b32" {
		return 1
	}

	switch inst.ExeUnit {
	case insts.ExeUnitVALU:
		return valuDelayLatency
	case insts.ExeUnitScalar:
		return saluResultLatency
	case insts.ExeUnitBranch:
		return 3
	default:
		return 0
	}
}

func instReadsSCC(inst *insts.Inst) bool {
	switch instructionName(inst) {
	case "s_cbranch_scc0", "s_cbranch_scc1", "s_cselect_b32":
		return true
	}

	return false
}

func instReadsVCC(inst *insts.Inst) bool {
	switch instructionName(inst) {
	case "s_cbranch_vccz", "s_cbranch_vccnz":
		return true
	}

	return false
}

func instReadsEXEC(inst *insts.Inst) bool {
	switch instructionName(inst) {
	case "s_cbranch_execz", "s_cbranch_execnz",
		"s_and_saveexec_b32", "s_or_saveexec_b32",
		"s_xor_saveexec_b32", "s_andn2_saveexec_b32",
		"s_orn2_saveexec_b32", "s_nand_saveexec_b32",
		"s_nor_saveexec_b32", "s_xnor_saveexec_b32":
		return true
	}

	return false
}

func instWritesEXEC(inst *insts.Inst) bool {
	if inst == nil {
		return false
	}

	if operandWritesEXEC(inst.Dst) || operandWritesEXEC(inst.SDst) {
		return true
	}

	return instReadsEXEC(inst)
}

func operandWritesEXEC(op *insts.Operand) bool {
	if op == nil || op.OperandType != insts.RegOperand || op.Register == nil {
		return false
	}

	switch op.Register.RegType {
	case insts.EXEC, insts.EXECLO, insts.EXECHI:
		return true
	default:
		return false
	}
}

// VALUHazardRemaining returns the largest remaining busy count among a next
// instruction's VGPR sources that were written by an ordinary VALU. It is
// used for the RDNA 3.5 un-delayed RAW stall rule.
func (s *Scoreboard) VALUHazardRemaining(inst *insts.Inst) int {
	if inst == nil {
		return 0
	}
	data := inst.Data
	if isFLATLoad(inst) {
		data = nil
	}
	remaining := 0
	for _, op := range []*insts.Operand{
		inst.Src0, inst.Src1, inst.Src2, inst.Addr, data, inst.Data1,
		inst.Base, inst.Offset,
	} {
		if op == nil || op.OperandType != insts.RegOperand || op.Register == nil ||
			!op.Register.IsVReg() {
			continue
		}
		base := op.Register.RegIndex()
		count := max(op.RegCount, 1)
		if op.Accumulator {
			base += s.AccumulatorOffset
		}
		for i := 0; i < count && base+i < len(s.VGPRBusyUntil); i++ {
			idx := base + i
			if s.VGPRFromVALU[idx] && s.VGPRBusyUntil[idx] > remaining {
				remaining = s.VGPRBusyUntil[idx]
			}
		}
	}
	return remaining
}

// AnyVGPRBusy returns true if any VGPR destination is still busy.
func (s *Scoreboard) AnyVGPRBusy() bool {
	for _, v := range s.VGPRBusyUntil {
		if v > 0 {
			return true
		}
	}
	for _, v := range s.SGPRBusyUntil {
		if v > 0 {
			return true
		}
	}
	return s.SCCBusyUntil > 0 || s.VCCBusyUntil > 0 || s.EXECBusyUntil > 0
}

func instructionName(inst *insts.Inst) string {
	if inst == nil || inst.InstType == nil {
		return ""
	}

	return inst.InstName
}
