package wavefront

import "github.com/sarchlab/mgpusim/v5/amd/insts"

// Scoreboard tracks per-wavefront register availability for hazard detection.
// Each entry stores the number of cycles until the register becomes available.
type Scoreboard struct {
	VGPRBusyUntil     []int // cycle counter for each VGPR
	VGPRLoadBusyUntil []int // post-vmcnt load-result-ready counters
	VGPRPending       []int // outstanding async load dependencies
	SGPRBusyUntil     []int // cycle counter for each SGPR
	SCCBusyUntil      int
	VCCBusyUntil      int
	EXECBusyUntil     int
}

// NewScoreboard creates a scoreboard sized for the selected architecture.
func NewScoreboard(vgprCount, sgprCount int) *Scoreboard {
	return &Scoreboard{
		VGPRBusyUntil:     make([]int, vgprCount),
		VGPRLoadBusyUntil: make([]int, vgprCount),
		VGPRPending:       make([]int, vgprCount),
		SGPRBusyUntil:     make([]int, sgprCount),
	}
}

// Tick decrements all non-zero counters by 1 each cycle.
func (s *Scoreboard) Tick() {
	for i := range s.VGPRBusyUntil {
		if s.VGPRBusyUntil[i] > 0 {
			s.VGPRBusyUntil[i]--
		}
		if s.VGPRLoadBusyUntil[i] > 0 {
			s.VGPRLoadBusyUntil[i]--
		}
	}

	for i := range s.SGPRBusyUntil {
		if s.SGPRBusyUntil[i] > 0 {
			s.SGPRBusyUntil[i]--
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

// MarkLoadBusy marks destination VGPRs as blocked by a post-vmcnt
// load-result-ready latency.
func (s *Scoreboard) MarkLoadBusy(inst *insts.Inst, latency int) {
	if latency <= 0 {
		return
	}

	s.markOperandLoadBusy(inst.Dst, latency)
}

// MarkBusy marks destination registers of the instruction as busy for the
// given number of cycles. It examines Dst (VGPR/SGPR), SDst, and implicit
// SCC/VCC writes.
func (s *Scoreboard) MarkBusy(inst *insts.Inst, latency int) {
	if latency <= 0 {
		return
	}

	s.markOperandBusy(inst.Dst, latency)
	s.markOperandBusy(inst.SDst, latency)

	// Scalar ALU instructions implicitly write SCC.
	if inst.ExeUnit == insts.ExeUnitScalar {
		s.SCCBusyUntil = max(s.SCCBusyUntil, latency)
	}

	// VOPC comparison instructions implicitly write VCC.
	if inst.Format != nil && inst.FormatType == insts.VOPC {
		s.VCCBusyUntil = max(s.VCCBusyUntil, latency)
	}

	if instWritesEXEC(inst) {
		s.EXECBusyUntil = max(s.EXECBusyUntil, latency)
	}
}

// MarkPending marks destination VGPRs as blocked by an outstanding async load.
func (s *Scoreboard) MarkPending(inst *insts.Inst) {
	s.markOperandPending(inst.Dst)
}

// ClearPending clears one outstanding async-load dependency from destination VGPRs.
func (s *Scoreboard) ClearPending(inst *insts.Inst) {
	s.clearOperandPending(inst.Dst)
}

func (s *Scoreboard) markOperandBusy(op *insts.Operand, latency int) {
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
		for i := 0; i < regCount && base+i < len(s.VGPRBusyUntil); i++ {
			s.VGPRBusyUntil[base+i] = max(s.VGPRBusyUntil[base+i], latency)
		}
		return
	}

	if reg.IsSReg() {
		base := reg.RegIndex()
		for i := 0; i < regCount && base+i < len(s.SGPRBusyUntil); i++ {
			s.SGPRBusyUntil[base+i] = max(s.SGPRBusyUntil[base+i], latency)
		}
		return
	}

	switch reg.RegType {
	case insts.SCC:
		s.SCCBusyUntil = max(s.SCCBusyUntil, latency)
	case insts.VCC, insts.VCCLO, insts.VCCHI:
		s.VCCBusyUntil = max(s.VCCBusyUntil, latency)
	case insts.EXEC, insts.EXECLO, insts.EXECHI:
		s.EXECBusyUntil = max(s.EXECBusyUntil, latency)
	}
}

func (s *Scoreboard) markOperandLoadBusy(op *insts.Operand, latency int) {
	if op == nil || op.OperandType != insts.RegOperand || op.Register == nil {
		return
	}

	reg := op.Register
	if !reg.IsVReg() {
		return
	}

	regCount := op.RegCount
	if regCount < 1 {
		regCount = 1
	}

	base := reg.RegIndex()
	for i := 0; i < regCount && base+i < len(s.VGPRLoadBusyUntil); i++ {
		s.VGPRLoadBusyUntil[base+i] = max(s.VGPRLoadBusyUntil[base+i], latency)
	}
}

func (s *Scoreboard) markOperandPending(op *insts.Operand) {
	if op == nil || op.OperandType != insts.RegOperand || op.Register == nil {
		return
	}

	reg := op.Register
	if !reg.IsVReg() {
		return
	}

	regCount := op.RegCount
	if regCount < 1 {
		regCount = 1
	}

	base := reg.RegIndex()
	for i := 0; i < regCount && base+i < len(s.VGPRPending); i++ {
		s.VGPRPending[base+i]++
	}
}

func (s *Scoreboard) clearOperandPending(op *insts.Operand) {
	if op == nil || op.OperandType != insts.RegOperand || op.Register == nil {
		return
	}

	reg := op.Register
	if !reg.IsVReg() {
		return
	}

	regCount := op.RegCount
	if regCount < 1 {
		regCount = 1
	}

	base := reg.RegIndex()
	for i := 0; i < regCount && base+i < len(s.VGPRPending); i++ {
		if s.VGPRPending[base+i] > 0 {
			s.VGPRPending[base+i]--
		}
	}
}

// HasHazard checks if any source operand reads a register that is still busy.
func (s *Scoreboard) HasHazard(inst *insts.Inst) bool {
	operands := []*insts.Operand{
		inst.Src0, inst.Src1, inst.Src2,
		inst.Addr, inst.Data, inst.Base, inst.Offset,
	}

	for _, op := range operands {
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

func instReadsSCC(inst *insts.Inst) bool {
	if inst == nil {
		return false
	}

	switch inst.InstName {
	case "s_cbranch_scc0", "s_cbranch_scc1", "s_cselect_b32":
		return true
	}

	return false
}

func instReadsVCC(inst *insts.Inst) bool {
	if inst == nil {
		return false
	}

	switch inst.InstName {
	case "s_cbranch_vccz", "s_cbranch_vccnz":
		return true
	}

	return false
}

func instReadsEXEC(inst *insts.Inst) bool {
	if inst == nil {
		return false
	}

	switch inst.InstName {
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
		for i := 0; i < regCount && base+i < len(s.VGPRBusyUntil); i++ {
			if s.VGPRBusyUntil[base+i] > 0 || s.VGPRLoadBusyUntil[base+i] > 0 ||
				s.VGPRPending[base+i] > 0 {
				return true
			}
		}
		return false
	}

	if reg.IsSReg() {
		base := reg.RegIndex()
		for i := 0; i < regCount && base+i < len(s.SGPRBusyUntil); i++ {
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
	for _, v := range s.VGPRBusyUntil {
		if v > 0 {
			return true
		}
	}
	for _, v := range s.VGPRLoadBusyUntil {
		if v > 0 {
			return true
		}
	}
	for _, v := range s.VGPRPending {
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

// AnyVGPRBusy returns true if any VGPR destination is still busy.
func (s *Scoreboard) AnyVGPRBusy() bool {
	for _, v := range s.VGPRBusyUntil {
		if v > 0 {
			return true
		}
	}
	for _, v := range s.VGPRLoadBusyUntil {
		if v > 0 {
			return true
		}
	}
	for _, v := range s.VGPRPending {
		if v > 0 {
			return true
		}
	}

	return false
}

// AnyLoadBusy returns true if any async load destination still has either an
// outstanding return or a post-vmcnt load-result-ready delay.
func (s *Scoreboard) AnyLoadBusy() bool {
	for _, v := range s.VGPRLoadBusyUntil {
		if v > 0 {
			return true
		}
	}
	for _, v := range s.VGPRPending {
		if v > 0 {
			return true
		}
	}

	return false
}

// Clear resets all counters to 0.
func (s *Scoreboard) Clear() {
	clear(s.VGPRBusyUntil)
	clear(s.VGPRLoadBusyUntil)
	clear(s.VGPRPending)
	clear(s.SGPRBusyUntil)
	s.SCCBusyUntil = 0
	s.VCCBusyUntil = 0
	s.EXECBusyUntil = 0
}
