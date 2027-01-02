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
	VGPRFromVALU      [512]bool // busy entry was set by a VALU/WMMA instruction
	VGPRFromWMMA      [512]bool // busy entry was set by a WMMA instruction
	SGPRBusyUntil [102]int  // cycle counter for each SGPR
	SGPRFromSALU  [102]bool // busy entry was set by a scalar ALU instruction
	SGPRFromVALU  [102]bool // busy entry was set by a VALU SDst carry/mask write
	// SGPRVALUUntil tracks scalar results that a VALU or VMEM source port
	// cannot consume yet; SALU consumers use the shorter SGPRBusyUntil latency.
	// EXECVALUUntil tracks the same +8-cycle SALU->vector hazard when a scalar
	// instruction writes EXEC (probe_exec_vmem m2/m3: s_or_b32 exec_lo ->
	// VALU/VMEM = +8 cycles).
	SGPRVALUUntil [102]int
	EXECVALUUntil int
	// SGPRSMEMUntil tracks scalar ALU results before an SMEM instruction can
	// read them from the SGPR register file (+9 cycles after SALU execute,
	// matching SALU->Branch register-file read). SALUSMEMUntil tracks the
	// structural SALU->SMEM scalar pipeline drain (+8 cycles after SALU
	// execute even without an SGPR match; measured by probe_smem_hazard2).
	SGPRSMEMUntil [102]int
	SALUSMEMUntil int
	// SGPRSALUForwardUntil tracks SGPRs still present in the RDNA 3.5 SALU
	// forwarding pipeline (5-cycle window after producer execute). A scalar
	// compare reading a forwarding SGPR skips the 2-cycle SGPR register-file
	// read stage (7-cycle execute-to-branch latency vs 9 cycles from the
	// register file; verified by salu_sep/scc_probe2 on gfx1151).
	SGPRSALUForwardUntil [102]int
	SCCBusyUntil         int
	SCCFromSALU   bool
	VCCBusyUntil  int
	VCCFromVALU   bool
	EXECBusyUntil int
	// MaxBusy is the largest of the counters above.
	MaxBusy int
}

// NewScoreboard creates a new Scoreboard with all counters at zero.
func NewScoreboard() *Scoreboard {
	return &Scoreboard{}
}

func decrementCounters(counters []int) {
	for i := range counters {
		if counters[i] > 0 {
			counters[i]--
		}
	}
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
				s.VGPRFromWMMA[i] = false
			}
		}
	}

	for i := range s.SGPRBusyUntil {
		if s.SGPRBusyUntil[i] > 0 {
			s.SGPRBusyUntil[i]--
			if s.SGPRBusyUntil[i] == 0 {
				s.SGPRFromSALU[i] = false
				s.SGPRFromVALU[i] = false
			}
		}
	}
	decrementCounters(s.SGPRVALUUntil[:])
	decrementCounters(s.SGPRSMEMUntil[:])
	decrementCounters(s.SGPRSALUForwardUntil[:])
	if s.EXECVALUUntil > 0 {
		s.EXECVALUUntil--
	}
	if s.SALUSMEMUntil > 0 {
		s.SALUSMEMUntil--
	}

	if s.SCCBusyUntil > 0 {
		s.SCCBusyUntil--
		if s.SCCBusyUntil == 0 {
			s.SCCFromSALU = false
		}
	}

	if s.VCCBusyUntil > 0 {
		s.VCCBusyUntil--
		if s.VCCBusyUntil == 0 {
			s.VCCFromVALU = false
		}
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

	fromVALU := inst.ExeUnit == insts.ExeUnitVALU
	fromWMMA := isWMMAInst(inst)
	fromSALU := isSALUFIFOInst(inst)
	s.markOperandBusy(destination(inst), latency, fromVALU, fromWMMA, fromSALU)
	s.markOperandBusy(inst.VOPDDstX, latency, fromVALU, fromWMMA, fromSALU)
	s.markOperandBusy(inst.VOPDDstY, latency, fromVALU, fromWMMA, fromSALU)
	s.markOperandBusy(inst.SDst, latency, fromVALU, fromWMMA, fromSALU)

	// Scalar ALU instructions that set flags implicitly write SCC.
	if inst.ExeUnit == insts.ExeUnitScalar && writesSCC(inst) {
		if latency >= s.SCCBusyUntil {
			s.SCCFromSALU = fromSALU
		}
		s.raise(&s.SCCBusyUntil, latency)
	}

	// VOPC comparison instructions implicitly write VCC, except v_cmpx_*
	// which writes EXEC instead of VCC.
	if inst.Format != nil && inst.FormatType == insts.VOPC && !isVCmpxInst(inst) {
		if latency >= s.VCCBusyUntil {
			s.VCCFromVALU = true
		}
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

func (s *Scoreboard) markOperandBusy(
	op *insts.Operand, latency int, fromVALU, fromWMMA, fromSALU bool,
) {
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
				s.VGPRFromVALU[idx] = fromVALU
				s.VGPRFromWMMA[idx] = fromWMMA
			}
			s.raise(&s.VGPRBusyUntil[idx], latency)
		}
		return
	}

	if reg.IsSReg() {
		base := reg.RegIndex()
		for i := 0; i < regCount && base+i < 102; i++ {
			if latency >= s.SGPRBusyUntil[base+i] {
				s.SGPRFromSALU[base+i] = fromSALU
				s.SGPRFromVALU[base+i] = fromVALU
			}
			s.raise(&s.SGPRBusyUntil[base+i], latency)
		}
		return
	}

	switch reg.RegType {
	case insts.SCC:
		if latency >= s.SCCBusyUntil {
			s.SCCFromSALU = fromSALU
		}
		s.raise(&s.SCCBusyUntil, latency)
	case insts.VCC, insts.VCCLO, insts.VCCHI:
		if latency >= s.VCCBusyUntil {
			s.VCCFromVALU = fromVALU
		}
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
	if inst.Format == nil || inst.FormatType != insts.FLAT {
		return false
	}
	return (inst.Opcode >= 24 && inst.Opcode <= 31) ||
		inst.Opcode == 36 || inst.Opcode == 37
}

func isSMEMLoad(inst *insts.Inst) bool {
	return inst.Format != nil && inst.FormatType == insts.SMEM && inst.Opcode <= 4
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

// MarkEXECVALUHazard raises the EXEC->vector (VALU/VMEM/LDS) hazard counter
// for an EXEC-writing instruction (e.g. +5 cycles after v_cmpx_* on RDNA 3.5).
func (s *Scoreboard) MarkEXECVALUHazard(latency int) {
	if latency <= 0 {
		return
	}
	s.raise(&s.EXECVALUUntil, latency)
}

// SetEXECBusy raises the EXEC busy counter to at least latency cycles for a
// VALU instruction writing EXEC (v_cmpx_* -> SALU EXEC reader).
func (s *Scoreboard) SetEXECBusy(latency int) {
	if latency <= 0 {
		return
	}
	s.raise(&s.EXECBusyUntil, latency)
}

// MarkSGPRVALUHazard raises the VALU-read hazard for scalar destination
// registers (including EXEC) written by an instruction.
func (s *Scoreboard) MarkSGPRVALUHazard(inst *insts.Inst, latency int) {
	if latency <= 0 || inst == nil {
		return
	}
	if instWritesEXEC(inst) {
		s.raise(&s.EXECVALUUntil, latency)
	}
	for _, op := range []*insts.Operand{inst.Dst, inst.SDst} {
		if op == nil || op.OperandType != insts.RegOperand || op.Register == nil {
			continue
		}
		switch op.Register.RegType {
		case insts.EXEC, insts.EXECLO, insts.EXECHI:
			s.raise(&s.EXECVALUUntil, latency)
			continue
		}
		if !op.Register.IsSReg() {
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

// MarkSALUSMEMHazard records the RDNA 3.5 scalar-ALU SGPR-destination
// (SA_SDST) to SMEM pipeline drain (+8 cycles after SALU execute) and SGPR
// register-file read latency (+9 cycles after SALU execute). Instructions that
// write only EXEC or SCC (e.g. s_or_b32 exec_lo, s_cmp_*) do not arm SA_SDST.
func (s *Scoreboard) MarkSALUSMEMHazard(inst *insts.Inst, execOffset int) {
	if inst == nil {
		return
	}
	wroteSGPR := false
	for _, op := range []*insts.Operand{inst.Dst, inst.SDst} {
		if op == nil || op.OperandType != insts.RegOperand || op.Register == nil ||
			!op.Register.IsSReg() {
			continue
		}
		wroteSGPR = true
		base := op.Register.RegIndex()
		cnt := max(op.RegCount, 1)
		for i := 0; i < cnt && base+i < len(s.SGPRSMEMUntil); i++ {
			s.raise(&s.SGPRSMEMUntil[base+i], execOffset+9)
		}
	}
	if wroteSGPR {
		s.raise(&s.SALUSMEMUntil, execOffset+8)
	}
}

// MarkSMEMReturnBusy marks the SGPR destinations of a completed RDNA 3.5 SMEM
// load busy for SALU FIFO consumers during SGPR writeback completion.
func (s *Scoreboard) MarkSMEMReturnBusy(op *insts.Operand, latency int) {
	if latency <= 0 || op == nil || op.OperandType != insts.RegOperand ||
		op.Register == nil || !op.Register.IsSReg() {
		return
	}
	s.markOperandBusy(op, latency, false, false, true)
}

// MarkSALUForward records that the scalar destination registers of inst are in
// the RDNA 3.5 SALU forwarding pipeline for window cycles.
func (s *Scoreboard) MarkSALUForward(inst *insts.Inst, window int) {
	if window <= 0 || inst == nil {
		return
	}
	for _, op := range []*insts.Operand{inst.Dst, inst.SDst} {
		if op == nil || op.OperandType != insts.RegOperand || op.Register == nil ||
			!op.Register.IsSReg() {
			continue
		}
		base := op.Register.RegIndex()
		cnt := max(op.RegCount, 1)
		for i := 0; i < cnt && base+i < len(s.SGPRSALUForwardUntil); i++ {
			if s.SGPRSALUForwardUntil[base+i] < window {
				s.SGPRSALUForwardUntil[base+i] = window
			}
			s.MaxBusy = max(s.MaxBusy, window)
		}
	}
}

// maxSALUForwardRem returns the largest remaining forwarding-window count among
// inst's SGPR source operands, or 0 if all SGPR sources must be read from the
// SGPR register file.
func (s *Scoreboard) maxSALUForwardRem(inst *insts.Inst) int {
	if inst == nil {
		return 0
	}
	maxRem := 0
	for _, op := range []*insts.Operand{inst.Src0, inst.Src1, inst.Src2} {
		if op == nil || op.OperandType != insts.RegOperand || op.Register == nil ||
			!op.Register.IsSReg() {
			continue
		}
		base := op.Register.RegIndex()
		cnt := max(op.RegCount, 1)
		for i := 0; i < cnt && base+i < len(s.SGPRSALUForwardUntil); i++ {
			if s.SGPRSALUForwardUntil[base+i] > maxRem {
				maxRem = s.SGPRSALUForwardUntil[base+i]
			}
		}
	}
	return maxRem
}

// flatSAddrRegPair returns the starting SGPR index and register count (2) when
// inst is a FLAT/GLOBAL/SCRATCH instruction using a scalar base pair via SAddr.
func flatSAddrRegPair(inst *insts.Inst) (base int, cnt int, ok bool) {
	if inst == nil || inst.Format == nil || inst.FormatType != insts.FLAT ||
		inst.Addr == nil || inst.Addr.RegCount != 1 || inst.SAddr == nil {
		return 0, 0, false
	}
	v := inst.SAddr.IntValue
	if v < 0 || v == 0x7F || v == 124 || int(v) >= 102 {
		return 0, 0, false
	}
	return int(v), 2, true
}

func hasBusySRegInTable(ops []*insts.Operand, skip *insts.Operand, until []int) bool {
	for _, op := range ops {
		if op == nil || op == skip || op.OperandType != insts.RegOperand ||
			op.Register == nil || !op.Register.IsSReg() {
			continue
		}
		base := op.Register.RegIndex()
		cnt := max(op.RegCount, 1)
		for i := 0; i < cnt && base+i < len(until); i++ {
			if until[base+i] > 0 {
				return true
			}
		}
	}
	return false
}

func (s *Scoreboard) hasSGPRVALUHazard(inst *insts.Inst, skip *insts.Operand) bool {
	if inst == nil || inst.InstType == nil {
		return false
	}
	if inst.FormatType == insts.SMEM {
		return s.SALUSMEMUntil > 0 ||
			hasBusySRegInTable([]*insts.Operand{inst.Base, inst.Offset}, skip, s.SGPRSMEMUntil[:])
	}
	if s.EXECVALUUntil > 0 &&
		(inst.ExeUnit == insts.ExeUnitVALU || inst.ExeUnit == insts.ExeUnitVMem ||
			inst.ExeUnit == insts.ExeUnitLDS) {
		return true
	}
	if inst.ExeUnit != insts.ExeUnitVALU && inst.ExeUnit != insts.ExeUnitVMem {
		return false
	}
	ops := []*insts.Operand{
		inst.Src0, inst.Src1, inst.Src2,
		inst.VOPDSrc0X, inst.VOPDSrc1X, inst.VOPDSrc0Y, inst.VOPDSrc1Y,
	}
	if inst.ExeUnit == insts.ExeUnitVMem {
		ops = append(ops, inst.Base, inst.Offset)
	}
	if hasBusySRegInTable(ops, skip, s.SGPRVALUUntil[:]) {
		return true
	}
	if inst.ExeUnit == insts.ExeUnitVMem {
		if base, cnt, ok := flatSAddrRegPair(inst); ok {
			for i := 0; i < cnt && base+i < len(s.SGPRVALUUntil); i++ {
				if s.SGPRVALUUntil[base+i] > 0 {
					return true
				}
			}
		}
	}
	return false
}

func (s *Scoreboard) hasHazard(inst *insts.Inst, skip *insts.Operand) bool {
	if s.hasSGPRVALUHazard(inst, skip) {
		return true
	}
	data := inst.Data
	if isFLATLoad(inst) || isSMEMLoad(inst) {
		data = nil
	}
	operands := []*insts.Operand{
		inst.Src0, inst.Src1, inst.Src2,
		inst.VOPDSrc0X, inst.VOPDSrc1X, inst.VOPDSrc0Y, inst.VOPDSrc1Y,
		inst.Addr, data, inst.Data1, inst.Base, inst.Offset,
	}
	if inst.Format != nil && inst.FormatType == insts.SOP1 &&
		inst.Opcode >= 16 && inst.Opcode <= 19 {
		// s_bitset{0,1}_b{32,64} read-modify-write Dst.
		operands = append(operands, inst.Dst)
	}

	for _, op := range operands {
		if op == nil || op == skip {
			continue
		}

		if s.operandHasHazard(op) {
			return true
		}
	}

	if base, cnt, ok := flatSAddrRegPair(inst); ok {
		for i := 0; i < cnt && base+i < len(s.SGPRBusyUntil); i++ {
			if s.SGPRBusyUntil[base+i] > 0 {
				return true
			}
		}
	}

	if instReadsSCC(inst) && s.SCCBusyUntil > 0 {
		return true
	}

	if (instReadsVCC(inst) ||
		(inst.InstType != nil && inst.ExeUnit != insts.ExeUnitVALU && instWritesVCC(inst))) &&
		s.VCCBusyUntil > 0 {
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

// SetVCCBusy raises the VCC busy counter to at least latency cycles for a
// VALU instruction writing VCC (e.g. v_add_co_u32 / v_cmp_*).
func (s *Scoreboard) SetVCCBusy(latency int) {
	if latency >= s.VCCBusyUntil {
		s.VCCFromVALU = true
	}
	s.raise(&s.VCCBusyUntil, latency)
}

// AnyVCCBusy reports whether a VALU or scalar VCC write is still pending.
func (s *Scoreboard) AnyVCCBusy() bool {
	return s.VCCBusyUntil > 0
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
	foundVALU := false
	if s.VCCBusyUntil > 0 {
		if inst.FormatType == insts.VOPC {
			return false
		}
		if instReadsVCC(inst) {
			if s.VCCFromVALU {
				foundVALU = true
			} else {
				vccHazard = true
			}
		}
		for _, op := range []*insts.Operand{inst.Src0, inst.Src1, inst.Src2} {
			if op != nil && op.OperandType == insts.RegOperand && op.Register != nil {
				switch op.Register.RegType {
				case insts.VCC, insts.VCCLO, insts.VCCHI:
					if s.VCCFromVALU {
						foundVALU = true
					} else {
						vccHazard = true
					}
				}
			}
		}
	}
	if (instReadsEXEC(inst) && s.EXECBusyUntil > 0) ||
		(s.EXECVALUUntil > 0 &&
			(inst.ExeUnit == insts.ExeUnitVALU || inst.ExeUnit == insts.ExeUnitVMem ||
				inst.ExeUnit == insts.ExeUnitLDS)) {
		return false
	}
	data := inst.Data
	if isFLATLoad(inst) || isSMEMLoad(inst) {
		data = nil
	}
	ops := []*insts.Operand{
		inst.Src0, inst.Src1, inst.Src2,
		inst.VOPDSrc0X, inst.VOPDSrc1X, inst.VOPDSrc0Y, inst.VOPDSrc1Y,
		inst.Addr, data, inst.Data1, inst.Base, inst.Offset,
	}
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
					if !s.SGPRFromVALU[base+i] {
						return false
					}
					foundVALU = true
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
					if s.VCCFromVALU {
						foundVALU = true
					} else {
						vccHazard = true
					}
				}
			case insts.EXEC, insts.EXECLO, insts.EXECHI:
				if s.EXECBusyUntil > 0 {
					return false
				}
			}
		}
	}
	return foundVALU && !vccHazard
}

// Clear resets all counters to 0.
func (s *Scoreboard) Clear() {
	s.VGPRBusyUntil = [512]int{}
	s.VGPRFromVALU = [512]bool{}
	s.VGPRFromWMMA = [512]bool{}
	s.SGPRBusyUntil = [102]int{}
	s.SGPRFromSALU = [102]bool{}
	s.SGPRFromVALU = [102]bool{}
	s.SGPRVALUUntil = [102]int{}
	s.EXECVALUUntil = 0
	s.SGPRSMEMUntil = [102]int{}
	s.SALUSMEMUntil = 0
	s.SGPRSALUForwardUntil = [102]int{}
	s.SCCBusyUntil = 0
	s.SCCFromSALU = false
	s.VCCBusyUntil = 0
	s.VCCFromVALU = false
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

// writesSCC reports whether a scalar ALU instruction updates SCC. Moves,
// getreg, scalar multiplies, cselect, and scalar FP/convert ops do not write
// SCC, so they do not arm the SCC->branch wait (verified on gfx1151 silicon).
func writesSCC(inst *insts.Inst) bool {
	if inst == nil || inst.ExeUnit != insts.ExeUnitScalar || inst.ExeUnit == insts.ExeUnitSpecial {
		return false
	}
	name := inst.InstName
	switch inst.FormatType {
	case insts.SOPC:
		return true
	case insts.SOP2:
		if isHalfRateSALU(inst) || isSFPUInst(inst) {
			return false
		}
		switch name {
		case "s_cselect_b32", "s_cselect_b64",
			"s_bfm_b32", "s_bfm_b64",
			"s_pack_ll_b32_b16", "s_pack_lh_b32_b16", "s_pack_hh_b32_b16",
			"s_pack_hl_b32_b16":
			return false
		}
		return true
	case insts.SOPK:
		return strings.HasPrefix(name, "s_cmpk_") || name == "s_addk_i32"
	case insts.SOP1:
		if isSFPUInst(inst) {
			return false
		}
		switch name {
		case "s_mov_b32", "s_mov_b64", "s_cmov_b32", "s_cmov_b64",
			"s_getreg_b32", "s_getpc_b64", "s_setpc_b64", "s_swappc_b64", "s_rfe_b64",
			"s_bitset0_b32", "s_bitset0_b64", "s_bitset1_b32", "s_bitset1_b64",
			"s_brev_b32", "s_brev_b64", "s_bitreplicate_b64_b32",
			"s_sext_i32_i8", "s_sext_i32_i16":
			return false
		}
		return true
	default:
		return false
	}
}

// isHalfRateSALU reports whether inst executes at half rate (2 cycles/op issue,
// 3-cycle RAW latency) on RDNA 3.5 scalar integer multiply hardware (verified
// on gfx1151 silicon: s_mul_i32 and s_mul_hi_u32 measure 2.00 cy/op throughput
// and 3.00 cy RAW latency).
func isHalfRateSALU(inst *insts.Inst) bool {
	if inst == nil {
		return false
	}
	switch inst.InstName {
	case "s_mul_i32", "s_mul_hi_u32", "s_mul_hi_i32", "s_mulk_i32":
		return true
	}
	return false
}

// isSFPUInst reports whether inst executes on the RDNA 3.5 scalar FPU
// (WriteSFPU: 1.00 cy/op pipelined issue, 4.00 cy RAW latency; verified on
// gfx1151 silicon for s_mul_f32, s_cvt_f32_u32, and s_cvt_u32_f32).
func isSFPUInst(inst *insts.Inst) bool {
	if inst == nil {
		return false
	}
	switch inst.InstName {
	case "s_add_f32", "s_sub_f32", "s_min_f32", "s_max_f32", "s_mul_f32",
		"s_fmac_f32", "s_fmaak_f32", "s_fmamk_f32", "s_cvt_pk_rtz_f16_f32",
		"s_cvt_f32_i32", "s_cvt_f32_u32", "s_cvt_i32_f32", "s_cvt_u32_f32",
		"s_cvt_f16_f32", "s_cvt_f32_f16":
		return true
	}
	return false
}

// isScalarALU reports whether the instruction runs on the scalar ALU, which
// covers every instruction that writes SCC. Scalar memory instructions do not.
func isScalarALU(inst *insts.Inst) bool {
	if inst == nil || inst.Format == nil {
		return false
	}
	switch inst.FormatType {
	case insts.SOP1, insts.SOP2, insts.SOPK, insts.SOPC:
		return true
	default:
		return false
	}
}

// isSALUFIFOInst reports whether an instruction enters the RDNA 3.5 per-SIMD
// post-issue SALU FIFO. s_getreg_b32 drains prior work instead of queuing.
func isSALUFIFOInst(inst *insts.Inst) bool {
	return isScalarALU(inst) && inst.InstName != "s_getreg_b32"
}

// hazardOnlyFromSALU reports whether the scalar ALU instruction's scoreboard
// hazard is restricted to in-flight SALU SGPR/SCC writebacks that can forward
// inside the per-SIMD SALU FIFO.
//
//nolint:gocognit,gocyclo
func (s *Scoreboard) hazardOnlyFromSALU(inst *insts.Inst) bool {
	if !isSALUFIFOInst(inst) {
		return false
	}
	if (instReadsVCC(inst) || instWritesVCC(inst)) && s.VCCBusyUntil > 0 {
		return false
	}
	if instReadsEXEC(inst) && s.EXECBusyUntil > 0 {
		return false
	}
	foundSALU := false
	if instReadsSCC(inst) && s.SCCBusyUntil > 0 {
		if !s.SCCFromSALU {
			return false
		}
		foundSALU = true
	}
	for _, op := range []*insts.Operand{inst.Src0, inst.Src1, inst.Src2} {
		if op == nil || op.OperandType != insts.RegOperand || op.Register == nil {
			continue
		}
		reg := op.Register
		cnt := max(op.RegCount, 1)
		if reg.IsSReg() {
			base := reg.RegIndex()
			for i := 0; i < cnt && base+i < len(s.SGPRBusyUntil); i++ {
				if s.SGPRBusyUntil[base+i] > 0 {
					if !s.SGPRFromSALU[base+i] {
						return false
					}
					foundSALU = true
				}
			}
			continue
		}
		if reg.IsVReg() {
			return false
		}
		switch reg.RegType {
		case insts.SCC:
			if s.SCCBusyUntil > 0 {
				if !s.SCCFromSALU {
					return false
				}
				foundSALU = true
			}
		case insts.VCC, insts.VCCLO, insts.VCCHI:
			if s.VCCBusyUntil > 0 {
				return false
			}
		case insts.EXEC, insts.EXECLO, insts.EXECHI:
			if s.EXECBusyUntil > 0 {
				return false
			}
		}
	}
	return foundSALU
}

// maxSALUSourceBusy returns the maximum remaining cycles before any scalar
// source operand (SGPR or SCC) of inst becomes ready.
func (s *Scoreboard) maxSALUSourceBusy(inst *insts.Inst) int {
	if inst == nil {
		return 0
	}
	maxWait := 0
	if instReadsSCC(inst) && s.SCCBusyUntil > maxWait {
		maxWait = s.SCCBusyUntil
	}
	for _, op := range []*insts.Operand{inst.Src0, inst.Src1, inst.Src2} {
		if op == nil || op.OperandType != insts.RegOperand || op.Register == nil {
			continue
		}
		reg := op.Register
		cnt := max(op.RegCount, 1)
		if reg.IsSReg() {
			base := reg.RegIndex()
			for i := 0; i < cnt && base+i < len(s.SGPRBusyUntil); i++ {
				if s.SGPRBusyUntil[base+i] > maxWait {
					maxWait = s.SGPRBusyUntil[base+i]
				}
			}
		} else if reg.RegType == insts.SCC && s.SCCBusyUntil > maxWait {
			maxWait = s.SCCBusyUntil
		}
	}
	return maxWait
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
		switch {
		case isTrans32VALU(inst):
			return trans32ResultLatency
		case isQuarterRateVALU(inst):
			return valuDelayLatency + 3
		case isHalfRateVALU(inst):
			return valuDelayLatency + 1
		default:
			return valuDelayLatency
		}
	case insts.ExeUnitScalar:
		switch {
		case isSFPUInst(inst):
			return sfpuResultLatency
		case isHalfRateSALU(inst):
			return saluMulResultLatency
		default:
			return saluResultLatency
		}
	case insts.ExeUnitBranch:
		return 3
	default:
		return 0
	}
}

// isHalfRateVALU reports whether inst executes at half rate (2 passes/op,
// 6-cycle result latency) on the RDNA 3.5 main VALU pipe (gfx1151 Study 4A:
// v_lshlrev_b64 measures 2.01 cy/op throughput and 6.00 cy RAW/VALU_DEP_1;
// probe_isa_interlocks confirms 64-bit v_cmp_*_i64/u64/f64 at 2.00 cy/op).
func isHalfRateVALU(inst *insts.Inst) bool {
	if inst == nil {
		return false
	}
	name := inst.InstName
	switch name {
	case "v_lshlrev_b64", "v_lshrrev_b64", "v_ashrrev_i64",
		"v_add_f64", "v_min_f64", "v_max_f64":
		return true
	}
	if strings.HasPrefix(name, "v_cmp") &&
		(strings.Contains(name, "_i64") || strings.Contains(name, "_u64") ||
			strings.Contains(name, "_f64") || strings.Contains(name, "_b64")) {
		return true
	}
	return false
}

// isTrans32VALU reports whether inst executes on the RDNA 3.5 separate
// parallel 32-bit/16-bit transcendental pipe (TRANS32: 4 passes/op independent
// of the main VALU pipe, 10-cycle RAW and TRANS32_DEP_* latency; gfx1151 Study
// 4A op20..op33 and m11/m13/m14/m17).
func isTrans32VALU(inst *insts.Inst) bool {
	if inst == nil || strings.HasSuffix(inst.InstName, "_f64") {
		return false
	}
	for _, prefix := range []string{
		"v_exp_", "v_log_", "v_rcp_", "v_rsq_", "v_sqrt_", "v_sin_", "v_cos_",
	} {
		if strings.HasPrefix(inst.InstName, prefix) {
			return true
		}
	}
	return false
}

// isQuarterRateVALU reports whether inst executes on the RDNA 3.5 quarter-rate
// (4-pass, 8-lane) main VALU pipe: 32-bit integer multiplies and 64-bit FP
// mul/fma/trans. ATT traces (att-lu) and Study 4A (op18/op19/m12) confirm
// 4 passes/op blocking main-pipe VALU and 8-cycle result latency.
func isQuarterRateVALU(inst *insts.Inst) bool {
	if inst == nil {
		return false
	}
	switch inst.InstName {
	case "v_mul_lo_u32", "v_mul_hi_u32", "v_mul_hi_i32",
		"v_mad_u64_u32", "v_mad_i64_i32",
		"v_mul_f64", "v_fma_f64",
		"v_rcp_f64", "v_rsq_f64", "v_sqrt_f64":
		return true
	}
	return false
}

func instReadsSCC(inst *insts.Inst) bool {
	switch instructionName(inst) {
	case "s_cbranch_scc0", "s_cbranch_scc1", "s_cselect_b32", "s_cselect_b64",
		"s_addc_u32", "s_subb_u32":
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

// instReadsVCCOperand reports whether inst reads VCC implicitly or via an
// explicit source operand (e.g. v_add_co_ci_u32, v_cndmask_b32).
func instReadsVCCOperand(inst *insts.Inst) bool {
	if inst == nil {
		return false
	}
	if instReadsVCC(inst) {
		return true
	}
	for _, op := range []*insts.Operand{inst.Src0, inst.Src1, inst.Src2} {
		if op == nil || op.OperandType != insts.RegOperand || op.Register == nil {
			continue
		}
		switch op.Register.RegType {
		case insts.VCC, insts.VCCLO, insts.VCCHI:
			return true
		}
	}
	return false
}

// rdna35VALUVCCHazardWait returns the remaining Stage-1 VCC RAW (3 cy) or WAW
// (2 cy) wait cycles for a same-wave RDNA 3.5 VALU reading or writing VCC
// behind an in-flight VALU VCC writer (Study 4A op14/op15, 8x_co_vcc).
func rdna35VALUVCCHazardWait(wf *Wavefront, next *insts.Inst) int {
	if wf == nil || next == nil || next.ExeUnit != insts.ExeUnitVALU {
		return 0
	}
	sb := wf.scoreboard()
	if sb == nil {
		return 0
	}
	wait := 0
	if instReadsVCCOperand(next) {
		// Hardware sweeps (probe_sa_valu m3/m4/m6/m8/m9): a VALU reading VCC
		// (carry-in v_add_co_ci / v_sub_co_ci) drains SA_SDST (+8 cycles after
		// any SGPR-writing SALU) in addition to the 3-cycle VALU->VALU VCC
		// carry RAW bypass.
		if sb.SALUSMEMUntil > wait {
			wait = sb.SALUSMEMUntil
		}
		if sb.VCCFromVALU && sb.VCCBusyUntil > 0 {
			threshold := rdna35VCCBusyCycles - rdna35VALUVCCRAWCycles
			if d := sb.VCCBusyUntil - threshold; d > wait {
				wait = d
			}
		}
	}
	if instWritesVCC(next) && sb.VCCFromVALU && sb.VCCBusyUntil > 0 {
		threshold := rdna35VCCBusyCycles - rdna35VALUVCCWAWCycles
		if d := sb.VCCBusyUntil - threshold; d > wait {
			wait = d
		}
	}
	return wait
}

func isVCmpxInst(inst *insts.Inst) bool {
	return inst != nil && strings.HasPrefix(instructionName(inst), "v_cmpx_")
}

func isSaveExecInst(inst *insts.Inst) bool {
	return inst != nil && strings.Contains(instructionName(inst), "_saveexec_")
}

func instReadsEXEC(inst *insts.Inst) bool {
	name := instructionName(inst)
	if name == "s_cbranch_execz" || name == "s_cbranch_execnz" {
		return true
	}
	return isSaveExecInst(inst)
}

func instWritesEXEC(inst *insts.Inst) bool {
	if inst == nil {
		return false
	}

	if operandWritesEXEC(inst.Dst) || operandWritesEXEC(inst.SDst) {
		return true
	}

	return isSaveExecInst(inst) || isVCmpxInst(inst)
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

// VALUDependencyCycle returns the cycle at which the ordinary-VALU VGPR and
// VALU-produced SGPR sources of inst become available.
func (s *Scoreboard) VALUDependencyCycle(inst *insts.Inst, now uint64) uint64 {
	allReady, _ := s.VALUDependencyCycles(inst, now)
	return allReady
}

// VALUDependencyCycles returns both the overall VALU operand readiness cycle
// (including WMMA VGPR producers) and the non-WMMA readiness cycle (ordinary
// VALU/TRANS32 VGPR producers and VALU-produced scalar SGPR data sources).
// VOP3b carry-in Src2 (*_co_ci_*) uses the 0-cycle in-VALU carry forwarding
// path (launch-epilogue-valu Study 4A op16/op17) rather than the 5-cycle
// VALU->SGPR data path (attn-pipe-probe Study 2 s2_m04 v_readlane->v_xor).
func (s *Scoreboard) VALUDependencyCycles(
	inst *insts.Inst, now uint64,
) (allReady, nonWMMAReady uint64) {
	if inst == nil {
		return now, now
	}
	allReady, nonWMMAReady = now, now
	data := inst.Data
	if isFLATLoad(inst) {
		data = nil
	}
	isCarryIn := inst.FormatType == insts.VOP3b &&
		strings.Contains(inst.InstName, "_co_ci_")
	for _, op := range []*insts.Operand{
		inst.Src0, inst.Src1, inst.Src2,
		inst.VOPDSrc0X, inst.VOPDSrc1X, inst.VOPDSrc0Y, inst.VOPDSrc1Y,
		inst.Addr, data, inst.Data1, inst.Base, inst.Offset,
	} {
		skipSGPR := isCarryIn && op == inst.Src2
		opAll, opNonWMMA := s.operandVALUDependencyCycles(op, now, skipSGPR)
		allReady = max(allReady, opAll)
		nonWMMAReady = max(nonWMMAReady, opNonWMMA)
	}
	return allReady, nonWMMAReady
}

func (s *Scoreboard) operandVALUDependencyCycles(
	op *insts.Operand, now uint64, skipSGPR bool,
) (allReady, nonWMMAReady uint64) {
	if op == nil || op.OperandType != insts.RegOperand || op.Register == nil {
		return now, now
	}
	allReady, nonWMMAReady = now, now
	base := op.Register.RegIndex()
	count := max(op.RegCount, 1)
	if op.Register.IsVReg() {
		if op.Accumulator {
			base += s.AccumulatorOffset
		}
		for i := 0; i < count && base+i < len(s.VGPRBusyUntil); i++ {
			idx := base + i
			if s.VGPRBusyUntil[idx] <= 0 {
				continue
			}
			at := now + uint64(s.VGPRBusyUntil[idx])
			allReady = max(allReady, at)
			if !s.VGPRFromWMMA[idx] {
				nonWMMAReady = max(nonWMMAReady, at)
			}
		}
		return allReady, nonWMMAReady
	}
	if op.Register.IsSReg() && !skipSGPR {
		for i := 0; i < count && base+i < len(s.SGPRBusyUntil); i++ {
			if s.SGPRFromVALU[base+i] && s.SGPRBusyUntil[base+i] > 0 {
				at := now + uint64(s.SGPRBusyUntil[base+i])
				allReady = max(allReady, at)
				nonWMMAReady = max(nonWMMAReady, at)
			}
		}
	}
	return allReady, nonWMMAReady
}

// WMMADependencyCycle returns the cycle at which a WMMA's non-forwarded VGPR
// operands become available. When skipSrc2 is true, the tied accumulator Src2
// uses the in-pipe C-reuse forwarding path and is excluded.
func (s *Scoreboard) WMMADependencyCycle(
	inst *insts.Inst, now uint64, skipSrc2 bool,
) uint64 {
	if inst == nil {
		return now
	}
	ready := now
	ops := []*insts.Operand{inst.Src0, inst.Src1}
	if !skipSrc2 {
		ops = append(ops, inst.Src2)
	}
	for _, op := range ops {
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
			if s.VGPRBusyUntil[base+i] > 0 {
				at := now + uint64(s.VGPRBusyUntil[base+i])
				if at > ready {
					ready = at
				}
			}
		}
	}
	return ready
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
