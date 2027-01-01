package insts

import (
	"debug/elf"
	"fmt"
	"strings"
)

// InstPrinter formats instructions as strings with optional symbol resolution.
type InstPrinter struct {
	file *elf.File
}

// NewInstPrinter creates an InstPrinter with an optional ELF file for symbol resolution.
func NewInstPrinter(file *elf.File) *InstPrinter {
	return &InstPrinter{file: file}
}

// Print returns the disassembly string for an instruction.
//
//nolint:gocyclo
func (p *InstPrinter) Print(i *Inst) string {
	if i.DPPBankMask != 0 {
		return rowDPPString(i)
	}
	switch i.FormatType {
	case SOP2:
		return p.sop2String(i)
	case SMEM:
		return p.smemString(i)
	case VOP1:
		return p.vop1String(i)
	case VOP2:
		return p.vop2String(i)
	case MUBUF:
		return p.bufferString(i)
	case FLAT:
		return p.flatString(i)
	case SOPP:
		return p.soppString(i)
	case VOPC:
		return p.vopcString(i)
	case VOPD:
		return p.vopdString(i)
	case VOP3P:
		return p.vop3pString(i)
	case SOPC:
		return p.sopcString(i)
	case VOP3a:
		return p.vop3aString(i)
	case VOP3b:
		return p.vop3bString(i)
	case SOP1:
		return p.sop1String(i)
	case SOPK:
		return p.sopkString(i)
	case DS:
		return p.dsString(i)
	default:
		return i.InstName
	}
}

func (p *InstPrinter) sop2String(i *Inst) string {
	return i.InstName + " " +
		i.Dst.String() + ", " +
		i.Src0.String() + ", " +
		i.Src1.String()
}

func (p *InstPrinter) vop1String(i *Inst) string {
	if i.IsSdwa {
		return fmt.Sprintf("%s_sdwa %s, %s dst_sel:%s dst_unused:%s src0_sel:%s", i.InstName, i.Dst, i.Src0,
			sdwaSelectString(i.DstSel), sdwaUnusedString(i.DstUnused), sdwaSelectString(i.Src0Sel))
	}

	if i.InstName == "v_mov_b16_e32" {
		return fmt.Sprintf(
			"%s %s, %s",
			i.InstName,
			operandHalfString(i.Dst, i.OpSelHi != 0),
			operandHalfString(i.Src0, i.OpSel != 0),
		)
	}

	if i.InstName == "v_cvt_f16_f32" {
		return i.InstName + " " +
			operandHalfString(i.Dst, i.OpSelHi != 0) + ", " +
			i.Src0.String()
	}

	return i.InstName + " " +
		i.Dst.String() + ", " +
		i.Src0.String()
}

func (p *InstPrinter) flatString(i *Inst) string {
	var s string
	instName := i.InstName

	// SADDR is normalized for execution, so SEG determines the mnemonic.
	isGlobal := i.Segment == 2
	if isGlobal {
		instName = strings.Replace(instName, "flat_", "global_", 1)
	} else if i.Segment == 1 {
		instName = strings.Replace(instName, "flat_", "scratch_", 1)
	}

	if i.Opcode >= 16 && i.Opcode <= 23 {
		s = instName + " " + i.Dst.String() + ", " + i.Addr.String()
	} else if i.Opcode >= 24 && i.Opcode <= 31 {
		s = instName + " " + i.Addr.String() + ", " + i.Data.String()
	}
	if i.IsGlobalAtomic() {
		s = instName + " "
		if i.Dst != nil {
			s += i.Dst.String() + ", "
		}
		s += i.Addr.String() + ", " + i.Data.String()
	}
	if isGlobal && s != "" {
		if i.SAddr.IntValue == 0x7f || i.SAddr.IntValue == 124 {
			s += ", off"
		} else {
			index := int(i.SAddr.IntValue)
			s += ", " + NewSRegOperand(index, index, 2).String()
		}
	}
	if i.IsGlobalAtomic() && i.GlobalLevelCoherent {
		s += " sc0"
	}
	if i.SC1 {
		s += " sc1"
	}
	if i.NonTemporal {
		s += " nt"
	}
	return s
}

func (p *InstPrinter) smemString(i *Inst) string {
	if i.Opcode == 37 {
		return i.InstName + " " + i.Data.String()
	}
	s := fmt.Sprintf("%s %s, %s, %#x",
		i.InstName, i.Data.String(), i.Base.String(), uint16(i.Offset.IntValue))
	return s
}

func (p *InstPrinter) soppString(i *Inst) string {
	operandStr := ""
	if i.InstName == "s_waitcnt" || i.Opcode == 12 { // S_WAITCNT
		operandStr = p.waitcntOperandString(i)
	} else if isBranchSOPP(i) {
		// For branches, just print the immediate value
		// Symbol annotation is handled separately by BranchTargetAnnotation()
		operandStr = " " + i.SImm16.String()
	} else if i.InstName == "s_endpgm" || i.InstName == "s_barrier" ||
		i.Opcode == 1 || i.Opcode == 10 {
		// Does not print anything
	} else {
		operandStr = " " + i.SImm16.String()
	}
	s := i.InstName + operandStr
	return s
}

// BranchTargetAnnotation returns the symbol annotation for branch instructions.
// Returns empty string if not a branch or no symbol found.
func (p *InstPrinter) BranchTargetAnnotation(i *Inst) string {
	if i.FormatType != SOPP {
		return ""
	}

	if !isBranchSOPP(i) {
		return ""
	}

	if p.file == nil {
		return ""
	}

	imm := int16(uint16(i.SImm16.IntValue))
	target := i.PC + uint64(imm*4) + 4
	symbols, _ := p.file.Symbols()

	// First try exact symbol match
	for _, symbol := range symbols {
		if symbol.Value == target {
			return fmt.Sprintf("<%s>", symbol.Name)
		}
	}

	// Try to find containing symbol for relative offset
	for _, symbol := range symbols {
		if symbol.Size > 0 && target >= symbol.Value && target < symbol.Value+symbol.Size {
			offset := target - symbol.Value
			return fmt.Sprintf("<%s+0x%x>", symbol.Name, offset)
		}
	}

	return ""
}

func isBranchSOPP(i *Inst) bool {
	if i == nil || i.FormatType != SOPP {
		return false
	}

	switch i.InstName {
	case "s_branch", "s_cbranch_scc0", "s_cbranch_scc1",
		"s_cbranch_vccz", "s_cbranch_vccnz",
		"s_cbranch_execz", "s_cbranch_execnz":
		return true
	}

	return i.Opcode >= 2 && i.Opcode <= 9
}

func (p *InstPrinter) waitcntOperandString(i *Inst) string {
	operandStr := ""
	maxVM := 15
	if i.cdna3Wait {
		maxVM = 63
	}
	if i.VMCNT != maxVM {
		operandStr += fmt.Sprintf(" vmcnt(%d)", i.VMCNT)
	}

	if i.LKGMCNT != 15 && i.LKGMCNT != 63 {
		operandStr += fmt.Sprintf(" lgkmcnt(%d)", i.LKGMCNT)
	}
	return operandStr
}

func (p *InstPrinter) vop2String(i *Inst) string {
	s := fmt.Sprintf("%s %s", i.InstName, i.Dst.String())

	switch i.InstName {
	case "v_addc_u32_e32", "v_subb_u32_e32", "v_subbrev_u32":
		s += ", vcc"
	}

	s += fmt.Sprintf(", %s, %s", i.Src0.String(), i.Src1.String())

	switch i.InstName {
	case "v_cndmask_b32_e32", "v_addc_u32_e32", "v_subb_u32_e32":
		s += ", vcc"
	case "v_madak_f32", "v_madak_f16":
		s += ", " + i.Src2.String()
	}

	if i.IsSdwa {
		s = strings.ReplaceAll(s, "_e32", "_sdwa")
		s += p.sdwaVOP2String(i)
	}

	return s
}

func (p *InstPrinter) sdwaVOP2String(i *Inst) string {
	s := ""

	s += " dst_sel:"
	s += sdwaSelectString(i.DstSel)
	s += " dst_unused:"
	s += sdwaUnusedString(i.DstUnused)
	s += " src0_sel:"
	s += sdwaSelectString(i.Src0Sel)
	s += " src1_sel:"
	s += sdwaSelectString(i.Src1Sel)

	return s
}

func (p *InstPrinter) vopcString(i *Inst) string {
	if i.IsSdwa {
		return fmt.Sprintf("%s_sdwa %s, %s, %s src0_sel:%s src1_sel:DWORD",
			strings.TrimSuffix(i.InstName, "_e32"), i.Dst, i.Src0, i.Src1, sdwaSelectString(i.Src0Sel))
	}
	dst := "vcc"
	if strings.Contains(i.InstName, "cmpx") {
		dst = "exec"
	}

	return fmt.Sprintf("%s %s, %s, %s",
		i.InstName, dst, i.Src0.String(), i.Src1.String())
}

func (p *InstPrinter) vopdString(i *Inst) string {
	return p.vopdOpString(
		i.VOPDXInstName,
		i.VOPDDstX,
		i.VOPDSrc0X,
		i.VOPDSrc1X,
	) + " :: " + p.vopdOpString(
		i.VOPDYInstName,
		i.VOPDDstY,
		i.VOPDSrc0Y,
		i.VOPDSrc1Y,
	)
}

func (p *InstPrinter) vopdOpString(name string, dst, src0, src1 *Operand) string {
	if name == "v_dual_mov_b32" {
		return fmt.Sprintf("%s %s, %s", name, dst.String(), src0.String())
	}

	return fmt.Sprintf("%s %s, %s, %s",
		name,
		dst.String(),
		src0.String(),
		src1.String(),
	)
}

func (p *InstPrinter) sopcString(i *Inst) string {
	return fmt.Sprintf("%s %s, %s",
		i.InstName, i.Src0.String(), i.Src1.String())
}

func (p *InstPrinter) vop3aString(i *Inst) string {
	if i.InstName == "v_mov_b16_e64" {
		return p.vop3aMovB16String(i)
	}

	if i.InstName == "v_cvt_f16_f32" {
		return p.vop3aCvtF16F32String(i)
	}

	s := fmt.Sprintf("%s %s",
		i.InstName, i.Dst.String())

	s += ", " + p.vop3aInputOperandString(i.Src0,
		i.Src0Neg,
		i.Src0Abs)

	if i.Src1 == nil {
		return s
	}
	s += ", " + p.vop3aInputOperandString(i.Src1,
		i.Src1Neg,
		i.Src1Abs)

	if i.Opcode == 674 && i.OpSel&8 != 0 {
		s += " op_sel:[0,0,1]"
	}
	if i.Src2 == nil {
		return s
	}

	s += ", " + p.vop3aInputOperandString(i.Src2,
		i.Src2Neg,
		i.Src2Abs)
	if i.Opcode == 563 {
		s += fmt.Sprintf(", 0x%02x", i.TruthTable)
	}

	return s
}

func (p *InstPrinter) vop3aCvtF16F32String(i *Inst) string {
	return fmt.Sprintf(
		"%s %s, %s",
		i.InstName,
		operandHalfString(i.Dst, i.OpSelHi != 0),
		p.vop3aInputOperandString(i.Src0, i.Src0Neg, i.Src0Abs),
	)
}

func (p *InstPrinter) vop3aMovB16String(i *Inst) string {
	srcHi := i.OpSel != 0
	dstHi := i.OpSelHi != 0
	s := fmt.Sprintf(
		"%s %s, %s",
		i.InstName,
		operandHalfString(i.Dst, dstHi),
		operandHalfString(i.Src0, srcHi),
	)

	if srcHi || dstHi {
		s += fmt.Sprintf(" op_sel:[%d,%d]", boolToInt(srcHi), boolToInt(dstHi))
	}

	return s
}

func operandHalfString(operand *Operand, hi bool) string {
	if operand == nil {
		return ""
	}

	if operand.OperandType != RegOperand {
		return operand.String()
	}

	suffix := ".l"
	if hi {
		suffix = ".h"
	}

	return operand.String() + suffix
}

func boolToInt(v bool) int {
	if v {
		return 1
	}

	return 0
}

func (p *InstPrinter) vop3pString(i *Inst) string {
	return p.vop3aString(i)
}

func (p *InstPrinter) vop3aInputOperandString(operand *Operand, neg, abs bool) string {
	s := ""

	if neg {
		s += "-"
	}

	if abs {
		s += "|"
	}

	s += operand.String()

	if abs {
		s += "|"
	}

	return s
}

func (p *InstPrinter) vop3bString(i *Inst) string {
	s := i.InstName + " "

	if i.Dst != nil {
		s += i.Dst.String() + ", "
	}

	s += fmt.Sprintf("%s, %s, %s",
		i.SDst.String(),
		i.Src0.String(),
		i.Src1.String(),
	)

	if i.Opcode != 281 && i.Src2 != nil {
		s += ", " + i.Src2.String()
	}

	return s
}

func (p *InstPrinter) sop1String(i *Inst) string {
	if i.Dst == nil {
		return fmt.Sprintf("%s %s", i.InstName, i.Src0.String())
	}
	return fmt.Sprintf("%s %s, %s", i.InstName, i.Dst.String(), i.Src0.String())
}

func (p *InstPrinter) sopkString(i *Inst) string {
	if i.Opcode == 20 && i.Src0 != nil {
		return fmt.Sprintf("%s hwreg(HW_REG_MODE, 23, 1), %d", i.InstName, i.Src0.IntValue)
	}
	s := fmt.Sprintf("%s %s, 0x%x",
		i.InstName, i.Dst.String(), i.SImm16.IntValue)

	return s
}

func (p *InstPrinter) dsString(i *Inst) string {
	s := i.InstName + " "
	if i.Dst != nil {
		s += i.Dst.String() + ", "
	}

	s += i.Addr.String()

	if i.SRC0Width > 0 {
		s += ", " + i.Data.String()
	}

	if i.SRC1Width > 0 {
		s += ", " + i.Data1.String()
	}

	switch i.Opcode {
	case 0, 13, 21, 48, 54, 254, 255:
		if i.Offset0 > 0 {
			s += fmt.Sprintf(" offset:%d", i.Offset0)
		}
	default:
		if i.Offset0 > 0 {
			s += fmt.Sprintf(" offset0:%d", i.Offset0)
		}

		if i.Offset1 > 0 {
			s += fmt.Sprintf(" offset1:%d", i.Offset1)
		}
	}

	return s
}

func (p *InstPrinter) bufferString(i *Inst) string {
	if i.InstName == "buffer_gl0_inv" {
		return i.InstName
	}

	op, mode := i.Dst, "idxen"
	if i.Data != nil {
		op = i.Data
	}
	if i.BufferOffen {
		mode = "offen"
	}
	s := fmt.Sprintf("%s %s, %s, %s, %s %s", i.InstName, op, i.Addr, i.Base, i.Offset, mode)
	if i.BufferLDS {
		s = fmt.Sprintf("%s %s, %s, %s %s lds", i.InstName, i.Addr, i.Base, i.Offset, mode)
	}
	if i.Offset0 != 0 {
		s += fmt.Sprintf(" offset:%d", i.Offset0)
	}
	if i.GlobalLevelCoherent {
		s += " sc0"
	}
	if i.SC1 {
		s += " sc1"
	}
	if i.NonTemporal {
		s += " nt"
	}
	return s
}
