package insts

import (
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"log"
	"sort"
	"strings"
	"sync"

	"github.com/sarchlab/mgpusim/v5/amd/arch"
)

func extractBits(number uint32, lo uint8, hi uint8) uint32 {
	var mask uint64
	var extracted uint64
	mask = ((1 << (hi - lo + 1)) - 1) << lo
	extracted = (uint64(number) & mask) >> lo
	return uint32(extracted)
}

func extractBit(number uint32, bitPosition uint8) uint32 {
	return number >> bitPosition & 1
}

func (f *Format) retrieveOpcode(firstFourBytes uint32) Opcode {
	var opcode uint32
	opcode = extractBits(firstFourBytes, f.OpcodeLow, f.OpcodeHigh)
	return Opcode(opcode)
}

// Opcode is the opcode of a GCN3 Instruction
type Opcode uint16

type decodeTable struct {
	insts map[Opcode]*InstType
	cdna3 map[Opcode]*InstType
	cdna4 map[Opcode]*InstType
}

func newDecodeTable() *decodeTable {
	return &decodeTable{insts: make(map[Opcode]*InstType)}
}

// Disassembler is the unit that can decode .hsaco file
type Disassembler struct {
	ArchType arch.Type
	IsCDNA3  bool
	IsCDNA4  bool

	formatList []*Format

	// Maps from the format to table
	decodeTables      map[FormatType]*decodeTable
	strictDecodeTypes map[FormatType]struct{}
	nextInstID        int

	sharedMu sync.Mutex
	shared   map[sharedKey]*Inst
}

type sharedKey struct {
	archType     arch.Type
	cdna3, cdna4 bool
	encoding     string
	pc           uint64
}

// DecodeShared decodes one instruction as Decode does and sets its PC. It
// returns the same description to every caller that asks for the same encoding
// at the same PC, so callers must not change the description. Callers may run
// in parallel.
func (d *Disassembler) DecodeShared(encoding []byte, pc uint64) (*Inst, error) {
	d.sharedMu.Lock()
	defer d.sharedMu.Unlock()

	key := sharedKey{
		archType: d.ArchType,
		cdna3:    d.IsCDNA3,
		cdna4:    d.IsCDNA4,
		encoding: string(encoding),
		pc:       pc,
	}
	if inst, ok := d.shared[key]; ok {
		return inst, nil
	}
	inst, err := d.Decode(encoding)
	if err != nil {
		return nil, err
	}
	inst.PC = pc
	if d.shared == nil {
		d.shared = make(map[sharedKey]*Inst)
	}
	d.shared[key] = inst
	return inst, nil
}

func (d *Disassembler) addInstType(info *InstType) {
	if d.decodeTables[info.Format.FormatType] == nil {
		d.decodeTables[info.Format.FormatType] = newDecodeTable()
	}
	d.decodeTables[info.Format.FormatType].insts[info.Opcode] = info
	info.ID = d.nextInstID
	d.nextInstID++
}

// addCDNA3InstType registers the gfx942 interpretation of an opcode when it
// differs from the legacy instruction in the shared table.
func (d *Disassembler) addCDNA3InstType(info *InstType) {
	table := d.decodeTables[info.Format.FormatType]
	if table == nil {
		table = newDecodeTable()
		d.decodeTables[info.Format.FormatType] = table
	}
	if table.cdna3 == nil {
		table.cdna3 = make(map[Opcode]*InstType)
	}
	table.cdna3[info.Opcode] = info
	info.ID = d.nextInstID
	d.nextInstID++
}

// replaceDecodeTables replaces the tables of the given formats outright so
// unsupported opcodes fail closed instead of silently decoding through another
// architecture's numbering.
func (d *Disassembler) replaceDecodeTables(formatTypes ...FormatType) {
	if d.decodeTables == nil {
		d.decodeTables = make(map[FormatType]*decodeTable)
	}

	if d.strictDecodeTypes == nil {
		d.strictDecodeTypes = make(map[FormatType]struct{})
	}

	for _, formatType := range formatTypes {
		d.decodeTables[formatType] = newDecodeTable()
		d.strictDecodeTypes[formatType] = struct{}{}
	}
}

func (d *Disassembler) decodeFailsClosed(formatType FormatType) bool {
	_, ok := d.strictDecodeTypes[formatType]
	return ok
}

// NewDisassembler creates a new disassembler
func NewDisassembler() *Disassembler {
	d := new(Disassembler)

	d.nextInstID = 0

	d.initFormatList()
	d.SetArchitecture(arch.GCN3)

	return d
}

// SetArchitecture configures the disassembler for a target architecture.
func (d *Disassembler) SetArchitecture(archType arch.Type) {
	d.ArchType = archType
	d.IsCDNA3 = archType == arch.CDNA3
	d.IsCDNA4 = archType == arch.CDNA4
	d.nextInstID = 0
	d.strictDecodeTypes = nil
	d.decodeTables = nil
	d.initializeDecodeTable()
	d.decodeTables[VOP3a].cdna4 = map[Opcode]*InstType{
		563: {"v_bitop3_b16", 563, FormatTable[VOP3a], 0, ExeUnitVALU, 32, 32, 32, 32, 0},
		615: {"v_cvt_pk_f16_f32", 615, FormatTable[VOP3a], 0, ExeUnitVALU, 32, 32, 32, 0, 0},
	}
	if archType == arch.RDNA35 {
		d.initializeRDNA35DecodeTables()
	}
}

func (d *Disassembler) matchFormat(firstFourBytes uint32) (*Format, error) {
	if d.ArchType == arch.RDNA35 &&
		(firstFourBytes&0xFC000000) == 0xF4000000 {
		return FormatTable[SMEM], nil
	}

	if d.ArchType == arch.RDNA35 &&
		(firstFourBytes&0xFC000000) == 0xD4000000 {
		opcode := FormatTable[VOP3a].retrieveOpcode(firstFourBytes)
		if d.isVOP3bOpcode(opcode) {
			return FormatTable[VOP3b], nil
		}

		return FormatTable[VOP3a], nil
	}

	if d.ArchType == arch.RDNA35 &&
		(firstFourBytes&FormatTable[VOPD].Mask) == FormatTable[VOPD].Encoding {
		// RDNA3.5 uses the 0b110010 prefix for VOPD, which collides with the
		// legacy VINTRP table in this repo. Prefer the emitted gfx1151 VOPD
		// path.
		return FormatTable[VOPD], nil
	}

	for _, f := range d.formatList {
		if f.FormatType == VOP3b { // Skip VOP3b this time.
			continue
		}

		if (firstFourBytes^f.Encoding)&f.Mask == 0 {
			// Consider VOP3b
			if f.FormatType == VOP3a {
				opcode := f.retrieveOpcode(firstFourBytes)
				if d.isVOP3bOpcode(opcode) {
					return FormatTable[VOP3b], nil
				}
			}

			return f, nil
		}
	}

	bytesString := fmt.Sprintf("%04x", firstFourBytes)
	return nil, errors.New("cannot find the instruction format, first two " +
		"bytes are " + bytesString)
}

// IsCDNA reports whether the decoder uses the common gfx942/gfx950 encodings.
func (d *Disassembler) IsCDNA() bool { return d.IsCDNA3 || d.IsCDNA4 }

func (d *Disassembler) lookUp(
	format *Format,
	opcode Opcode,
) (*InstType, error) {
	if table := d.decodeTables[format.FormatType]; table != nil {
		if info := table.cdna4[opcode]; d.IsCDNA4 && info != nil {
			return info, nil
		}
		if info := table.cdna3[opcode]; d.IsCDNA() && info != nil {
			return info, nil
		}
		if info := table.insts[opcode]; info != nil {
			return info, nil
		}
	}

	if d.decodeFailsClosed(format.FormatType) {
		return nil, fmt.Errorf(
			"%s instruction format %s, opcode %d is not explicitly supported",
			strings.ToLower(d.ArchType.String()),
			format.FormatName,
			opcode,
		)
	}

	return nil, fmt.Errorf("instruction format %s, opcode %d not found",
		format.FormatName, opcode)
}

func (d *Disassembler) decodeSOP2(inst *Inst, buf []byte) error {
	bytes := binary.LittleEndian.Uint32(buf)

	src0Value := extractBits(bytes, 0, 7)
	inst.Src0, _ = d.getOperand(uint16(src0Value))
	if inst.Src0.OperandType == LiteralConstant {
		inst.ByteSize += 4
		if len(buf) < 8 {
			return errors.New("no enough bytes")
		}
		inst.Src0.LiteralConstant = BytesToUint32(buf[4:8])
	}

	src1Value := extractBits(bytes, 8, 15)
	inst.Src1, _ = d.getOperand(uint16(src1Value))
	if inst.Src1.OperandType == LiteralConstant {
		inst.ByteSize += 4
		if len(buf) < 8 {
			return errors.New("no enough bytes")
		}
		inst.Src1.LiteralConstant = BytesToUint32(buf[4:8])
	}

	sdstValue := extractBits(bytes, 16, 22)
	inst.Dst, _ = d.getOperand(uint16(sdstValue))

	if strings.Contains(inst.InstName, "64") {
		inst.Src0.RegCount = 2
		inst.Src1.RegCount = 2
		inst.Dst.RegCount = 2
	}
	return nil
}

func (d *Disassembler) decodeVOP1Src0(inst *Inst, src0Value uint32, buf []byte) error {
	if (inst.InstName == "v_mov_b16_e32" ||
		(d.ArchType == arch.RDNA35 &&
			(inst.InstName == "v_cvt_f32_f16" || inst.InstName == "v_exp_f16_e32"))) &&
		src0Value&(1<<8) != 0 {
		base := int(src0Value & 0x7f)
		inst.Src0 = NewVRegOperand(base+256, base, 0)
		inst.OpSel = int((src0Value >> 7) & 0x1)
		return nil
	}
	inst.Src0, _ = d.getOperand(uint16(src0Value))
	if inst.Src0.OperandType == LiteralConstant {
		inst.ByteSize += 4
		if len(buf) < 8 {
			return errors.New("no enough bytes")
		}
		inst.Src0.LiteralConstant = BytesToUint32(buf[4:8])
	}
	if inst.SRC0Width == 64 {
		inst.Src0.RegCount = 2
	}
	return nil
}

func (d *Disassembler) decodeVOP1(inst *Inst, buf []byte) error {
	bytes := binary.LittleEndian.Uint32(buf)

	src0Value := extractBits(bytes, 0, 8)
	if d.IsCDNA() && src0Value == 250 {
		return decodeRowDPP(inst, bytes, buf)
	}
	if d.IsCDNA() && src0Value == 249 && inst.Opcode == 8 {
		return decodeSDWAInt8(inst, bytes, buf)
	}
	if d.IsCDNA() && src0Value == 249 && (inst.Opcode == 10 || inst.Opcode == 11) {
		return decodeSDWAF16(inst, bytes, buf)
	}
	if err := d.decodeVOP1Src0(inst, src0Value, buf); err != nil {
		return err
	}

	dstValue := extractBits(bytes, 17, 24)
	switch {
	case inst.Opcode == 82 && d.IsCDNA(): // v_accvgpr_mov_b32
		if src0Value < 256 {
			return fmt.Errorf("expected accumulator source for v_accvgpr_mov_b32")
		}
		inst.Dst = NewVRegOperand(int(dstValue), int(dstValue), 1)
		inst.Src0.Accumulator, inst.Dst.Accumulator = true, true
	case inst.Opcode == 2 || inst.InstName == "v_readfirstlane_b32":
		inst.Dst, _ = d.getOperand(uint16(dstValue))
	case d.ArchType == arch.RDNA35 &&
		(inst.InstName == "v_cvt_f16_f32" || inst.InstName == "v_mov_b16_e32" ||
			inst.InstName == "v_exp_f16_e32"):
		// RDNA3.5 encodes the destination half selector in the top bit.
		base := int(dstValue & 0x7f)
		inst.Dst = NewVRegOperand(base+256, base, 0)
		inst.OpSelHi = int(dstValue >> 7)
	default:
		inst.Dst, _ = d.getOperand(uint16(dstValue + 256))
	}
	if inst.DSTWidth == 64 {
		inst.Dst.RegCount = 2
	}

	switch inst.Opcode {
	case 4: // v_cvt_f64_i32_e32
		inst.Dst.RegCount = 2
	case 15: // v_cvt_f32_f64_e32
		inst.Src0.RegCount = 2
	case 16: // v_cvt_f64_f32_e32
		inst.Dst.RegCount = 2
	}

	return nil
}

// An UnsupportedInstError reports an instruction that is complete and whose
// encoding is recognized, but that the decoder does not support. More bytes
// do not help: a caller that retries a failed decode when more of the code
// arrives must not retry this one.
type UnsupportedInstError struct {
	// ByteSize is the size of the rejected instruction.
	ByteSize int
	// Reason says what is not supported.
	Reason string
}

func (e *UnsupportedInstError) Error() string { return e.Reason }

// sdwaSource decodes a source of a GFX9 SDWA instruction from its 8-bit
// field and its scalar flag. Without the flag the field numbers a vector
// register. With it the field is an ISA operand code, of which this decodes
// the SGPRs (0 to 101) and the special registers VCC_LO (106), M0 (124) and
// EXEC_LO (126): the ones that the emulator and the timing model both read
// correctly as a 32-bit source. GFX9 allows more scalar-flagged sources:
// VCC_HI, EXEC_HI, the TTMP registers and the inline constants. Those are
// not supported here and are decode errors, as are the unassigned codes and
// the 32-bit literal.
func sdwaSource(field int, isScalar bool) (*Operand, error) {
	if !isScalar {
		return NewVRegOperand(field, field, 0), nil
	}

	switch {
	case field <= 101, field == 106, field == 124, field == 126:
		return getOperand(uint16(field))
	default:
		return nil, fmt.Errorf("unsupported SDWA scalar source %d", field)
	}
}

//nolint:gocyclo,funlen,gocognit
func (d *Disassembler) decodeVOP2(inst *Inst, buf []byte) error {
	bytes := binary.LittleEndian.Uint32(buf)

	operandBits := uint16(extractBits(bytes, 0, 8))
	if d.IsCDNA() && operandBits == 250 {
		return decodeRowDPP(inst, bytes, buf)
	}
	if operandBits == 249 {
		if len(buf) < 8 {
			return errors.New("no enough bytes")
		}
		inst.IsSdwa = true
		sdwaBytes := binary.LittleEndian.Uint32(buf[4:8])
		src0Bits := int(extractBits(sdwaBytes, 0, 7))
		inst.Src0 = NewVRegOperand(src0Bits, src0Bits, 0)

		dstSel := int(extractBits(sdwaBytes, 8, 10))
		dstUnused := int(extractBits(sdwaBytes, 11, 12))
		clamp := int(extractBits(sdwaBytes, 13, 13))
		src0Sel := int(extractBits(sdwaBytes, 16, 18))
		src0Sext := int(extractBits(sdwaBytes, 19, 19))
		src0Neg := int(extractBits(sdwaBytes, 20, 20))
		src0Abs := int(extractBits(sdwaBytes, 21, 21))
		src1Sel := int(extractBits(sdwaBytes, 24, 26))
		src1Sext := int(extractBits(sdwaBytes, 27, 27))
		src1Neg := int(extractBits(sdwaBytes, 28, 28))
		src1Abs := int(extractBits(sdwaBytes, 29, 29))

		switch dstSel {
		case 0:
			inst.DstSel = 0xff
		case 1:
			inst.DstSel = 0xff00
		case 2:
			inst.DstSel = 0xff0000
		case 3:
			inst.DstSel = 0xff000000
		case 4:
			inst.DstSel = 0xffff
		case 5:
			inst.DstSel = 0xFFFF0000
		case 6:
			inst.DstSel = 0xFFFFFFFF
		}

		switch dstUnused {
		case 0:
			inst.DstUnused = SDWAUnusedPad
		case 1:
			inst.DstUnused = SDWAUnusedSEXT
		case 2:
			inst.DstUnused = SDWAUnusedPreserve
		}

		switch clamp {
		case 0:
		case 1:
			log.Panicf("CLAMP is not implemented")
		}

		switch src0Sel {
		case 0:
			inst.Src0Sel = 0xff
		case 1:
			inst.Src0Sel = 0xff00
		case 2:
			inst.Src0Sel = 0xff0000
		case 3:
			inst.Src0Sel = 0xff000000
		case 4:
			inst.Src0Sel = 0xffff
		case 5:
			inst.Src0Sel = 0xFFFF0000
		case 6:
			inst.Src0Sel = 0xFFFFFFFF
		}

		if src0Sext != 0 || src1Sext != 0 {
			var supported bool
			switch inst.Opcode {
			case 19, 20, 21, 43: // v_and_b32, v_or_b32, v_xor_b32, v_lshrrev_b16
				supported = d.IsCDNA()
			}
			if !supported {
				return fmt.Errorf("SDWA source sign extension is unsupported for %s", inst.InstName)
			}
		}
		inst.Src0Sext = src0Sext != 0
		inst.Src1Sext = src1Sext != 0

		switch src0Neg {
		case 0:
		case 1:
			log.Panicf("SRC0_NEG when true is not implemented")
		}

		switch src0Abs {
		case 0:
		case 1:
			log.Panicf("SRC0_ABS is not implemented")
		}

		switch src1Sel {
		case 0:
			inst.Src1Sel = 0xff
		case 1:
			inst.Src1Sel = 0xff00
		case 2:
			inst.Src1Sel = 0xff0000
		case 3:
			inst.Src1Sel = 0xff000000
		case 4:
			inst.Src1Sel = 0xffff
		case 5:
			inst.Src1Sel = 0xFFFF0000
		case 6:
			inst.Src1Sel = 0xFFFFFFFF
		}

		switch src1Neg {
		case 0:
		case 1:
			log.Panicf("SRC1_NEG when true is not implemented")
		}

		switch src1Abs {
		case 0:
		case 1:
			log.Panicf("SRC1_ABS is not implemented")
		}

		inst.ByteSize += 4
	} else {
		inst.Src0, _ = d.getOperand(operandBits)
	}

	if inst.Src0.OperandType == LiteralConstant {
		inst.ByteSize += 4
		if len(buf) < 8 {
			return errors.New("no enough bytes")
		}
		inst.Src0.LiteralConstant = BytesToUint32(buf[4:8])
	}

	bits := int(extractBits(bytes, 9, 16))
	if inst.IsSdwa {
		// In the GFX9 SDWA word, bit 31 tells whether VSRC1 is an SGPR (1)
		// or a VGPR (0), and bit 23 tells the same for SRC0. Both bits are
		// reserved, and zero, in the GFX8 SDWA word, whose sources are
		// always VGPRs.
		sdwaBytes := binary.LittleEndian.Uint32(buf[4:8])
		src1IsSgpr := extractBits(sdwaBytes, 31, 31) != 0
		src0IsSgpr := extractBits(sdwaBytes, 23, 23) != 0

		// The whole instruction is here, so a source that is not supported
		// is final.
		var err error
		if inst.Src1, err = sdwaSource(bits, src1IsSgpr); err != nil {
			return &UnsupportedInstError{ByteSize: inst.ByteSize, Reason: err.Error()}
		}

		src0Bits := int(extractBits(sdwaBytes, 0, 7))
		if inst.Src0, err = sdwaSource(src0Bits, src0IsSgpr); err != nil {
			return &UnsupportedInstError{ByteSize: inst.ByteSize, Reason: err.Error()}
		}
	} else {
		inst.Src1 = NewVRegOperand(bits, bits, 0)
	}

	bits = int(extractBits(bytes, 17, 24))
	inst.Dst = NewVRegOperand(bits, bits, 0)
	if inst.DSTWidth == 64 {
		inst.Dst.RegCount = 2
	}
	if inst.SRC0Width == 64 {
		inst.Src0.RegCount = 2
	}
	if inst.SRC1Width == 64 {
		inst.Src1.RegCount = 2
	}

	switch inst.Opcode {
	case 4, 22, 59: // CDNA3 FMAC/MAC reuses the destination as the accumulator.
		if d.IsCDNA() {
			inst.Src2 = inst.Dst
		}
	}

	switch inst.InstName {
	case "v_madmk_f32", "v_madmk_f16", "v_fmamk_f32", "v_fmamk_f16":
		// D = S0 * K + S1
		inst.Imm = true
		inst.ByteSize += 4
		inst.Src2 = &Operand{OperandType: LiteralConstant}
		if len(buf) < 8 {
			return errors.New("no enough bytes")
		}

		inst.Src2.LiteralConstant = BytesToUint32(buf[4:8])
	case "v_madak_f32", "v_madak_f16", "v_fmaak_f32", "v_fmaak_f16":
		// D = S0 * S1 + K
		inst.Imm = true
		inst.ByteSize += 4
		inst.Src2 = &Operand{OperandType: LiteralConstant}
		if len(buf) < 8 {
			return errors.New("no enough bytes")
		}

		inst.Src2.LiteralConstant = BytesToUint32(buf[4:8])
	}

	return nil
}

//nolint:funlen,gocognit,gocyclo
func (d *Disassembler) decodeFLAT(inst *Inst, buf []byte) error {
	bytesLo := binary.LittleEndian.Uint32(buf)
	bytesHi := binary.LittleEndian.Uint32(buf[4:])

	if d.ArchType == arch.RDNA35 {
		// RDNA3.5 ISA section 15.9.1: DLC=[13], GLC=[14], SLC=[15], SEG=[17:16].
		inst.Segment = extractBits(bytesLo, 16, 17)
		if extractBits(bytesLo, 15, 15) != 0 {
			inst.SystemLevelCoherent = true
		}
		if extractBits(bytesLo, 14, 14) != 0 {
			inst.GlobalLevelCoherent = true
		}
		if extractBits(bytesLo, 13, 13) != 0 {
			inst.DeviceLevelCoherent = true
		}
	} else {
		if d.IsCDNA() {
			inst.Segment = extractBits(bytesLo, 14, 15)
			inst.SC1 = bytesLo&(1<<25) != 0
		}
	}
	// CDNA3 SEG=0 is FLAT, SEG=1 is SCRATCH, and SEG=2 is GLOBAL; the same
	// numbering applies to RDNA3.5. FLAT has a 12-bit unsigned offset and
	// ignores SADDR. GLOBAL/SCRATCH have a 13-bit signed offset.
	flatSegment := (d.IsCDNA() || d.ArchType == arch.RDNA35) && inst.Segment == 0
	rawOffset := extractBits(bytesLo, 0, 12)
	if flatSegment {
		inst.Offset0 = rawOffset & 0xfff
	} else if rawOffset&(1<<12) != 0 {
		inst.Offset0 = rawOffset | 0xFFFFE000 // sign extend to 32-bit
	} else {
		inst.Offset0 = rawOffset
	}

	acc := false
	if d.ArchType != arch.RDNA35 {
		policyBit := extractBits(bytesLo, 17, 17) != 0
		inst.NonTemporal = d.IsCDNA() && policyBit
		inst.SystemLevelCoherent = !d.IsCDNA() && policyBit
		inst.GlobalLevelCoherent = bytesLo&(1<<16) != 0
		acc = d.IsCDNA() && bytesHi&(1<<23) != 0
		inst.TextureFailEnable = !d.IsCDNA() && bytesHi&(1<<23) != 0
	}
	if acc && (inst.Segment != 2 || inst.Opcode != 23 || bytesHi>>24 > 252) {
		return fmt.Errorf("unsupported FLAT accumulator form %#x/%#x", bytesLo, bytesHi)
	}
	if d.ArchType == arch.RDNA35 && inst.Segment == 1 {
		// SVE, bit 55 of the instruction.
		inst.ScratchVGPREnabled = extractBits(bytesHi, 23, 23) != 0
	}

	bits := int(extractBits(bytesHi, 0, 7))
	// Decode SADDR (bits 16:22 of second dword)
	// 0x7F = OFF (flat/global addressing with VGPR pair), otherwise scalar GPR pair
	saddrBits := int(extractBits(bytesHi, 16, 22))
	if flatSegment {
		// Normalize the unused field to OFF for both the timing coalescer
		// and the functional ALU. In particular, legacy FLAT encodes zero
		// here; interpreting that as s[0:1] corrupts device-copy addresses.
		if d.ArchType == arch.RDNA35 {
			saddrBits = 124
		} else {
			saddrBits = 0x7f
		}
	}
	inst.SAddr = NewIntOperand(0, int64(saddrBits))

	// SAddr handling is architecture-dependent:
	// - RDNA3.5: SAddr=124 (NULL) means OFF mode for GLOBAL_* instructions.
	// - CDNA3 GLOBAL: SAddr=0x7F means OFF mode, any other value (including 0
	//   for s[0:1]) is a valid scalar base register.
	// - GCN3: SAddr=0x7F or SAddr=0 means OFF mode (VGPR pair as 64-bit address).
	// SCRATCH still follows the legacy path; its addressing is not implemented.
	switch {
	case d.ArchType == arch.RDNA35:
		if saddrBits != 124 {
			inst.Addr = NewVRegOperand(bits, bits, 1)
		} else {
			inst.Addr = NewVRegOperand(bits, bits, 2)
		}
	case saddrBits != 0x7f && (d.IsCDNA() || saddrBits != 0):
		inst.Addr = NewVRegOperand(bits, bits, 1)
	default:
		inst.Addr = NewVRegOperand(bits, bits, 2)
	}

	bits = int(extractBits(bytesHi, 24, 31))
	inst.Dst = NewVRegOperand(bits, bits, 0)
	inst.Dst.Accumulator = acc
	bits = int(extractBits(bytesHi, 8, 15))
	inst.Data = NewVRegOperand(bits, bits, 0)

	if d.ArchType == arch.RDNA35 && inst.Segment != 0 {
		// GLOBAL/SCRATCH use their own opcode numbering on RDNA3.5.
		switch inst.Opcode {
		case 21, 27:
			inst.Data.RegCount = 2
			inst.Dst.RegCount = 2
		case 22, 28:
			inst.Data.RegCount = 3
			inst.Dst.RegCount = 3
		case 23, 29:
			inst.Data.RegCount = 4
			inst.Dst.RegCount = 4
		}
		return nil
	}

	return setFlatOperands(inst)
}

func setFlatOperands(inst *Inst) error {
	switch inst.Opcode {
	case 65, 66, 69, 77:
		if inst.Opcode == 65 {
			// AMD MI300 ISA §12.15: DATA[31:0] is the new value, DATA[63:32] the comparison.
			inst.Data.RegCount = 2
		}
		if inst.Segment != 2 {
			return fmt.Errorf("unsupported atomic segment %d", inst.Segment)
		}
		if !inst.GlobalLevelCoherent {
			inst.Dst = nil
		}
	case 21, 29, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93:
		inst.Data.RegCount = 2
		inst.Dst.RegCount = 2
	case 22, 30:
		inst.Data.RegCount = 3
		inst.Dst.RegCount = 3
	case 23, 31:
		inst.Data.RegCount = 4
		inst.Dst.RegCount = 4
	}
	return nil
}

//nolint:gocyclo,funlen
func (d *Disassembler) decodeSMEM(inst *Inst, buf []byte) error {
	bytesLo := binary.LittleEndian.Uint32(buf)
	bytesHi := binary.LittleEndian.Uint32(buf[4:])

	if d.ArchType == arch.RDNA35 {
		if extractBits(bytesLo, 14, 14) != 0 {
			inst.GlobalLevelCoherent = true
		}

		sbaseValue := extractBits(bytesLo, 0, 5)
		bits := int(sbaseValue << 1)
		inst.Base = NewSRegOperand(bits, bits, 2)

		sdataValue := extractBits(bytesLo, 6, 12)
		inst.Data, _ = d.getOperand(uint16(sdataValue))
		if inst.Data.OperandType == LiteralConstant {
			inst.ByteSize += 4
			if len(buf) < 8 {
				return errors.New("no enough bytes")
			}
			inst.Data.LiteralConstant = BytesToUint32(buf[4:8])
		}

		switch inst.Opcode {
		case 0, 8:
			inst.Data.RegCount = 1
		case 1, 9:
			inst.Data.RegCount = 2
		case 2, 10:
			inst.Data.RegCount = 4
		case 3, 11:
			inst.Data.RegCount = 8
		case 4, 12:
			inst.Data.RegCount = 16
		}

		offset := int64(extractBits(bytesHi, 0, 20))
		if offset&(1<<20) != 0 {
			offset -= 1 << 21
		}

		soffsetValue := extractBits(bytesHi, 25, 31)
		switch {
		case soffsetValue == 124:
			inst.Offset = NewIntOperand(0, offset)
		case offset == 0:
			inst.Offset = NewSRegOperand(int(soffsetValue), int(soffsetValue), 1)
		default:
			return fmt.Errorf(
				"unsupported RDNA35 SMEM soffset %d with immediate %d",
				soffsetValue,
				offset,
			)
		}

		return nil
	}

	if extractBits(bytesLo, 16, 16) != 0 {
		inst.GlobalLevelCoherent = true
	}

	if extractBits(bytesLo, 17, 17) != 0 {
		inst.Imm = true
	}

	sbaseValue := extractBits(bytesLo, 0, 5)
	bits := int(sbaseValue << 1)
	inst.Base = NewSRegOperand(bits, bits, 2)

	sdataValue := extractBits(bytesLo, 6, 12)
	inst.Data, _ = d.getOperand(uint16(sdataValue))
	if inst.Data.OperandType == LiteralConstant {
		inst.ByteSize += 4
		if len(buf) < 8 {
			return errors.New("no enough bytes")
		}
		inst.Data.LiteralConstant = BytesToUint32(buf[4:8])
	}

	switch inst.Opcode {
	case 0, 16, 140:
		inst.Data.RegCount = 1
	case 37: // S_MEMREALTIME has a 64-bit destination and no memory operands.
		inst.Data.RegCount = 2
		inst.Base = nil
		return nil
	case 1, 9, 17, 25:
		inst.Data.RegCount = 2
	case 2, 10, 18, 26:
		inst.Data.RegCount = 4
	case 3, 11, 19, 27:
		inst.Data.RegCount = 8
	case 4, 12, 20, 28:
		inst.Data.RegCount = 16
	}

	if inst.Imm {
		bits64 := int64(extractBits(bytesHi, 0, 19))
		inst.Offset = NewIntOperand(0, bits64)
	} else {
		bits := int(extractBits(bytesHi, 0, 19))
		inst.Offset = NewSRegOperand(bits, bits, 1)
	}
	return nil
}

func (d *Disassembler) decodeSOPP(inst *Inst, buf []byte) error {
	bytes := binary.LittleEndian.Uint32(buf)

	inst.SImm16 = NewIntOperand(0, int64(extractBits(bytes, 0, 15)))

	if inst.InstName == "s_waitcnt" || inst.Opcode == 12 { // WAIT_CNT
		waitcnt := uint32(inst.SImm16.IntValue)
		if d.ArchType == arch.RDNA35 {
			inst.VMCNT = int(extractBits(waitcnt, 10, 15))
			inst.LKGMCNT = int(extractBits(waitcnt, 4, 9))
			inst.cdna3Wait = true
		} else {
			inst.VMCNT = int(extractBits(waitcnt, 0, 3))
			if d.IsCDNA() {
				// MI300 ISA, S_WAITCNT: SIMM16[15:14] holds VM_CNT[5:4].
				inst.VMCNT |= int(extractBits(waitcnt, 14, 15)) << 4
				inst.LKGMCNT = int(extractBits(waitcnt, 8, 11))
				inst.cdna3Wait = true
			} else {
				inst.LKGMCNT = int(extractBits(waitcnt, 8, 12))
			}
		}
	} else if inst.InstName == "s_waitcnt_depctr" {
		depctr := uint32(inst.SImm16.IntValue)
		inst.DepCtrSaSdst = int(extractBits(depctr, 0, 0))
		inst.DepCtrVaVcc = int(extractBits(depctr, 1, 1))
		inst.DepCtrVmVsrc = int(extractBits(depctr, 2, 4))
		inst.DepCtrHoldCnt = int(extractBits(depctr, 7, 7))
		inst.DepCtrVaSsrc = int(extractBits(depctr, 8, 8))
		inst.DepCtrVaSdst = int(extractBits(depctr, 9, 11))
		inst.DepCtrVaVdst = int(extractBits(depctr, 12, 15))
	}

	return nil
}

// CDNA3 unsigned equality with a byte selected from src0, a full
// vector src1 and an explicit SGPR pair destination.
func decodeSDWACompare(inst *Inst, buf []byte) error {
	if len(buf) < 8 {
		return errors.New("incomplete VOPC SDWA")
	}
	lo, hi := binary.LittleEndian.Uint32(buf), binary.LittleEndian.Uint32(buf[4:])
	dst := int(hi >> 8 & 127)
	switch inst.Opcode {
	case 0xaa, 0xad, 0xca, 0xcd:
	default:
		return fmt.Errorf("unsupported VOPC SDWA opcode %#x", inst.Opcode)
	}
	if hi&0xfffc8000 != 0x06008000 || dst > 100 || dst%2 != 0 {
		return fmt.Errorf("unsupported VOPC SDWA modifiers %#x", hi)
	}
	a, b := int(hi&255), int(lo>>9&255)
	inst.IsSdwa = true
	inst.ByteSize = 8
	inst.Dst = NewSRegOperand(dst, dst, 2)
	inst.Src0 = NewVRegOperand(a, a, 1)
	inst.Src1 = NewVRegOperand(b, b, 1)
	inst.Src0Sel = SDWASelectByte0 << ((hi >> 16 & 3) * 8)
	inst.Src1Sel = SDWASelectDWord
	return nil
}

// decodeMUBUF handles the only buffer instruction the RDNA3.5 kernels emit:
// the cache invalidate directive, which carries no operands.
func (d *Disassembler) decodeMUBUF(inst *Inst, buf []byte) error {
	if len(buf) < 8 {
		return errors.New("no enough bytes")
	}

	if inst.InstName == "buffer_gl0_inv" {
		return nil
	}

	return fmt.Errorf("mubuf instruction %s is not implemented", inst.InstName)
}

func (d *Disassembler) decodeVOPC(inst *Inst, buf []byte) error {
	if d.IsCDNA() && binary.LittleEndian.Uint32(buf)&511 == 249 {
		return decodeSDWACompare(inst, buf)
	}
	bytes := binary.LittleEndian.Uint32(buf)
	inst.Src0, _ = d.getOperand(uint16(extractBits(bytes, 0, 8)))
	if inst.Src0.OperandType == LiteralConstant {
		inst.ByteSize += 4
		if len(buf) < 8 {
			return errors.New("no enough bytes")
		}
		inst.Src0.LiteralConstant = BytesToUint32(buf[4:8])
	}

	bits := int(extractBits(bytes, 9, 16))
	inst.Src1 = NewVRegOperand(bits, bits, 0)
	if d.IsCDNA() {
		if inst.SRC0Width == 64 && inst.Src0.OperandType == RegOperand {
			inst.Src0.RegCount = 2
		}
		if inst.SRC1Width == 64 {
			inst.Src1.RegCount = 2
		}
	}
	return nil
}

func (d *Disassembler) decodeSOPC(inst *Inst, buf []byte) error {
	bytes := binary.LittleEndian.Uint32(buf)
	inst.Src0, _ = d.getOperand(uint16(extractBits(bytes, 0, 7)))
	if inst.SRC0Width == 64 && inst.Src0.OperandType == RegOperand {
		inst.Src0.RegCount = 2
	}
	if inst.Src0.OperandType == LiteralConstant {
		inst.ByteSize += 4
		if len(buf) < 8 {
			return errors.New("no enough bytes")
		}
		inst.Src0.LiteralConstant = BytesToUint32(buf[4:8])
	}

	inst.Src1, _ = d.getOperand(uint16(extractBits(bytes, 8, 15)))
	if inst.SRC1Width == 64 && inst.Src1.OperandType == RegOperand {
		inst.Src1.RegCount = 2
	}
	if inst.Src1.OperandType == LiteralConstant {
		inst.ByteSize += 4
		if len(buf) < 8 {
			return errors.New("no enough bytes")
		}
		inst.Src1.LiteralConstant = BytesToUint32(buf[4:8])
	}
	return nil
}

func (d *Disassembler) isVOP3bOpcode(opcode Opcode) bool {
	// RDNA3.5 shares the 0xD4/0xD5 prefix between the plain VOP3 encoding,
	// whose extended opcode space reuses the VOP1/VOP2 numbers above 256, and
	// the VOP3SD encoding, which owns only its own opcodes.
	if d.ArchType == arch.RDNA35 {
		switch opcode {
		case 288, 289, 290, 764, 765, 766, 767, 768, 769, 770:
			return true
		}

		return false
	}

	switch opcode {
	case 281, 282, 283, 284, 285, 286, 288, 480, 481, 766, 768, 769:
		return true
	}

	return false
}

func (d *Disassembler) decodeVOP3b(inst *Inst, buf []byte) error {
	bytesLo := binary.LittleEndian.Uint32(buf)
	bytesHi := binary.LittleEndian.Uint32(buf[4:])

	if inst.Opcode > 255 {
		dstBits := int(extractBits(bytesLo, 0, 7))
		inst.Dst = NewVRegOperand(dstBits, dstBits, 1)
		if inst.DSTWidth == 64 {
			inst.Dst.RegCount = 2
		}
	}

	inst.SDst, _ = d.getOperand(uint16(extractBits(bytesLo, 8, 14)))
	if inst.SDSTWidth == 64 {
		inst.SDst.RegCount = 2
	}

	if extractBits(bytesLo, 15, 15) != 0 {
		inst.Clamp = true
	}

	inst.Src0, _ = d.getOperand(uint16(extractBits(bytesHi, 0, 8)))
	if inst.SRC0Width == 64 {
		inst.Src0.RegCount = 2
	}

	inst.Src1, _ = d.getOperand(uint16(extractBits(bytesHi, 9, 17)))
	if inst.SRC1Width == 64 {
		inst.Src1.RegCount = 2
	}

	if inst.Opcode > 255 && inst.SRC2Width > 0 {
		inst.Src2, _ = d.getOperand(uint16(extractBits(bytesHi, 18, 26)))
		if inst.SRC2Width == 64 {
			inst.Src2.RegCount = 2
		}
	}

	inst.Omod = int(extractBits(bytesHi, 27, 28))
	inst.Neg = int(extractBits(bytesHi, 29, 31))
	if err := d.decodeVOP3LiteralConstant(inst, buf); err != nil {
		return err
	}

	return nil
}

//nolint:funlen
func (d *Disassembler) decodeVOP3a(inst *Inst, buf []byte) error {
	bytesLo := binary.LittleEndian.Uint32(buf)
	bytesHi := binary.LittleEndian.Uint32(buf[4:])

	switch inst.Opcode {
	case 964, 965, 972, 973, 984, 985, 992, 993, 1006, 1011, 1015:
		return decodeMatrix(inst, bytesLo, bytesHi)
	case 503: // Unmodified, low-half v_max3_f16.
		if bytesLo&0xff00 != 0 || bytesHi>>27 != 0 {
			return fmt.Errorf("unsupported v_max3_f16 modifiers")
		}
	}
	bits := int(extractBits(bytesLo, 0, 7))
	if inst.Opcode <= 255 || inst.Opcode == 649 || inst.InstName == "v_readlane_b32" {
		inst.Dst, _ = d.getOperand(uint16(bits))
	} else {
		inst.Dst = NewVRegOperand(bits, bits, 0)
	}
	if inst.DSTWidth == 64 {
		inst.Dst.RegCount = 2
	}

	inst.Abs = int(extractBits(bytesLo, 8, 10))
	if inst.Opcode != 563 {
		d.parseAbs(inst, inst.Abs)
	}

	if extractBits(bytesLo, 15, 15) != 0 {
		inst.Clamp = true
	}

	inst.Src0, _ = d.getOperand(uint16(extractBits(bytesHi, 0, 8)))
	if inst.SRC0Width == 64 {
		inst.Src0.RegCount = 2
	}
	if inst.SRC1Width != 0 {
		inst.Src1, _ = d.getOperand(uint16(extractBits(bytesHi, 9, 17)))
		if inst.SRC1Width == 64 {
			inst.Src1.RegCount = 2
		}
	}

	if inst.SRC2Width != 0 {
		inst.Src2, _ = d.getOperand(uint16(extractBits(bytesHi, 18, 26)))
		if inst.SRC2Width == 64 {
			inst.Src2.RegCount = 2
		}
	}

	inst.Omod = int(extractBits(bytesHi, 27, 28))
	inst.Neg = int(extractBits(bytesHi, 29, 31))
	if inst.Opcode == 563 {
		// V_BITOP3 uses the modifier fields as a ternary truth table.
		inst.TruthTable = uint8(inst.Omod<<6 | inst.Abs<<3 | inst.Neg)
		inst.Omod, inst.Abs, inst.Neg = 0, 0, 0
	} else {
		d.parseNeg(inst, inst.Neg)
	}

	decodeOpSel(inst, bytesLo, bytesHi)
	if err := d.decodeVOP3LiteralConstant(inst, buf); err != nil {
		return err
	}
	return nil
}

func decodeOpSel(inst *Inst, bytesLo, bytesHi uint32) {
	// VOP3P reuses the output-modifier bits as high input selectors.
	switch inst.Opcode {
	case 491, 563, 674: // V_CVT_PK_FP8_F32 selects the destination half with OP_SEL[3].
		inst.OpSel = int(extractBits(bytesLo, 11, 14))
	case 910, 928, 929, 930, 944:
		inst.OpSel = int(extractBits(bytesLo, 11, 13))
		inst.OpSelHi = int(extractBits(bytesHi, 27, 28)) |
			(int(extractBits(bytesLo, 14, 14)) << 2)
	case 911, 945, 946, 947:
		inst.OpSel = int(extractBits(bytesLo, 11, 12))
		inst.OpSelHi = int(extractBits(bytesHi, 27, 28))
	}
	// RDNA3.5 encodes the 16-bit selection fields of the b16 moves and
	// conversions in the high bit of each operand field.
	switch inst.InstName {
	case "v_mov_b16_e64", "v_cvt_f16_f32", "v_cvt_f32_f16_e64", "v_exp_f16_e64":
		inst.OpSel = int(extractBits(bytesLo, 11, 11))
		inst.OpSelHi = int(extractBits(bytesLo, 14, 14))
	case "v_permlane16_b32", "v_permlanex16_b32":
		// OPSEL[0] = FI (Fetch Inactive), OPSEL[1] = BOUND_CTRL.
		inst.OpSel = int(extractBits(bytesLo, 11, 14))
	}
}

// decodeVOP3P decodes the RDNA3.5 packed three-input format. Its input
// selectors reuse the fields that VOP3a uses for output modifiers.
func (d *Disassembler) decodeVOP3P(inst *Inst, buf []byte) error {
	if len(buf) < 8 {
		return errors.New("no enough bytes")
	}

	bytesLo := binary.LittleEndian.Uint32(buf)
	bytesHi := binary.LittleEndian.Uint32(buf[4:])

	dstBits := int(extractBits(bytesLo, 0, 7))
	inst.Dst = NewVRegOperand(dstBits, dstBits, 1)
	d.setRegCountFromWidth(inst.Dst, inst.DSTWidth)

	if extractBits(bytesLo, 15, 15) != 0 {
		inst.Clamp = true
	}

	inst.OpSel = int(extractBits(bytesLo, 11, 13))
	inst.OpSelHi = int(extractBits(bytesHi, 27, 28)) |
		(int(extractBits(bytesLo, 14, 14)) << 2)
	inst.Neg = int(extractBits(bytesHi, 29, 31))
	d.parseNeg(inst, inst.Neg)

	if inst.Opcode >= 32 && inst.Opcode <= 34 {
		// The VOP3P NEG_HI field acts as ABS for the mixed-precision FMA
		// instructions.
		inst.Abs = int(extractBits(bytesLo, 8, 10))
		d.parseAbs(inst, inst.Abs)
	}

	inst.Src0, _ = d.getOperand(uint16(extractBits(bytesHi, 0, 8)))
	d.setRegCountFromWidth(inst.Src0, inst.SRC0Width)

	inst.Src1, _ = d.getOperand(uint16(extractBits(bytesHi, 9, 17)))
	d.setRegCountFromWidth(inst.Src1, inst.SRC1Width)

	if inst.SRC2Width != 0 {
		inst.Src2, _ = d.getOperand(uint16(extractBits(bytesHi, 18, 26)))
		d.setRegCountFromWidth(inst.Src2, inst.SRC2Width)
	}

	if err := d.decodeVOP3LiteralConstant(inst, buf); err != nil {
		return err
	}

	return nil
}

func (d *Disassembler) decodeVOP3LiteralConstant(inst *Inst, buf []byte) error {
	if !operandIsLiteral(inst.Src0) &&
		!operandIsLiteral(inst.Src1) &&
		!operandIsLiteral(inst.Src2) {
		return nil
	}

	if len(buf) < 12 {
		return errors.New("no enough bytes")
	}

	inst.ByteSize += 4
	literal := BytesToUint32(buf[8:12])
	if operandIsLiteral(inst.Src0) {
		inst.Src0.LiteralConstant = literal
	}
	if operandIsLiteral(inst.Src1) {
		inst.Src1.LiteralConstant = literal
	}
	if operandIsLiteral(inst.Src2) {
		inst.Src2.LiteralConstant = literal
	}

	return nil
}

func operandIsLiteral(operand *Operand) bool {
	return operand != nil && operand.OperandType == LiteralConstant
}

func (d *Disassembler) parseNeg(inst *Inst, neg int) {
	if neg&0b001 > 0 {
		inst.Src0Neg = true
	}

	if neg&0b010 > 0 {
		inst.Src1Neg = true
	}

	if neg&0b100 > 0 {
		inst.Src2Neg = true
	}
}

func (d *Disassembler) parseAbs(inst *Inst, abs int) {
	if abs&0b001 > 0 {
		inst.Src0Abs = true
	}

	if abs&0b010 > 0 {
		inst.Src1Abs = true
	}

	if abs&0b100 > 0 {
		inst.Src2Abs = true
	}
}

func (d *Disassembler) decodeSOP1(inst *Inst, buf []byte) error {
	bytes := binary.LittleEndian.Uint32(buf)

	source := uint16(extractBits(bytes, 0, 7))
	if d.IsCDNA() && source == 235 {
		inst.Src0 = NewIntOperand(int(source), int64(CDNA3SharedApertureBase))
	} else {
		inst.Src0, _ = d.getOperand(source)
		if inst.Src0 == nil {
			return fmt.Errorf("invalid SOP1 source operand %d", source)
		}
	}
	if inst.SRC0Width == 64 {
		inst.Src0.RegCount = 2
	}

	// An instruction without a destination, such as S_SETPC_B64, leaves the
	// destination field zero.
	if inst.DSTWidth != 0 {
		inst.Dst, _ = d.getOperand(uint16(extractBits(bytes, 16, 22)))
		if inst.DSTWidth == 64 {
			inst.Dst.RegCount = 2
		}
	}

	if inst.Src0.OperandType == LiteralConstant {
		inst.ByteSize += 4
		if len(buf) < 8 {
			return errors.New("no enough bytes")
		}
		inst.Src0.LiteralConstant = BytesToUint32(buf[4:8])
	}
	return nil
}

func (d *Disassembler) decodeSOPK(inst *Inst, buf []byte) error {
	bytes := binary.LittleEndian.Uint32(buf)
	if d.IsCDNA() && inst.Opcode == 20 {
		// S_SETREG_IMM32_B32 has a second dword and no SGPR destination.
		// Only HW_REG_MODE.FP16_OVFL, used by the FP8 packer, is modeled.
		inst.ByteSize = 8
		if len(buf) < inst.ByteSize {
			return errors.New("incomplete s_setreg_imm32_b32")
		}
		value := binary.LittleEndian.Uint32(buf[4:])
		if bytes != 0xba0005c1 || value > 1 {
			return &UnsupportedInstError{
				ByteSize: inst.ByteSize,
				Reason:   fmt.Sprintf("unsupported s_setreg_imm32_b32 %#x, %#x", bytes, value),
			}
		}
		inst.Src0 = NewIntOperand(0, int64(value))
		return nil
	}
	inst.SImm16 = NewIntOperand(0, int64(extractBits(bytes, 0, 15)))
	inst.Dst, _ = d.getOperand(uint16(extractBits(bytes, 16, 22)))

	if inst.InstName != "" && len(inst.InstName) > len("s_waitcnt_") &&
		inst.InstName[:len("s_waitcnt_")] == "s_waitcnt_" {
		count := int(uint16(inst.SImm16.IntValue) & 0x3f)
		switch inst.InstName {
		case "s_waitcnt_vscnt":
			inst.VSCNT = count
		case "s_waitcnt_vmcnt":
			inst.VMCNT = count
		case "s_waitcnt_expcnt":
			inst.EXPCNT = count
		case "s_waitcnt_lgkmcnt":
			inst.LKGMCNT = count
		}
	}

	return nil
}

func (d *Disassembler) getOperand(num uint16) (*Operand, error) {
	return getOperandForArch(d.ArchType, num)
}

func (d *Disassembler) decodeDS(inst *Inst, buf []byte) error {
	bytesLo := binary.LittleEndian.Uint32(buf)
	bytesHi := binary.LittleEndian.Uint32(buf[4:])

	inst.Offset0 = extractBits(bytesLo, 0, 7)
	inst.Offset1 = extractBits(bytesLo, 8, 15)
	d.combineDSOffsets(inst)
	// gfx942 offsets >= 0xc000 select rotate or FFT, not a quad swizzle.
	if d.IsCDNA() && inst.Opcode == 61 && inst.Offset0 >= 0xc000 {
		return fmt.Errorf("unsupported DS_SWIZZLE_B32 rotate or FFT offset %#x", inst.Offset0)
	}

	gdsBitPos := uint8(16)
	if d.ArchType == arch.RDNA35 {
		// RDNA 3.5 Table 59 places GDS at bit 17 and opcode at [25:18].
		gdsBitPos = 17
	}
	if extractBit(bytesLo, gdsBitPos) != 0 {
		inst.GDS = true
	}

	addrBits := int(extractBits(bytesHi, 0, 7))
	inst.Addr = NewVRegOperand(addrBits, addrBits, 1)

	if inst.SRC0Width > 0 {
		data0Bits := int(extractBits(bytesHi, 8, 15))
		inst.Data = NewVRegOperand(data0Bits, data0Bits, 1)
		d.setRegCountFromWidth(inst.Data, inst.SRC0Width)
	}

	if inst.SRC1Width > 0 {
		data1Bits := int(extractBits(bytesHi, 16, 23))
		inst.Data1 = NewVRegOperand(data1Bits, data1Bits, 1)
		d.setRegCountFromWidth(inst.Data1, inst.SRC1Width)
	}

	if inst.DSTWidth > 0 {
		dstBits := int(extractBits(bytesHi, 24, 31))
		inst.Dst = NewVRegOperand(dstBits, dstBits, 1)
		d.setRegCountFromWidth(inst.Dst, inst.DSTWidth)
	}
	if d.IsCDNA() && extractBit(bytesLo, 25) != 0 {
		switch inst.Opcode {
		case 54, 58, 120, 255:
			inst.Dst.Accumulator = true
		case 0, 21:
			inst.Data.Accumulator = true
		case 79:
			inst.Data.Accumulator, inst.Data1.Accumulator = true, true
		case 48:
			inst.Dst.Accumulator = true
			inst.Data.Accumulator = true
			inst.Data1.Accumulator = true
		}
	}
	return nil
}

func (d *Disassembler) setRegCountFromWidth(operand *Operand, width int) {
	if width > 32 && width%32 == 0 {
		operand.RegCount = width / 32
		return
	}

	operand.RegCount = 1
}

func (d *Disassembler) combineDSOffsets(inst *Inst) {
	switch inst.Opcode {
	default:
		inst.Offset0 += inst.Offset1 << 8
	case 14, 15, 46, 47, 55, 56, 78, 79, 110, 111, 119, 120:
		// do nothing
	}
}

// Decode parses the head of the buffer and returns the next instruction
//
//nolint:gocyclo,funlen
func (d *Disassembler) Decode(buf []byte) (*Inst, error) {
	format, err := d.matchFormat(binary.LittleEndian.Uint32(buf[:4]))
	if err != nil {
		return nil, err
	}

	if format.FormatType == VOPD {
		inst := new(Inst)
		inst.Format = format
		inst.InstType = &InstType{
			InstName: "vopd",
			Format:   format,
			ExeUnit:  ExeUnitVALU,
		}
		inst.ByteSize = format.ByteSizeExLiteral

		err = d.decodeVOPD(inst, buf)
		if err != nil {
			return nil, err
		}

		return inst, nil
	}

	firstWord := binary.LittleEndian.Uint32(buf)
	opcode := format.retrieveOpcode(firstWord)
	if d.ArchType == arch.RDNA35 && format.FormatType == DS {
		// RDNA 3.5 Table 59: OP is bits [25:18], GDS is bit 17, bit 16
		// is reserved. Legacy GCN/CDNA keeps OP at [24:17], GDS at 16.
		opcode = Opcode(extractBits(firstWord, 18, 25))
	}
	instType, err := d.lookUp(format, opcode)
	if err != nil {
		return nil, err
	}

	inst := new(Inst)
	inst.Format = format
	inst.InstType = instType
	inst.ByteSize = format.ByteSizeExLiteral

	if inst.ByteSize > len(buf) {
		return nil, errors.New("no enough buffer")
	}

	switch format.FormatType {
	case SOP2:
		err = d.decodeSOP2(inst, buf)
	case SMEM:
		err = d.decodeSMEM(inst, buf)
	case VOP2:
		err = d.decodeVOP2(inst, buf)
	case VOP1:
		err = d.decodeVOP1(inst, buf)
	case MUBUF:
		if inst.InstName == "buffer_gl0_inv" {
			err = d.decodeMUBUF(inst, buf)
		} else {
			err = decodeBuffer(inst, buf)
		}
	case FLAT:
		err = d.decodeFLAT(inst, buf)
	case SOPP:
		err = d.decodeSOPP(inst, buf)
	case VOPC:
		err = d.decodeVOPC(inst, buf)
	case SOPC:
		err = d.decodeSOPC(inst, buf)
	case VOP3a:
		err = d.decodeVOP3a(inst, buf)
	case VOP3b:
		err = d.decodeVOP3b(inst, buf)
	case VOP3P:
		err = d.decodeVOP3P(inst, buf)
	case SOP1:
		err = d.decodeSOP1(inst, buf)
	case SOPK:
		err = d.decodeSOPK(inst, buf)
	case DS:
		err = d.decodeDS(inst, buf)
	default:
		log.Panicf("unabkle to decode instruction type %s", inst.FormatName)
	}

	if err != nil {
		return nil, err
	}

	return inst, nil
}

// Disassemble take a binary file as an input and put the assembly code in a
// writer
func (d *Disassembler) Disassemble(
	file *elf.File,
	filename string,
	w io.Writer,
) {
	fmt.Fprintf(w, "\n%s:\tfile format elf64-amdgpu\n", filename)
	fmt.Fprintf(w, "\nDisassembly of section .text:\n")

	sec := file.Section(".text")
	if sec == nil {
		fmt.Fprintf(w, "Error: .text section not found\n")
		return
	}

	// Read entire .text section for disassembly (unlike kernel loading which
	// extracts specific kernels, disassembly shows everything including padding)
	buf, err := sec.Data()
	if err != nil {
		fmt.Fprintf(w, "Error: could not read .text section: %v\n", err)
		return
	}

	// Detect code object version for header handling
	var kernelHeaderSize uint64
	if len(buf) >= 256 && isV2V3Header(buf) {
		kernelHeaderSize = 256
	}
	var pc uint64
	printedSymbols := make(map[uint64]bool)

	// Create printer once with ELF file for symbol resolution
	printer := NewInstPrinter(file)

	// Print symbol at start of section
	d.tryPrintSymbol(file, pc, printedSymbols, w)

	for len(buf) > 0 {
		d.tryPrintSymbol(file, pc, printedSymbols, w)

		// For V2/V3 format, each kernel has a 256-byte header
		// For V5 format, there's no header between kernels
		if kernelHeaderSize > 0 && d.isNewKernelStart(file, sec.Offset+pc) {
			buf = buf[kernelHeaderSize:]
			pc += kernelHeaderSize
		}

		inst, err := d.Decode(buf)
		if unsupported := (*UnsupportedInstError)(nil); errors.As(err, &unsupported) {
			// Skip the whole instruction, so that the next one decodes at
			// its own address.
			printUnsupported(unsupported, pc, buf, w)
			buf = buf[unsupported.ByteSize:]
			pc += uint64(unsupported.ByteSize)
			continue
		}
		if err != nil {
			fmt.Printf("Instruction not decodable\n")
			buf = buf[4:]
			pc += 4
			continue
		}

		inst.PC = pc
		d.printInstruction(inst, buf, printer, w)
		buf = buf[inst.ByteSize:]
		pc += uint64(inst.ByteSize)
	}
}

// printUnsupported prints the line of an instruction that the decoder
// rejected as unsupported: the reason in place of the assembly, then the
// address and the instruction's words, as for a decoded instruction.
func printUnsupported(e *UnsupportedInstError, pc uint64, buf []byte, w io.Writer) {
	fmt.Fprintf(w, "\t<%s>", e.Reason)
	for i := len(e.Reason) + 2; i < 59; i++ {
		fmt.Fprint(w, " ")
	}

	fmt.Fprintf(w, "// %012X:", pc)
	for i := 0; i+4 <= e.ByteSize; i += 4 {
		fmt.Fprintf(w, " %08X", binary.LittleEndian.Uint32(buf[i:]))
	}
	fmt.Fprintf(w, "\n")
}

func (d *Disassembler) printInstruction(
	inst *Inst, buf []byte, printer *InstPrinter, w io.Writer,
) {
	instStr := printer.Print(inst)
	fmt.Fprintf(w, "\t%s", instStr)
	for i := len(instStr); i < 59; i++ {
		fmt.Fprint(w, " ")
	}

	fmt.Fprintf(w, "// %012X: ", inst.PC)
	fmt.Fprintf(w, "%08X", binary.LittleEndian.Uint32(buf[0:4]))
	if inst.ByteSize == 8 {
		fmt.Fprintf(w, " %08X", binary.LittleEndian.Uint32(buf[4:8]))
	}

	// Add branch target annotation if applicable
	if annotation := printer.BranchTargetAnnotation(inst); annotation != "" {
		fmt.Fprintf(w, " %s", annotation)
	}

	fmt.Fprintf(w, "\n")
}

func (d *Disassembler) tryPrintSymbol(
	file *elf.File,
	pc uint64,
	printed map[uint64]bool,
	w io.Writer,
) {
	if printed[pc] {
		return
	}

	symbols, _ := file.Symbols()
	for _, symbol := range symbols {
		// Only print main kernel symbols (Size > 0, no suffix like .kd)
		isMainSymbol := symbol.Value == pc && symbol.Size > 0
		isMainSymbol = isMainSymbol && !strings.HasSuffix(symbol.Name, ".kd")
		isMainSymbol = isMainSymbol && !strings.HasPrefix(symbol.Name, "__hip_cuid_")
		if isMainSymbol {
			fmt.Fprintf(w, "\n%016x <%s>:\n", pc, symbol.Name)
			printed[pc] = true
			return
		}
	}
}

func (d *Disassembler) isKernelSymbol(symbol elf.Symbol) bool {
	return symbol.Size > 0
}

func (d *Disassembler) isNewKernelStart(file *elf.File, offset uint64) bool {
	symbols, _ := file.Symbols()
	for _, symbol := range symbols {
		if symbol.Value == offset && symbol.Size > 0 {
			return true
		}
	}
	return false
}

func (d *Disassembler) initFormatList() {
	d.formatList = make([]*Format, 0, 17)
	for _, value := range FormatTable {
		d.formatList = append(d.formatList, value)
	}
	sort.Slice(d.formatList,
		func(i, j int) bool {
			return d.formatList[i].Mask > d.formatList[j].Mask
		})
}

func decodeSDWAInt8(inst *Inst, bytes uint32, buf []byte) error {
	if len(buf) < 8 {
		return errors.New("incomplete V_CVT_I32_F32 SDWA")
	}
	ext := binary.LittleEndian.Uint32(buf[4:])
	if ext & ^uint32(0x3ff) != 0x60000 {
		return fmt.Errorf("unsupported V_CVT_I32_F32 SDWA modifiers %#x", ext)
	}
	inst.IsSdwa = true
	inst.ByteSize = 8
	inst.Src0Sel = SDWASelectDWord
	inst.DstSel = SDWASelectByte0 << ((ext >> 8 & 3) * 8)
	inst.DstUnused = SDWAUnusedPad
	inst.Src0 = NewVRegOperand(int(ext&255), int(ext&255), 1)
	inst.Dst = NewVRegOperand(int(bytes>>17&255), int(bytes>>17&255), 1)
	return nil
}

func decodeSDWAF16(inst *Inst, bytes uint32, buf []byte) error {
	if len(buf) < 8 {
		return errors.New("no enough bytes")
	}
	ext := binary.LittleEndian.Uint32(buf[4:])
	// The half-precision operand selects either word. The other uses a full dword.
	src, dst := ext>>16&7, ext>>8&7
	unused := ext >> 11 & 3
	if inst.Opcode == 11 {
		src, dst = dst, src
	}
	if ext&0xfff8e000 != 0 || src != 6 || dst < 4 || dst > 5 || unused > 2 {
		return fmt.Errorf("unsupported f16 conversion SDWA modifiers %#x", ext)
	}
	inst.ByteSize = 8
	inst.IsSdwa = true
	inst.Src0Sel = SDWASelectDWord
	inst.DstSel = SDWASelectWord0
	if dst == 5 {
		inst.DstSel = SDWASelectWord1
	}
	if inst.Opcode == 11 {
		inst.Src0Sel, inst.DstSel = inst.DstSel, inst.Src0Sel
	}
	inst.DstUnused = SDWAUnused(unused)
	inst.Src0 = NewVRegOperand(int(ext&255), int(ext&255), 1)
	inst.Dst = NewVRegOperand(int(bytes>>17&255), int(bytes>>17&255), 1)
	return nil
}
