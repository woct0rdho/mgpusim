package insts

import "strings"

// DSLDSLoadKind describes the sub-dword data formatting of an RDNA 3.5 DS
// load. D16 loads write one 16-bit value into either the low or high half of
// VDST while preserving the other half; plain narrow loads zero/sign extend
// into the full 32-bit destination.
type DSLDSLoadKind struct {
	Width  int
	Signed bool
	D16    bool
	D16Hi  bool
}

// RDNA35DSLoadKind returns the narrow DS load format for inst, if any.
func (i *Inst) RDNA35DSLoadKind() (DSLDSLoadKind, bool) {
	if i == nil {
		return DSLDSLoadKind{}, false
	}
	name := i.InstName
	if name == "" {
		name = dsSemanticLoadName(i.Opcode)
	}
	var k DSLDSLoadKind
	switch {
	case strings.HasPrefix(name, "ds_load_u8"):
		k.Width = 1
	case strings.HasPrefix(name, "ds_load_i8"):
		k.Width, k.Signed = 1, true
	case strings.HasPrefix(name, "ds_load_u16"):
		k.Width = 2
	case strings.HasPrefix(name, "ds_load_i16"):
		k.Width, k.Signed = 2, true
	default:
		return DSLDSLoadKind{}, false
	}
	k.D16 = strings.Contains(name, "_d16")
	k.D16Hi = strings.HasSuffix(name, "_d16_hi")
	return k, true
}

func dsSemanticLoadName(op Opcode) string {
	switch op {
	case 57:
		return "ds_load_i8"
	case 58:
		return "ds_load_u8"
	case 59:
		return "ds_load_i16"
	case 60:
		return "ds_load_u16"
	case 162:
		return "ds_load_u8_d16"
	case 163:
		return "ds_load_u8_d16_hi"
	case 164:
		return "ds_load_i8_d16"
	case 165:
		return "ds_load_i8_d16_hi"
	case 166:
		return "ds_load_u16_d16"
	case 167:
		return "ds_load_u16_d16_hi"
	default:
		return ""
	}
}

// Extend returns the 32-bit zero/sign-extended value of the narrow load.
func (k DSLDSLoadKind) Extend(raw uint32) uint32 {
	if k.Width == 1 {
		raw &= 0xff
		if k.Signed {
			return uint32(int32(int8(raw)))
		}
		return raw
	}
	raw &= 0xffff
	if k.Signed {
		return uint32(int32(int16(raw)))
	}
	return raw
}

// Apply merges the loaded narrow value into old according to the load format.
func (k DSLDSLoadKind) Apply(old, raw uint32) uint32 {
	v := k.Extend(raw)
	if !k.D16 {
		return v
	}
	v &= 0xffff
	if k.D16Hi {
		return old&0x0000ffff | v<<16
	}
	return old&0xffff0000 | v
}

// RDNA35DSStoreSource selects the bytes stored by a DS store from the raw
// source operand bytes. High-half d16 stores read the upper half of the
// source dword: bits [23:16] for b8_d16_hi and [31:16] for b16_d16_hi.
func (i *Inst) RDNA35DSStoreSource(raw []byte) ([]byte, bool) {
	if i == nil {
		return nil, false
	}
	name := i.InstName
	if name == "" {
		switch i.Opcode {
		case 160:
			name = "ds_store_b8_d16_hi"
		case 161:
			name = "ds_store_b16_d16_hi"
		}
	}
	switch name {
	case "ds_store_b8_d16_hi":
		if len(raw) < 3 {
			return nil, false
		}
		return raw[2:3], true
	case "ds_store_b16_d16_hi":
		if len(raw) < 4 {
			return nil, false
		}
		return raw[2:4], true
	}
	n := i.LDSAccess().Bytes
	if n <= 0 || len(raw) < n {
		return nil, false
	}
	return raw[:n], true
}
