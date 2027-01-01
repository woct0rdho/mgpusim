package insts_test

import (
	"encoding/binary"
	"testing"

	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

func encodeRDNA35DS(
	op uint32,
	off0, off1 uint32,
	gds bool,
	addr, data0, data1, dst uint32,
) []byte {
	lo := uint32(0xD8000000) | (off0 & 0xff) | (off1&0xff)<<8
	if gds {
		lo |= 1 << 17
	}
	lo |= op << 18
	hi := (addr & 0xff) | (data0&0xff)<<8 | (data1&0xff)<<16 | (dst&0xff)<<24
	buf := make([]byte, 8)
	binary.LittleEndian.PutUint32(buf[0:4], lo)
	binary.LittleEndian.PutUint32(buf[4:8], hi)
	return buf
}

//nolint:gocognit,funlen // Table-driven encoding sweep keeps all operand forms together.
func TestRDNA35DSOpcodeDecodeTable(t *testing.T) {
	d := insts.NewDisassembler()
	d.SetArchitecture(arch.RDNA35)

	cases := []struct {
		op   uint32
		name string
		src  int
		src1 int
		dst  int
	}{
		{13, "ds_store_b32", 1, 0, 0},
		{14, "ds_store_2addr_b32", 1, 1, 0},
		{15, "ds_store_2addr_stride64_b32", 1, 1, 0},
		{30, "ds_store_b8", 1, 0, 0},
		{31, "ds_store_b16", 1, 0, 0},
		{54, "ds_load_b32", 0, 0, 1},
		{55, "ds_load_2addr_b32", 0, 0, 2},
		{56, "ds_load_2addr_stride64_b32", 0, 0, 2},
		{57, "ds_load_i8", 0, 0, 1},
		{58, "ds_load_u8", 0, 0, 1},
		{59, "ds_load_i16", 0, 0, 1},
		{60, "ds_load_u16", 0, 0, 1},
		{77, "ds_store_b64", 2, 0, 0},
		{78, "ds_store_2addr_b64", 2, 2, 0},
		{79, "ds_store_2addr_stride64_b64", 2, 2, 0},
		{118, "ds_load_b64", 0, 0, 2},
		{119, "ds_load_2addr_b64", 0, 0, 4},
		{120, "ds_load_2addr_stride64_b64", 0, 0, 4},
		{160, "ds_store_b8_d16_hi", 1, 0, 0},
		{161, "ds_store_b16_d16_hi", 1, 0, 0},
		{162, "ds_load_u8_d16", 0, 0, 1},
		{163, "ds_load_u8_d16_hi", 0, 0, 1},
		{164, "ds_load_i8_d16", 0, 0, 1},
		{165, "ds_load_i8_d16_hi", 0, 0, 1},
		{166, "ds_load_u16_d16", 0, 0, 1},
		{167, "ds_load_u16_d16_hi", 0, 0, 1},
		{222, "ds_store_b96", 3, 0, 0},
		{223, "ds_store_b128", 4, 0, 0},
		{254, "ds_load_b96", 0, 0, 3},
		{255, "ds_load_b128", 0, 0, 4},
	}

	for _, tc := range cases {
		buf := encodeRDNA35DS(tc.op, 1, 2, false, 4, 8, 12, 20)
		inst, err := d.Decode(buf)
		if err != nil {
			t.Fatalf("op %d decode: %v", tc.op, err)
		}
		if inst.InstName != tc.name || inst.Opcode != insts.Opcode(tc.op) {
			t.Fatalf("op %d decoded as %s op %d, want %s", tc.op, inst.InstName, inst.Opcode, tc.name)
		}
		if inst.ExeUnit != insts.ExeUnitLDS {
			t.Fatalf("%s execution unit = %v", tc.name, inst.ExeUnit)
		}
		if inst.GDS {
			t.Fatalf("%s unexpectedly decoded GDS", tc.name)
		}
		twoAddr := tc.op == 14 || tc.op == 15 || tc.op == 55 || tc.op == 56 ||
			tc.op == 78 || tc.op == 79 || tc.op == 119 || tc.op == 120
		wantOff0 := uint32(1)
		if !twoAddr {
			wantOff0 = 1 | 2<<8
		}
		if inst.Offset0 != wantOff0 || (twoAddr && inst.Offset1 != 2) {
			t.Fatalf("%s offsets = %d/%d, want %d/2",
				tc.name, inst.Offset0, inst.Offset1, wantOff0)
		}
		if inst.Addr == nil || inst.Addr.Register.RegIndex() != 4 {
			t.Fatalf("%s address operand = %v", tc.name, inst.Addr)
		}
		if tc.src > 0 && (inst.Data == nil || inst.Data.RegCount != tc.src) {
			t.Fatalf("%s data count = %v, want %d", tc.name, inst.Data, tc.src)
		}
		if tc.src1 > 0 && (inst.Data1 == nil || inst.Data1.RegCount != tc.src1) {
			t.Fatalf("%s data1 count = %v, want %d", tc.name, inst.Data1, tc.src1)
		}
		if tc.dst > 0 && (inst.Dst == nil || inst.Dst.RegCount != tc.dst) {
			t.Fatalf("%s dst count = %v, want %d", tc.name, inst.Dst, tc.dst)
		}
	}
}

func TestRDNA35DSGDSBit17AndReservedBit16(t *testing.T) {
	d := insts.NewDisassembler()
	d.SetArchitecture(arch.RDNA35)

	gds := encodeRDNA35DS(223, 0, 0, true, 1, 2, 0, 0)
	inst, err := d.Decode(gds)
	if err != nil {
		t.Fatalf("GDS decode: %v", err)
	}
	if !inst.GDS || inst.InstName != "ds_store_b128" {
		t.Fatalf("bit17 GDS decode = %s gds=%v", inst.InstName, inst.GDS)
	}

	// Bit 16 is reserved on RDNA 3.5 and must not set GDS.
	reserved := encodeRDNA35DS(223, 0, 0, false, 1, 2, 0, 0)
	word := binary.LittleEndian.Uint32(reserved)
	word |= 1 << 16
	binary.LittleEndian.PutUint32(reserved, word)
	inst, err = d.Decode(reserved)
	if err != nil {
		t.Fatalf("reserved-bit decode: %v", err)
	}
	if inst.GDS {
		t.Fatal("reserved bit16 was interpreted as GDS")
	}
}

func TestRDNA35DSBit7AliasRejected(t *testing.T) {
	d := insts.NewDisassembler()
	d.SetArchitecture(arch.RDNA35)

	for _, op := range []uint32{223 ^ 0x80, 255 ^ 0x80, 13 ^ 0x80} {
		buf := encodeRDNA35DS(op, 0, 0, false, 1, 2, 0, 0)
		if inst, err := d.Decode(buf); err == nil {
			t.Fatalf("aliased opcode %d decoded as %s", op, inst.InstName)
		}
	}
}

func TestRDNA35SOP1BitsetDecode(t *testing.T) {
	d := insts.NewDisassembler()
	d.SetArchitecture(arch.RDNA35)

	cases := []struct {
		op   uint32
		name string
		dst  int
	}{
		{16, "s_bitset0_b32", 1},
		{17, "s_bitset0_b64", 2},
		{18, "s_bitset1_b32", 1},
		{19, "s_bitset1_b64", 2},
	}
	for _, tc := range cases {
		// SOP1 encoding: [31:23]=0x17d, [22:16]=sdst(6), [15:8]=op, [7:0]=ssrc0(0x9f=31).
		word := uint32(0xbe800000) | (6 << 16) | (tc.op << 8) | 0x9f
		buf := make([]byte, 4)
		binary.LittleEndian.PutUint32(buf, word)
		inst, err := d.Decode(buf)
		if err != nil {
			t.Fatalf("op %d decode: %v", tc.op, err)
		}
		if inst.InstName != tc.name || inst.Opcode != insts.Opcode(tc.op) {
			t.Fatalf("op %d decoded as %s (op %d), want %s", tc.op, inst.InstName, inst.Opcode, tc.name)
		}
		if inst.Dst == nil || max(1, inst.Dst.RegCount) != tc.dst {
			t.Fatalf("%s dst=%v (cnt=%d), want reg count %d", tc.name, inst.Dst, inst.Dst.RegCount, tc.dst)
		}
	}
}
