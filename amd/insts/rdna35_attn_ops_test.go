package insts

import (
	"encoding/binary"
	"testing"

	"github.com/sarchlab/mgpusim/v5/amd/arch"
)

func encodeWordsLE(words ...uint32) []byte {
	buf := make([]byte, 4*len(words))
	for i, w := range words {
		binary.LittleEndian.PutUint32(buf[i*4:], w)
	}
	return buf
}

func TestRDNA35AttnInstructionDecode(t *testing.T) {
	d := NewDisassembler()
	d.SetArchitecture(arch.RDNA35)

	t.Run("v_wmma_f32_16x16x16_bf16_zero_c", func(t *testing.T) {
		inst, err := d.Decode(encodeWordsLE(0xCC414098, 0x1A028180))
		if err != nil {
			t.Fatalf("decode failed: %v", err)
		}
		if inst.InstName != "v_wmma_f32_16x16x16_bf16" || inst.FormatType != VOP3P || inst.Opcode != 65 {
			t.Fatalf("got %s fmt=%v op=%d", inst.InstName, inst.FormatType, inst.Opcode)
		}
		if inst.Src2.OperandType != IntOperand || inst.Src2.IntValue != 0 {
			t.Fatalf("Src2 = %+v, want IntOperand(0)", inst.Src2)
		}
	})

	t.Run("global_store_d16_hi_b16", func(t *testing.T) {
		inst, err := d.Decode(encodeWordsLE(0xDC960000, 0x007C3041))
		if err != nil {
			t.Fatalf("decode failed: %v", err)
		}
		if inst.InstName != "flat_store_d16_hi_b16" || inst.FormatType != FLAT || inst.Opcode != 37 || inst.Segment != 2 {
			t.Fatalf("got %s fmt=%v op=%d seg=%d", inst.InstName, inst.FormatType, inst.Opcode, inst.Segment)
		}
		if inst.Addr.RegCount != 2 || inst.Data.Register.RegIndex() != 48 {
			t.Fatalf("addr=%+v data=%+v", inst.Addr, inst.Data)
		}
	})
}

func TestRDNA35AttnCrossLaneDecode(t *testing.T) {
	d := NewDisassembler()
	d.SetArchitecture(arch.RDNA35)

	t.Run("v_permlanex16_b32", func(t *testing.T) {
		inst, err := d.Decode(encodeWordsLE(0xD65C10DA, 0x03FC35D8, 0xFEDCBA98))
		if err != nil {
			t.Fatalf("decode failed: %v", err)
		}
		if inst.InstName != "v_permlanex16_b32" || inst.ByteSize != 12 || inst.OpSel != 2 {
			t.Fatalf("got %s size=%d opsel=%d, want size=12 opsel=2", inst.InstName, inst.ByteSize, inst.OpSel)
		}
		if inst.Src2.OperandType != LiteralConstant || inst.Src2.LiteralConstant != 0xFEDCBA98 {
			t.Fatalf("Src2 = %+v, want literal 0xFEDCBA98", inst.Src2)
		}
	})

	t.Run("v_readlane_b32", func(t *testing.T) {
		inst, err := d.Decode(encodeWordsLE(0xD7600023, 0x02010FDA))
		if err != nil {
			t.Fatalf("decode failed: %v", err)
		}
		if inst.InstName != "v_readlane_b32" {
			t.Fatalf("got %s", inst.InstName)
		}
		if !inst.Dst.Register.IsSReg() || inst.Dst.Register.RegIndex() != 35 {
			t.Fatalf("Dst = %+v, want s35", inst.Dst)
		}
		if !inst.Src0.Register.IsVReg() || inst.Src0.Register.RegIndex() != 218 {
			t.Fatalf("Src0 = %+v, want v218", inst.Src0)
		}
		if inst.Src1.OperandType != IntOperand || inst.Src1.IntValue != 7 {
			t.Fatalf("Src1 = %+v, want IntOperand(7)", inst.Src1)
		}
	})
}

func TestRDNA35AttnExpAndMiscDecode(t *testing.T) {
	d := NewDisassembler()
	d.SetArchitecture(arch.RDNA35)

	t.Run("v_exp_f32_e64_neg", func(t *testing.T) {
		inst, err := d.Decode(encodeWordsLE(0xD5A50082, 0x220101E2))
		if err != nil {
			t.Fatalf("decode failed: %v", err)
		}
		if inst.InstName != "v_exp_f32_e64" || !inst.Src0Neg || inst.Neg != 1 {
			t.Fatalf("got %s neg=%d src0neg=%v", inst.InstName, inst.Neg, inst.Src0Neg)
		}
	})

	t.Run("v_exp_f16_true16_and_e64", func(t *testing.T) {
		lo, err := d.Decode(encodeWordsLE(0x7E02B102))
		if err != nil {
			t.Fatalf("decode e32 lo failed: %v", err)
		}
		if lo.InstName != "v_exp_f16_e32" || lo.OpSel != 0 || lo.OpSelHi != 0 ||
			lo.Dst.Register.RegIndex() != 1 || lo.Src0.Register.RegIndex() != 2 {
			t.Fatalf("got %+v", lo)
		}

		hi, err := d.Decode(encodeWordsLE(0x7F02B182))
		if err != nil {
			t.Fatalf("decode e32 hi failed: %v", err)
		}
		if hi.InstName != "v_exp_f16_e32" || hi.OpSel != 1 || hi.OpSelHi != 1 ||
			hi.Dst.Register.RegIndex() != 1 || hi.Src0.Register.RegIndex() != 2 {
			t.Fatalf("got dst=%d src0=%d opsel=%d opselhi=%d",
				hi.Dst.Register.RegIndex(), hi.Src0.Register.RegIndex(), hi.OpSel, hi.OpSelHi)
		}

		e64, err := d.Decode(encodeWordsLE(0xD5D84001, 0x22010102))
		if err != nil {
			t.Fatalf("decode e64 failed: %v", err)
		}
		if e64.InstName != "v_exp_f16_e64" || e64.OpSel != 0 || e64.OpSelHi != 1 || !e64.Src0Neg {
			t.Fatalf("got %s opsel=%d opselhi=%d neg=%v", e64.InstName, e64.OpSel, e64.OpSelHi, e64.Src0Neg)
		}
	})
}

func TestRDNA35AttnScalarAndVALUMiscDecode(t *testing.T) {
	d := NewDisassembler()
	d.SetArchitecture(arch.RDNA35)

	t.Run("scalar_and_valu_ops", func(t *testing.T) {
		cases := []struct {
			words []uint32
			name  string
		}{
			{[]uint32{0xBFBC0000}, "s_icache_inv"},
			{[]uint32{0x4D05020E}, "v_sub_nc_u32_e32"},
			{[]uint32{0xD61C00E3, 0x0665FF98, 0xFF800000}, "v_max3_f32"},
			{[]uint32{0xD64500C7, 0x04114102}, "v_xad_u32"},
		}
		for _, tc := range cases {
			inst, err := d.Decode(encodeWordsLE(tc.words...))
			if err != nil {
				t.Fatalf("decode %s failed: %v", tc.name, err)
			}
			if inst.InstName != tc.name {
				t.Fatalf("got %s, want %s", inst.InstName, tc.name)
			}
		}
	})
}
