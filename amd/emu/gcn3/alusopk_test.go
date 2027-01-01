package gcn3

import (
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

var _ = Describe("ALU", func() {

	var (
		alu   *ALU
		state *mockInstState
	)

	BeforeEach(func() {
		alu = NewALU(nil)

		state = newMockInstState()
	})

	It("should run s_getreg_b32 for HW_ID1", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPK
		state.inst.InstName = "s_getreg_b32"
		state.inst.Opcode = 17
		state.inst.SImm16 = insts.NewIntOperand(0, 0xf817)
		state.inst.Dst = insts.NewSRegOperand(0, 0, 1)
		state.hwid1 = 0x12345

		alu.Run(state)

		dst := state.ReadOperand(insts.NewSRegOperand(0, 0, 1), 0)
		Expect(dst).To(Equal(uint64(0x12345)))
	})

	It("should run s_getreg_b32 with an hwreg offset and size", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPK
		state.inst.InstName = "s_getreg_b32"
		state.inst.Opcode = 17
		// HW_ID1, offset 8, size 2 bits.
		state.inst.SImm16 = insts.NewIntOperand(0, 0x17|(8<<6)|(1<<11))
		state.inst.Dst = insts.NewSRegOperand(0, 0, 1)
		state.hwid1 = 0x12345

		alu.Run(state)

		dst := state.ReadOperand(insts.NewSRegOperand(0, 0, 1), 0)
		Expect(dst).To(Equal(uint64(0x3)))
	})

	It("should run s_movk_i32", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPK
		state.inst.Opcode = 0
		state.inst.SImm16 = insts.NewIntOperand(0, int64(int16ToBits(-12)))
		state.inst.Dst = insts.NewSRegOperand(0, 0, 1)

		alu.Run(state)

		dst := state.ReadOperand(insts.NewSRegOperand(0, 0, 1), 0)
		Expect(asInt16(uint16(dst))).To(Equal(int16(-12)))
	})

	It("should run s_cmovk_i32 with SCC = 1", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPK
		state.inst.Opcode = 1
		state.inst.SImm16 = insts.NewIntOperand(0, int64(int16ToBits(-12)))
		state.inst.Dst = insts.NewSRegOperand(0, 0, 1)

		state.SetSCC(1)

		alu.Run(state)

		dst := state.ReadOperand(insts.NewSRegOperand(0, 0, 1), 0)
		Expect(asInt16(uint16(dst))).To(Equal(int16(-12)))
	})

	It("should run s_cmpk_eq_i32", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPK
		state.inst.Opcode = 2
		state.inst.SImm16 = insts.NewIntOperand(0, int64(int16ToBits(200)))
		state.inst.Dst = insts.NewSRegOperand(0, 0, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(200))

		alu.Run(state)

		Expect(state.SCC()).To(Equal(uint8(1)))
	})

	It("should run s_cmpk_lg_i32", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPK
		state.inst.Opcode = 3
		state.inst.SImm16 = insts.NewIntOperand(0, int64(int16ToBits(100)))
		state.inst.Dst = insts.NewSRegOperand(0, 0, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(200))

		alu.Run(state)

		Expect(state.SCC()).To(Equal(uint8(1)))
	})

	It("should run s_mulk_i32", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPK
		state.inst.Opcode = 15
		state.inst.SImm16 = insts.NewIntOperand(0, int64(int16ToBits(100)))
		state.inst.Dst = insts.NewSRegOperand(0, 0, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(200))

		alu.Run(state)

		dst := state.ReadOperand(insts.NewSRegOperand(0, 0, 1), 0)
		Expect(dst).To(Equal(uint64(20000)))
	})

	It("should run s_mulk_i32 with negative", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPK
		state.inst.Opcode = 15
		state.inst.SImm16 = insts.NewIntOperand(0, int64(int16ToBits(-100)))
		state.inst.Dst = insts.NewSRegOperand(0, 0, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint32ToBytes(200))

		alu.Run(state)

		dst := state.ReadOperand(insts.NewSRegOperand(0, 0, 1), 0)
		// 32-bit result stored, check as int32
		Expect(asInt32(uint32(dst))).To(Equal(int32(-20000)))
	})

	It("should run RDNA35 s_addk_i32 with signed overflow", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPK
		state.inst.InstName = "s_addk_i32"
		state.inst.Opcode = 15
		state.inst.SImm16 = insts.NewIntOperand(0, int64(int16ToBits(1)))
		state.inst.Dst = insts.NewSRegOperand(0, 0, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint32ToBytes(0x7fffffff))

		alu.Run(state)

		dst := state.ReadOperand(insts.NewSRegOperand(0, 0, 1), 0)
		Expect(uint32(dst)).To(Equal(uint32(0x80000000)))
		Expect(state.SCC()).To(Equal(uint8(1)))
	})

	It("should run RDNA35 s_mulk_i32 at opcode 16", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPK
		state.inst.InstName = "s_mulk_i32"
		state.inst.Opcode = 16
		state.inst.SImm16 = insts.NewIntOperand(0, int64(int16ToBits(100)))
		state.inst.Dst = insts.NewSRegOperand(0, 0, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(200))

		alu.Run(state)

		dst := state.ReadOperand(insts.NewSRegOperand(0, 0, 1), 0)
		Expect(dst).To(Equal(uint64(20000)))
	})

	It("should run signed s_cmpk_*_i32 comparisons", func() {
		cases := []struct {
			name string
			dst  int32
			imm  int16
			want uint8
		}{
			{"s_cmpk_gt_i32", -2, -5, 1},
			{"s_cmpk_gt_i32", -5, -5, 0},
			{"s_cmpk_ge_i32", -5, -5, 1},
			{"s_cmpk_ge_i32", -6, -5, 0},
			{"s_cmpk_lt_i32", -6, -5, 1},
			{"s_cmpk_lt_i32", 10, -5, 0},
			{"s_cmpk_le_i32", -5, -5, 1},
			{"s_cmpk_le_i32", -4, -5, 0},
		}
		for _, tc := range cases {
			state = newMockInstState()
			state.inst = insts.NewInst()
			state.inst.FormatType = insts.SOPK
			state.inst.InstName = tc.name
			state.inst.SImm16 = insts.NewIntOperand(0, int64(int16ToBits(tc.imm)))
			state.inst.Dst = insts.NewSRegOperand(0, 0, 1)
			state.WriteReg(insts.SReg(0), 1, 0, insts.Uint32ToBytes(uint32(tc.dst)))

			alu.Run(state)

			Expect(state.SCC()).To(Equal(tc.want), "%s(%d, %d)", tc.name, tc.dst, tc.imm)
		}
	})

	It("should run unsigned s_cmpk_*_u32 comparisons without sign-extending simm16", func() {
		cases := []struct {
			name string
			dst  uint32
			imm  uint16
			want uint8
		}{
			{"s_cmpk_eq_u32", 0x00008000, 0x8000, 1},
			{"s_cmpk_eq_u32", 0xffff8000, 0x8000, 0},
			{"s_cmpk_lg_u32", 0xffff8000, 0x8000, 1},
			{"s_cmpk_lg_u32", 0x0000ffff, 0xffff, 0},
			{"s_cmpk_gt_u32", 0x80000000, 0xffff, 1},
			{"s_cmpk_gt_u32", 0x00008000, 0x8000, 0},
			{"s_cmpk_ge_u32", 0x00008000, 0x8000, 1},
			{"s_cmpk_ge_u32", 0x00007fff, 0x8000, 0},
			{"s_cmpk_lt_u32", 0x00007fff, 0x8000, 1},
			{"s_cmpk_lt_u32", 0x80000000, 0xffff, 0},
			{"s_cmpk_le_u32", 0x0000ffff, 0xffff, 1},
			{"s_cmpk_le_u32", 0x00010000, 0xffff, 0},
		}
		for _, tc := range cases {
			state = newMockInstState()
			state.inst = insts.NewInst()
			state.inst.FormatType = insts.SOPK
			state.inst.InstName = tc.name
			state.inst.SImm16 = insts.NewIntOperand(0, int64(tc.imm))
			state.inst.Dst = insts.NewSRegOperand(0, 0, 1)
			state.WriteReg(insts.SReg(0), 1, 0, insts.Uint32ToBytes(tc.dst))

			alu.Run(state)

			Expect(state.SCC()).To(Equal(tc.want), "%s(%#x, %#x)", tc.name, tc.dst, tc.imm)
		}
	})

})
