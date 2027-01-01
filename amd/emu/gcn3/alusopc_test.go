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

	It("should run S_CMP_EQ_I32 when input is not equal", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPC
		state.inst.Opcode = 0
		state.inst.Src0 = insts.NewSRegOperand(0, 0, 1)
		state.inst.Src1 = insts.NewSRegOperand(0, 2, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(1))
		state.WriteReg(insts.SReg(2), 1, 0, insts.Uint64ToBytes(2))

		alu.Run(state)

		Expect(state.SCC()).To(Equal(byte(0)))
	})

	It("should run S_CMP_EQ_I32 when input is equal", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPC
		state.inst.Opcode = 0
		state.inst.Src0 = insts.NewSRegOperand(0, 0, 1)
		state.inst.Src1 = insts.NewSRegOperand(0, 2, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(1))
		state.WriteReg(insts.SReg(2), 1, 0, insts.Uint64ToBytes(1))

		alu.Run(state)

		Expect(state.SCC()).To(Equal(byte(1)))
	})

	It("should run S_CMP_LG_I32 when condition holds", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPC
		state.inst.Opcode = 1
		state.inst.Src0 = insts.NewSRegOperand(0, 0, 1)
		state.inst.Src1 = insts.NewSRegOperand(0, 2, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(1))
		state.WriteReg(insts.SReg(2), 1, 0, insts.Uint64ToBytes(2))

		alu.Run(state)

		Expect(state.SCC()).To(Equal(byte(1)))
	})

	It("should run S_CMP_LG_I32 when condition does not hold", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPC
		state.inst.Opcode = 1
		state.inst.Src0 = insts.NewSRegOperand(0, 0, 1)
		state.inst.Src1 = insts.NewSRegOperand(0, 2, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(1))
		state.WriteReg(insts.SReg(2), 1, 0, insts.Uint64ToBytes(1))

		alu.Run(state)

		Expect(state.SCC()).To(Equal(byte(0)))
	})

	It("should run S_CMP_GT_I32 when condition holds", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPC
		state.inst.Opcode = 2
		state.inst.Src0 = insts.NewSRegOperand(0, 0, 1)
		state.inst.Src1 = insts.NewSRegOperand(0, 2, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(2))
		state.WriteReg(insts.SReg(2), 1, 0, insts.Uint64ToBytes(1))

		alu.Run(state)

		Expect(state.SCC()).To(Equal(byte(1)))
	})

	It("should run S_CMP_GT_I32 when condition does not hold", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPC
		state.inst.Opcode = 2
		state.inst.Src0 = insts.NewSRegOperand(0, 0, 1)
		state.inst.Src1 = insts.NewSRegOperand(0, 2, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(1))
		state.WriteReg(insts.SReg(2), 1, 0, insts.Uint64ToBytes(1))

		alu.Run(state)

		Expect(state.SCC()).To(Equal(byte(0)))
	})

	It("should run S_CMP_GE_I32", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPC
		state.inst.Opcode = 3
		state.inst.Src0 = insts.NewSRegOperand(0, 0, 1)
		state.inst.Src1 = insts.NewSRegOperand(0, 2, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(1))
		state.WriteReg(insts.SReg(2), 1, 0, insts.Uint64ToBytes(1))

		alu.Run(state)

		Expect(state.SCC()).To(Equal(byte(1)))
	})

	It("should run S_CMP_LT_I32 when condition holds", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPC
		state.inst.Opcode = 4
		state.inst.Src0 = insts.NewSRegOperand(0, 0, 1)
		state.inst.Src1 = insts.NewSRegOperand(0, 2, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(uint64(int32ToBits(-2))))
		state.WriteReg(insts.SReg(2), 1, 0, insts.Uint64ToBytes(uint64(int32ToBits(-1))))

		alu.Run(state)

		Expect(state.SCC()).To(Equal(byte(1)))
	})

	It("should run S_CMP_LT_I32 when condition does not hold", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPC
		state.inst.Opcode = 4
		state.inst.Src0 = insts.NewSRegOperand(0, 0, 1)
		state.inst.Src1 = insts.NewSRegOperand(0, 2, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(int64ToBits(-1)))
		state.WriteReg(insts.SReg(2), 1, 0, insts.Uint64ToBytes(int64ToBits(-1)))

		alu.Run(state)

		Expect(state.SCC()).To(Equal(byte(0)))
	})

	It("should run S_CMP_LE_I32 when condition holds", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPC
		state.inst.Opcode = 5
		state.inst.Src0 = insts.NewSRegOperand(0, 0, 1)
		state.inst.Src1 = insts.NewSRegOperand(0, 2, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(uint64(int32ToBits(-2))))
		state.WriteReg(insts.SReg(2), 1, 0, insts.Uint64ToBytes(uint64(int32ToBits(-1))))

		alu.Run(state)

		Expect(state.SCC()).To(Equal(byte(1)))
	})

	It("should run S_CMP_LE_I32 when condition does not hold", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPC
		state.inst.Opcode = 5
		state.inst.Src0 = insts.NewSRegOperand(0, 0, 1)
		state.inst.Src1 = insts.NewSRegOperand(0, 2, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(int64ToBits(-1)))
		state.WriteReg(insts.SReg(2), 1, 0, insts.Uint64ToBytes(int64ToBits(-2)))

		alu.Run(state)

		Expect(state.SCC()).To(Equal(byte(0)))
	})

	It("should run S_CMP_EQ_U32 when input is not equal", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPC
		state.inst.Opcode = 6
		state.inst.Src0 = insts.NewSRegOperand(0, 0, 1)
		state.inst.Src1 = insts.NewSRegOperand(0, 2, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(1))
		state.WriteReg(insts.SReg(2), 1, 0, insts.Uint64ToBytes(2))

		alu.Run(state)

		Expect(state.SCC()).To(Equal(byte(0)))
	})

	It("should run S_CMP_EQ_U32 when input is equal", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPC
		state.inst.Opcode = 6
		state.inst.Src0 = insts.NewSRegOperand(0, 0, 1)
		state.inst.Src1 = insts.NewSRegOperand(0, 2, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(1))
		state.WriteReg(insts.SReg(2), 1, 0, insts.Uint64ToBytes(1))

		alu.Run(state)

		Expect(state.SCC()).To(Equal(byte(1)))
	})

	It("should run S_CMP_LG_U32 when condition holds", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPC
		state.inst.Opcode = 7
		state.inst.Src0 = insts.NewSRegOperand(0, 0, 1)
		state.inst.Src1 = insts.NewSRegOperand(0, 2, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(1))
		state.WriteReg(insts.SReg(2), 1, 0, insts.Uint64ToBytes(2))

		alu.Run(state)

		Expect(state.SCC()).To(Equal(byte(1)))
	})

	It("should run S_CMP_LG_U32 when condition does not hold", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPC
		state.inst.Opcode = 7
		state.inst.Src0 = insts.NewSRegOperand(0, 0, 1)
		state.inst.Src1 = insts.NewSRegOperand(0, 2, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(1))
		state.WriteReg(insts.SReg(2), 1, 0, insts.Uint64ToBytes(1))

		alu.Run(state)

		Expect(state.SCC()).To(Equal(byte(0)))
	})

	It("should run S_CMP_GT_U32", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPC
		state.inst.Opcode = 8
		state.inst.Src0 = insts.NewSRegOperand(0, 0, 1)
		state.inst.Src1 = insts.NewSRegOperand(0, 2, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(2))
		state.WriteReg(insts.SReg(2), 1, 0, insts.Uint64ToBytes(1))

		alu.Run(state)

		Expect(state.SCC()).To(Equal(byte(1)))
	})

	It("should run S_CMP_LT_U32", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPC
		state.inst.Opcode = 10
		state.inst.Src0 = insts.NewSRegOperand(0, 0, 1)
		state.inst.Src1 = insts.NewSRegOperand(0, 2, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(1))
		state.WriteReg(insts.SReg(2), 1, 0, insts.Uint64ToBytes(2))

		alu.Run(state)

		Expect(state.SCC()).To(Equal(byte(1)))
	})

	It("should run S_CMP_GE_U32", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPC
		state.inst.Opcode = 9
		state.inst.Src0 = insts.NewSRegOperand(0, 0, 1)
		state.inst.Src1 = insts.NewSRegOperand(0, 2, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(2))
		state.WriteReg(insts.SReg(2), 1, 0, insts.Uint64ToBytes(1))

		alu.Run(state)

		Expect(state.SCC()).To(Equal(byte(1)))
	})

	It("should run S_CMP_LE_U32", func() {
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPC
		state.inst.Opcode = 11
		state.inst.Src0 = insts.NewSRegOperand(0, 0, 1)
		state.inst.Src1 = insts.NewSRegOperand(0, 2, 1)

		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint64ToBytes(1))
		state.WriteReg(insts.SReg(2), 1, 0, insts.Uint64ToBytes(2))

		alu.Run(state)

		Expect(state.SCC()).To(Equal(byte(1)))
	})

	It("should run S_BITCMP0_B32 and S_BITCMP1_B32", func() {
		state.WriteReg(insts.SReg(0), 1, 0, insts.Uint32ToBytes(0x00000055))
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPC
		state.inst.Src0 = insts.NewSRegOperand(0, 0, 1)
		state.inst.Src1 = insts.NewIntOperand(2, 2)

		state.inst.Opcode = 12 // s_bitcmp0_b32: bit 2 is 1 -> SCC=0
		alu.Run(state)
		Expect(state.SCC()).To(Equal(byte(0)))

		state.inst.Opcode = 13 // s_bitcmp1_b32: bit 2 is 1 -> SCC=1
		alu.Run(state)
		Expect(state.SCC()).To(Equal(byte(1)))

		state.inst.Src1 = insts.NewIntOperand(3, 3) // bit 3 is 0
		state.inst.Opcode = 12
		alu.Run(state)
		Expect(state.SCC()).To(Equal(byte(1)))
	})

	It("should run S_BITCMP0_B64 and S_BITCMP1_B64", func() {
		state.WriteReg(insts.SReg(0), 2, 0, insts.Uint64ToBytes(uint64(1)<<41))
		state.inst = insts.NewInst()
		state.inst.FormatType = insts.SOPC
		state.inst.Src0 = insts.NewSRegOperand(0, 0, 2)
		state.inst.Src1 = insts.NewIntOperand(41, 41)

		state.inst.Opcode = 14 // s_bitcmp0_b64
		alu.Run(state)
		Expect(state.SCC()).To(Equal(byte(0)))

		state.inst.Opcode = 15 // s_bitcmp1_b64
		alu.Run(state)
		Expect(state.SCC()).To(Equal(byte(1)))
	})
})
