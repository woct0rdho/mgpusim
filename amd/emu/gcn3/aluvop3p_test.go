package gcn3

import (
	"math"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

var _ = Describe("VOP3P ALU", func() {
	var (
		alu   *ALU
		state *mockInstState
	)

	BeforeEach(func() {
		alu = NewALU(nil)
		state = newMockInstState()
		state.exec = 1
	})

	It("writes mixed FMA half results to the selected destination half", func() {
		copy(state.sRegFile[0:4], insts.Uint32ToBytes(math.Float32bits(2)))
		writeVRegF32ForVOP3PTest(state, 0, 11, 3)
		writeVRegU32ForVOP3PTest(state, 0, 13, 0xabcd0000)

		state.inst = newMixedFMATestInst("v_fma_mixlo_f16", 33, 11, 13)
		alu.Run(state)
		Expect(readVRegU32ForVOP3PTest(state, 0, 13)).To(Equal(uint32(0xabcd4600)))

		writeVRegF32ForVOP3PTest(state, 0, 12, 4)
		state.inst = newMixedFMATestInst("v_fma_mixhi_f16", 34, 12, 13)
		alu.Run(state)
		Expect(readVRegU32ForVOP3PTest(state, 0, 13)).To(Equal(uint32(0x48004600)))
	})

	It("selects half inputs and applies absolute and negate modifiers", func() {
		writeVRegU32ForVOP3PTest(
			state,
			0,
			10,
			uint32(float32ToFloat16(-2))|(uint32(float32ToFloat16(3))<<16),
		)
		writeVRegU32ForVOP3PTest(
			state,
			0,
			11,
			uint32(float32ToFloat16(4))|(uint32(float32ToFloat16(5))<<16),
		)

		inst := insts.NewInst()
		inst.FormatType = insts.VOP3P
		inst.InstName = "v_fma_mix_f32"
		inst.Opcode = 32
		inst.Src0 = insts.NewVRegOperand(0, 10, 1)
		inst.Src1 = insts.NewVRegOperand(1, 11, 1)
		inst.Src2 = insts.NewIntOperand(0, 0)
		inst.Dst = insts.NewVRegOperand(2, 12, 1)
		inst.OpSelHi = 0b111
		inst.OpSel = 0b010
		inst.Src0Abs = true
		inst.Src1Neg = true
		state.inst = inst

		alu.Run(state)

		got := math.Float32frombits(readVRegU32ForVOP3PTest(state, 0, 12))
		Expect(got).To(Equal(float32(-10)))
	})
})

func newMixedFMATestInst(name string, opcode insts.Opcode, src1Reg, dstReg int) *insts.Inst {
	inst := insts.NewInst()
	inst.FormatType = insts.VOP3P
	inst.InstName = name
	inst.Opcode = opcode
	inst.Src0 = insts.NewSRegOperand(0, 0, 1)
	inst.Src1 = insts.NewVRegOperand(1, src1Reg, 1)
	inst.Src2 = insts.NewIntOperand(0, 0)
	inst.Dst = insts.NewVRegOperand(2, dstReg, 1)
	return inst
}

func writeVRegF32ForVOP3PTest(state *mockInstState, lane, reg int, value float32) {
	writeVRegU32ForVOP3PTest(state, lane, reg, math.Float32bits(value))
}

func writeVRegU32ForVOP3PTest(state *mockInstState, lane, reg int, value uint32) {
	offset := lane*256*4 + reg*4
	copy(state.vRegFile[offset:offset+4], insts.Uint32ToBytes(value))
}

func readVRegU32ForVOP3PTest(state *mockInstState, lane, reg int) uint32 {
	offset := lane*256*4 + reg*4
	return insts.BytesToUint32(state.vRegFile[offset : offset+4])
}
