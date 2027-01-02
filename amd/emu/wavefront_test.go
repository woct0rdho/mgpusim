package emu

import (
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/kernels"
)

var _ = Describe("Wavefront", func() {
	It("clamps exec to the active wave32 lanes", func() {
		wf := NewWavefront(kernels.NewWavefront(32))

		wf.SetEXEC(^uint64(0))

		Expect(wf.EXEC()).To(Equal(uint64(0xffff_ffff)))
	})

	It("drops EXECHI writes for wave32 kernels", func() {
		wf := NewWavefront(kernels.NewWavefront(32))

		wf.WriteReg(insts.Regs[insts.EXECLO], 1, 0, insts.Uint32ToBytes(0x1234_5678))
		wf.WriteReg(insts.Regs[insts.EXECHI], 1, 0, insts.Uint32ToBytes(0xffff_ffff))

		Expect(wf.EXEC()).To(Equal(uint64(0x1234_5678)))
	})

	It("preserves EXECHI writes for wave64 kernels", func() {
		wf := NewWavefront(kernels.NewWavefront(64))

		wf.WriteReg(insts.Regs[insts.EXECLO], 1, 0, insts.Uint32ToBytes(0x1234_5678))
		wf.WriteReg(insts.Regs[insts.EXECHI], 1, 0, insts.Uint32ToBytes(0x9abc_def0))

		Expect(wf.EXEC()).To(Equal(uint64(0x9abc_def0_1234_5678)))
	})

	It("does not alias VGPR >= 128 across lanes in wave32 kernels", func() {
		wf := NewWavefront(kernels.NewWavefront(32))

		wf.WriteOperand(insts.NewVRegOperand(16, 16, 1), 1, 0xdead_beef)
		wf.WriteOperand(insts.NewVRegOperand(144, 144, 1), 0, 0x1122_3344)
		wf.WriteOperand(insts.NewVRegOperand(255, 255, 1), 31, 0x5566_7788)

		Expect(wf.ReadOperand(insts.NewVRegOperand(16, 16, 1), 1)).To(Equal(uint64(0xdead_beef)))
		Expect(wf.ReadOperand(insts.NewVRegOperand(144, 144, 1), 0)).To(Equal(uint64(0x1122_3344)))
		Expect(wf.ReadOperand(insts.NewVRegOperand(255, 255, 1), 31)).To(Equal(uint64(0x5566_7788)))
	})
})
