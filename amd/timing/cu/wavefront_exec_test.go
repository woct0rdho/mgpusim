package cu

import (
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/kernels"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

var _ = Describe("Timing Wavefront EXEC", func() {
	It("clamps exec to the active wave32 lanes", func() {
		wf := wavefront.NewWavefront(kernels.NewWavefront(32))

		wf.SetEXEC(^uint64(0))

		Expect(wf.EXEC()).To(Equal(uint64(0xffff_ffff)))
	})

	It("drops EXECHI writes for wave32 kernels", func() {
		wf := wavefront.NewWavefront(kernels.NewWavefront(32))
		accessor := &CURegFileAccessor{WF: wf}

		accessor.WriteReg(insts.Regs[insts.EXECLO], 1, 0, 0,
			insts.Uint32ToBytes(0x1234_5678))
		accessor.WriteReg(insts.Regs[insts.EXECHI], 1, 0, 0,
			insts.Uint32ToBytes(0xffff_ffff))

		Expect(wf.EXEC()).To(Equal(uint64(0x1234_5678)))
		Expect(insts.BytesToUint32(
			accessor.ReadReg(insts.Regs[insts.EXECHI], 1, 0, 0),
		)).To(Equal(uint32(0)))
	})

	It("preserves EXECHI writes for wave64 kernels", func() {
		wf := wavefront.NewWavefront(kernels.NewWavefront(64))
		accessor := &CURegFileAccessor{WF: wf}

		accessor.WriteReg(insts.Regs[insts.EXECLO], 1, 0, 0,
			insts.Uint32ToBytes(0x1234_5678))
		accessor.WriteReg(insts.Regs[insts.EXECHI], 1, 0, 0,
			insts.Uint32ToBytes(0x9abc_def0))

		Expect(wf.EXEC()).To(Equal(uint64(0x9abc_def0_1234_5678)))
		Expect(insts.BytesToUint32(
			accessor.ReadReg(insts.Regs[insts.EXECHI], 1, 0, 0),
		)).To(Equal(uint32(0x9abc_def0)))
	})
})
