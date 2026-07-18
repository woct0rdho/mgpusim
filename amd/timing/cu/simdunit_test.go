package cu

import (
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/emu"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

type simdTestALU struct {
	wfExecuted emu.InstEmuState
}

func (alu *simdTestALU) SetLDS([]byte) {}

func (alu *simdTestALU) LDS() []byte {
	return nil
}

func (alu *simdTestALU) Run(wf emu.InstEmuState) {
	alu.wfExecuted = wf
}

func (alu *simdTestALU) ArchName() string {
	return "Mock"
}

var _ = Describe("SIMD Unit", func() {

	var (
		cu   *ComputeUnit
		bu   *SIMDUnit
		alu  *simdTestALU
		name string
	)

	BeforeEach(func() {
		cu = newTestComputeUnit("CU", nil)
		alu = new(simdTestALU)
		name = "simd"
		bu = NewSIMDUnit(cu, name, alu)

	})

	It("should allow accepting wavefront", func() {
		bu.pipelineSlots = nil
		Expect(bu.CanAcceptWave()).To(BeTrue())
	})

	It("should not allow accepting wavefront if the SIMD is executing an instruction", func() {
		bu.pipelineSlots = []*simdPipelineSlot{{wf: new(wavefront.Wavefront)}}
		Expect(bu.CanAcceptWave()).To(BeFalse())
	})

	It("should accept wave", func() {
		wave := new(wavefront.Wavefront)
		inst := wavefront.NewInst(insts.NewInst())
		wave.SetDynamicInst(inst)
		bu.AcceptWave(wave)
		Expect(bu.pipelineSlots).To(HaveLen(1))
		Expect(bu.pipelineSlots[0].wf).To(BeIdenticalTo(wave))
		Expect(bu.pipelineSlots[0].cycleLeft).To(Equal(4))
	})

	It("should size execution latency for RDNA35", func() {
		setTestCUArchitecture(cu, arch.RDNA35)
		wave := new(wavefront.Wavefront)
		inst := wavefront.NewInst(insts.NewInst())
		wave.SetDynamicInst(inst)

		bu.AcceptWave(wave)

		Expect(bu.pipelineSlots[0].wf).To(BeIdenticalTo(wave))
		Expect(bu.pipelineSlots[0].cycleLeft).To(Equal(2))
	})

	It("should size WMMA execution latency for RDNA35", func() {
		setTestCUArchitecture(cu, arch.RDNA35)
		wave := new(wavefront.Wavefront)
		inst := wavefront.NewInst(insts.NewInst())
		inst.InstName = "v_wmma_f32_16x16x16_f16"
		inst.ExeUnit = insts.ExeUnitVALU
		wave.SetDynamicInst(inst)

		bu.AcceptWave(wave)

		Expect(bu.pipelineSlots[0].wf).To(BeIdenticalTo(wave))
		Expect(bu.pipelineSlots[0].cycleLeft).To(Equal(32))
	})

	It("should add WMMA peer load latency for RDNA35", func() {
		setTestCUArchitecture(cu, arch.RDNA35)
		wave := new(wavefront.Wavefront)
		wave.SIMDID = 0
		inst := wavefront.NewInst(insts.NewInst())
		inst.InstName = "v_wmma_f32_16x16x16_f16"
		inst.ExeUnit = insts.ExeUnitVALU
		wave.SetDynamicInst(inst)

		peer := new(wavefront.Wavefront)
		peer.SIMDID = 0
		peer.State = wavefront.WfReady
		peer.SetDynamicInst(wavefront.NewInst(insts.NewInst()))
		peer.DynamicInst().InstName = "flat_load_b128"
		peer.DynamicInst().FormatType = insts.FLAT
		peer.DynamicInst().Opcode = 23
		peer.DynamicInst().ExeUnit = insts.ExeUnitVMem
		cu.WfPools = []*WavefrontPool{NewWavefrontPool(10)}
		cu.WfPools[0].AddWf(wave)
		cu.WfPools[0].AddWf(peer)

		bu.AcceptWave(wave)

		peerLatency := cu.comp.Spec().Timing.VALU.WMMAPeerLoadLatency
		Expect(bu.pipelineSlots[0].cycleLeft).To(Equal(32 + peerLatency))
	})

	It("should run", func() {
		wave := new(wavefront.Wavefront)
		inst := wavefront.NewInst(insts.NewInst())
		inst.FormatType = insts.VOPC
		inst.Src0 = insts.NewVRegOperand(0, 0, 1)
		inst.Src1 = insts.NewVRegOperand(1, 1, 1)
		inst.ByteSize = 4
		wave.InstBuffer = make([]byte, 256)
		wave.InstBufferStartPC = 0x100
		wave.SetDynamicInst(inst)

		wave.SetPC(0x13C)

		wave.State = wavefront.WfRunning

		bu.pipelineSlots = []*simdPipelineSlot{{wf: wave, cycleLeft: 1}}

		bu.Run()

		Expect(wave.State).To(Equal(wavefront.WfReady))
		Expect(wave.PC()).To(Equal(uint64(0x140)))

		Expect(bu.pipelineSlots).To(BeEmpty())

		Expect(alu.wfExecuted).To(BeIdenticalTo(wave))

		Expect(wave.InstBuffer).To(HaveLen(192))

	})

	It("should flush SIMD", func() {
		wave := new(wavefront.Wavefront)
		inst := wavefront.NewInst(insts.NewInst())
		inst.FormatType = insts.VOPC
		inst.Src0 = insts.NewVRegOperand(0, 0, 1)
		inst.Src1 = insts.NewVRegOperand(1, 1, 1)
		inst.ByteSize = 4
		wave.InstBuffer = make([]byte, 256)
		wave.InstBufferStartPC = 0x100
		wave.SetDynamicInst(inst)
		wave.SetPC(0x13C)

		wave.State = wavefront.WfRunning

		bu.pipelineSlots = []*simdPipelineSlot{{wf: wave}}

		bu.Flush()

		Expect(bu.pipelineSlots).To(BeEmpty())
	})
})
