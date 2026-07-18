package cu

import (
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/sarchlab/akita/v5/modeling"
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
		// wave := new(Wavefront)
		bu.toExec = nil
		Expect(bu.CanAcceptWave()).To(BeTrue())
	})

	It("should not allow accepting wavefront if the SIMD is executing an instruction", func() {
		bu.toExec = new(wavefront.Wavefront)
		Expect(bu.CanAcceptWave()).To(BeFalse())
	})

	It("should accept wave", func() {
		wave := new(wavefront.Wavefront)
		inst := wavefront.NewInst(insts.NewInst())
		wave.SetDynamicInst(inst)
		bu.AcceptWave(wave)
		Expect(bu.toExec).To(BeIdenticalTo(wave))
		Expect(bu.cycleLeft).To(Equal(4))
	})

	It("should size execution latency for wave32", func() {
		spec := cu.comp.Spec()
		spec.WavefrontSize = 32
		cu.comp = modeling.NewBuilder[Spec, State, Resources]().
			WithEngine(cu.engine).
			WithFreq(spec.Freq).
			WithSpec(spec).
			Build("CUWave32")
		wave := new(wavefront.Wavefront)
		inst := wavefront.NewInst(insts.NewInst())
		wave.SetDynamicInst(inst)

		bu.AcceptWave(wave)

		Expect(bu.toExec).To(BeIdenticalTo(wave))
		Expect(bu.cycleLeft).To(Equal(2))
	})

	It("should size WMMA execution latency for wave32", func() {
		spec := cu.comp.Spec()
		spec.WavefrontSize = 32
		cu.comp = modeling.NewBuilder[Spec, State, Resources]().
			WithEngine(cu.engine).
			WithFreq(spec.Freq).
			WithSpec(spec).
			Build("CUWave32WMMA")
		wave := new(wavefront.Wavefront)
		inst := wavefront.NewInst(insts.NewInst())
		inst.InstName = "v_wmma_f32_16x16x16_f16"
		inst.ExeUnit = insts.ExeUnitVALU
		wave.SetDynamicInst(inst)

		bu.AcceptWave(wave)

		Expect(bu.toExec).To(BeIdenticalTo(wave))
		Expect(bu.cycleLeft).To(Equal(32))
	})

	It("should add WMMA peer load latency for wave32", func() {
		setTestCUWavefrontSize(cu, 32)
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

		Expect(bu.cycleLeft).To(Equal(32 + wave32WMMAPeerLoadLatency))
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

		bu.toExec = wave
		bu.cycleLeft = 1

		bu.Run()

		Expect(wave.State).To(Equal(wavefront.WfReady))
		Expect(wave.PC()).To(Equal(uint64(0x140)))

		Expect(bu.toExec).To(BeNil())
		Expect(bu.cycleLeft).To(Equal(0))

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

		bu.toExec = wave

		bu.Flush()

		Expect(bu.toExec).To(BeNil())
	})
})
