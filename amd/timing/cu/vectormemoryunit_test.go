package cu

import (
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/sarchlab/akita/v5/mem"
	"github.com/sarchlab/akita/v5/mem/memprotocol"
	"github.com/sarchlab/akita/v5/messaging"
	"github.com/sarchlab/akita/v5/modeling"
	"github.com/sarchlab/akita/v5/queueing"
	"github.com/sarchlab/akita/v5/timing"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/kernels"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

type fakeCoalescer struct {
	toReturn []VectorMemAccessInfo
	received []*wavefront.Wavefront
}

func (c *fakeCoalescer) generateMemTransactions(
	wf *wavefront.Wavefront,
) []VectorMemAccessInfo {
	c.received = append(c.received, wf)
	return c.toReturn
}

func newHotReloadTestWave() *wavefront.Wavefront {
	wave := wavefront.NewWavefront(kernels.NewWavefront())
	inst := wavefront.NewInst(insts.NewInst())
	inst.Format = insts.FormatTable[insts.FLAT]
	inst.Opcode = 23
	inst.InstName = "flat_load_b128"
	inst.ExeUnit = insts.ExeUnitVMem
	inst.Segment = 0
	inst.Dst = insts.NewVRegOperand(0, 20, 4)
	wave.SetDynamicInst(inst)
	wave.State = wavefront.WfRunning
	wave.Scoreboard = newTestScoreboard()
	return wave
}

func newGlobalLoadB128TestTransactions() []VectorMemAccessInfo {
	transactions := make([]VectorMemAccessInfo, 2)
	for i := range transactions {
		transactions[i].Read = &memprotocol.ReadReq{
			MsgMeta: messaging.MsgMeta{
				ID: timing.GetIDGenerator().Generate(),
			},
			Address:        uint64(0x100 + i*64),
			AccessByteSize: 64,
		}
	}
	return transactions
}

var _ = Describe("Vector Memory Unit", func() {

	var (
		cu          *ComputeUnit
		coalescer   *fakeCoalescer
		vecMemUnit  *VectorMemoryUnit
		toVectorMem *fakePort
	)

	BeforeEach(func() {
		engine := newFakeEngine()
		spec := DefaultSpec()
		spec.Timing.VectorMemory.InFlightTransactionLimit = 128
		comp := modeling.NewBuilder[Spec, State, Resources]().
			WithEngine(engine).
			WithFreq(1 * timing.GHz).
			WithSpec(spec).
			WithResources(Resources{
				VectorMemModules: &mem.SinglePortMapper{Port: "VectorMem"},
			}).
			Build("CU")

		cu = &ComputeUnit{
			comp:   comp,
			engine: engine,
			wftime: make(map[uint64]timing.VTimeInPicoSec),
		}

		coalescer = new(fakeCoalescer)
		vecMemUnit = NewVectorMemoryUnit(cu, coalescer)
		toVectorMem = newFakePort("CU.VectorMem")
		cu.ToVectorMem = toVectorMem

		vecMemUnit.instructionPipeline =
			queueing.NewPipeline[vectorMemInst](1, 6)
		vecMemUnit.postInstructionPipelineBuffer =
			queueing.NewBuffer[vectorMemInst]("CU.PostInstBuf", 16)
		vecMemUnit.transactionPipeline =
			queueing.NewPipeline[VectorMemAccessInfo](2, 10)
		vecMemUnit.postTransactionPipelineBuffer =
			queueing.NewBuffer[VectorMemAccessInfo]("CU.PostTransBuf", 8)
	})

	It("should allow accepting wavefront", func() {
		Expect(vecMemUnit.CanAcceptWave()).To(BeTrue())
	})

	It("should not allow accepting wavefront if the instruction pipeline "+
		"entry stage is occupied", func() {
		vecMemUnit.instructionPipeline.Accept(vectorMemInst{})
		Expect(vecMemUnit.CanAcceptWave()).To(BeFalse())
	})

	It("should accept wave", func() {
		wave := new(wavefront.Wavefront)

		vecMemUnit.AcceptWave(wave)

		Expect(vecMemUnit.numInstInFlight).To(Equal(uint64(1)))
		Expect(vecMemUnit.instructionPipeline.Stages()).To(HaveLen(1))
	})

	It("should run flat_load_dword", func() {
		kernelWave := kernels.NewWavefront()
		wave := wavefront.NewWavefront(kernelWave)
		inst := wavefront.NewInst(insts.NewInst())
		inst.Format = insts.FormatTable[insts.FLAT]
		inst.Opcode = 20
		inst.Dst = insts.NewVRegOperand(0, 0, 1)
		wave.SetDynamicInst(inst)
		wave.State = wavefront.WfRunning

		transactions := make([]VectorMemAccessInfo, 4)
		for i := 0; i < 4; i++ {
			read := &memprotocol.ReadReq{
				MsgMeta: messaging.MsgMeta{
					ID: timing.GetIDGenerator().Generate(),
				},
				Address:        0x100,
				AccessByteSize: 4,
			}
			transactions[i].Read = read
		}
		coalescer.toReturn = transactions

		vecMemUnit.postInstructionPipelineBuffer.PushTyped(
			vectorMemInst{wavefront: wave})
		vecMemUnit.numInstInFlight = 1

		madeProgress := vecMemUnit.instToTransaction()

		Expect(madeProgress).To(BeTrue())
		Expect(coalescer.received).To(ContainElement(wave))
		Expect(wave.State).To(Equal(wavefront.WfRunning))
		Expect(wave.OutstandingVectorMemAccess).To(Equal(1))
		Expect(wave.OutstandingScalarMemAccess).To(Equal(1))
		Expect(cu.InFlightVectorMemAccess).To(HaveLen(4))
		Expect(cu.InFlightVectorMemAccess[3].Read.CanWaitForCoalesce).
			To(BeFalse())
		Expect(vecMemUnit.transactionsWaiting).To(HaveLen(4))
		Expect(vecMemUnit.postInstructionPipelineBuffer.Size()).To(Equal(0))
		Expect(vecMemUnit.numInstInFlight).To(Equal(uint64(1)))
	})

	It("should run flat_store_dword", func() {
		kernelWave := kernels.NewWavefront()
		wave := wavefront.NewWavefront(kernelWave)
		inst := wavefront.NewInst(insts.NewInst())
		inst.Format = insts.FormatTable[insts.FLAT]
		inst.Opcode = 28
		inst.Dst = insts.NewVRegOperand(0, 0, 1)
		wave.SetDynamicInst(inst)
		wave.State = wavefront.WfRunning

		transactions := make([]VectorMemAccessInfo, 4)
		for i := 0; i < 4; i++ {
			write := &memprotocol.WriteReq{
				MsgMeta: messaging.MsgMeta{
					ID: timing.GetIDGenerator().Generate(),
				},
				Address: 0x100,
			}
			transactions[i].Write = write
		}
		coalescer.toReturn = transactions

		vecMemUnit.postInstructionPipelineBuffer.PushTyped(
			vectorMemInst{wavefront: wave})
		vecMemUnit.numInstInFlight = 1

		madeProgress := vecMemUnit.instToTransaction()

		Expect(madeProgress).To(BeTrue())
		Expect(wave.State).To(Equal(wavefront.WfRunning))
		Expect(wave.OutstandingVectorMemAccess).To(Equal(1))
		Expect(wave.OutstandingScalarMemAccess).To(Equal(1))
		Expect(cu.InFlightVectorMemAccess).To(HaveLen(4))
		Expect(cu.InFlightVectorMemAccess[3].Write.CanWaitForCoalesce).
			To(BeFalse())
		Expect(vecMemUnit.transactionsWaiting).To(HaveLen(4))
	})

	It("should bypass same-address RDNA35 global_load_b128 reloads", func() {
		wave := newHotReloadTestWave()
		setTestCUArchitecture(cu, arch.RDNA35)

		transactions := newGlobalLoadB128TestTransactions()
		wave.LastGlobalLoadB128Signature = vecMemUnit.globalLoadB128Signature(transactions)
		wave.HasLastGlobalLoadB128Sig = true
		wave.LastVectorLoadDstBase = 20
		wave.LastVectorLoadDstCount = 4
		wave.HasLastVectorLoadDst = true
		coalescer.toReturn = transactions
		vecMemUnit.postInstructionPipelineBuffer.PushTyped(
			vectorMemInst{wavefront: wave})
		vecMemUnit.numInstInFlight = 1

		madeProgress := vecMemUnit.instToTransaction()

		Expect(madeProgress).To(BeTrue())
		Expect(wave.State).To(Equal(wavefront.WfReady))
		Expect(wave.OutstandingVectorMemAccess).To(Equal(0))
		Expect(wave.OutstandingScalarMemAccess).To(Equal(0))
		Expect(cu.InFlightVectorMemAccess).To(BeEmpty())
		Expect(vecMemUnit.transactionsWaiting).To(BeEmpty())
		sb := wave.Scoreboard
		Expect(sb.VGPRLoadBusyUntil[20]).To(Equal(
			cu.comp.Spec().Timing.VectorMemory.GlobalLoadB128HotReloadLatency,
		))
	})

	It("should use a lower ready latency for a recent hot reload", func() {
		wave := newHotReloadTestWave()
		wave.HasLastGlobalLoadB128IssueGap = true
		wave.LastGlobalLoadB128IssueGap = 4
		setTestCUArchitecture(cu, arch.RDNA35)

		transactions := newGlobalLoadB128TestTransactions()
		wave.LastGlobalLoadB128Signature = vecMemUnit.globalLoadB128Signature(transactions)
		wave.HasLastGlobalLoadB128Sig = true
		wave.LastVectorLoadDstBase = 20
		wave.LastVectorLoadDstCount = 4
		wave.HasLastVectorLoadDst = true
		coalescer.toReturn = transactions
		vecMemUnit.postInstructionPipelineBuffer.PushTyped(
			vectorMemInst{wavefront: wave})
		vecMemUnit.numInstInFlight = 1

		madeProgress := vecMemUnit.instToTransaction()

		Expect(madeProgress).To(BeTrue())
		sb := wave.Scoreboard
		Expect(sb.VGPRLoadBusyUntil[20]).To(Equal(
			cu.comp.Spec().Timing.VectorMemory.GlobalLoadB128RecentReloadLatency,
		))
	})

	It("should add transactions to pipeline", func() {
		transactions := make([]VectorMemAccessInfo, 4)
		for i := 0; i < 4; i++ {
			write := &memprotocol.WriteReq{
				MsgMeta: messaging.MsgMeta{
					ID: timing.GetIDGenerator().Generate(),
				},
				Address: 0x100,
			}
			transactions[i].Write = write
			transactions[i].ApplyPenalty = i == 3
		}
		vecMemUnit.transactionsWaiting = transactions

		// The penalty applies only after the last transaction in the group, so
		// this cycle fills both entries of the width-2 pipeline.
		madeProgress := vecMemUnit.instToTransaction()

		Expect(madeProgress).To(BeTrue())
		Expect(vecMemUnit.transactionsWaiting).To(HaveLen(2))
		Expect(vecMemUnit.transactionPipeline.Stages()).To(HaveLen(2))
	})

	It("should send memory access requests", func() {
		inst := wavefront.NewInst(nil)
		loadReq := &memprotocol.ReadReq{
			MsgMeta: messaging.MsgMeta{
				ID:  timing.GetIDGenerator().Generate(),
				Src: cu.ToVectorMem.AsRemote(),
				Dst: "VectorMem",
			},
			Address:        0,
			AccessByteSize: 4,
		}
		trans := VectorMemAccessInfo{
			Read: loadReq,
			Inst: inst,
		}
		vecMemUnit.numTransactionInFlight = 1

		vecMemUnit.postTransactionPipelineBuffer.PushTyped(trans)

		vecMemUnit.sendRequest()

		Expect(toVectorMem.sent).To(HaveLen(1))
		Expect(toVectorMem.sent[0]).To(Equal(*loadReq))
		Expect(vecMemUnit.numTransactionInFlight).To(Equal(uint64(0)))
		Expect(vecMemUnit.postTransactionPipelineBuffer.Size()).To(Equal(0))
	})

	It("should flush the vector memory unit", func() {
		vecMemUnit.numInstInFlight = 1
		vecMemUnit.numTransactionInFlight = 1
		vecMemUnit.transactionsWaiting = append(vecMemUnit.transactionsWaiting,
			VectorMemAccessInfo{})
		vecMemUnit.instructionPipeline.Accept(vectorMemInst{})
		vecMemUnit.postInstructionPipelineBuffer.PushTyped(vectorMemInst{})

		vecMemUnit.Flush()

		Expect(vecMemUnit.numInstInFlight).To(Equal(uint64(0)))
		Expect(vecMemUnit.numTransactionInFlight).To(Equal(uint64(0)))
		Expect(vecMemUnit.transactionsWaiting).To(BeEmpty())
		Expect(vecMemUnit.instructionPipeline.Stages()).To(BeEmpty())
		Expect(vecMemUnit.postInstructionPipelineBuffer.Size()).To(Equal(0))
	})
})
