package cu

import (
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/kernels"
	"github.com/sarchlab/mgpusim/v5/amd/protocol"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

var _ = Describe("WfDispatcher", func() {
	var (
		cu           *ComputeUnit
		wfDispatcher *WfDispatcherImpl
	)

	BeforeEach(func() {
		cu = newTestComputeUnit("CU", nil)

		sRegFile := NewSimpleRegisterFile(uint64(3200*4), 0)
		cu.SRegFile = sRegFile

		for i := 0; i < 4; i++ {
			vRegFile := NewSimpleRegisterFile(uint64(16384*4), 1024)
			cu.VRegFile = append(cu.VRegFile, vRegFile)
		}

		wfDispatcher = NewWfDispatcher(cu)
	})

	It("should dispatch wavefront", func() {
		rawWf := kernels.NewWavefront()
		rawWG := kernels.NewWorkGroup()
		rawWf.WG = rawWG
		rawWG.SizeX = 256
		rawWG.SizeY = 1
		rawWG.SizeZ = 1
		wfDispatchInfo := protocol.WfDispatchLocation{
			Wavefront:  rawWf,
			SIMDID:     1,
			VGPROffset: 16,
			SGPROffset: 8,
			LDSOffset:  512,
		}

		co := &insts.KernelCodeObject{KernelCodeObjectMeta: &insts.KernelCodeObjectMeta{}}
		co.KernelCodeEntryByteOffset = 256
		packet := new(kernels.HsaKernelDispatchPacket)
		packet.KernelObject = 65536

		wf := wavefront.NewWavefront(rawWf)
		wg := wavefront.NewWorkGroup(rawWG, protocol.MapWGReq{})
		wf.WG = wg
		wf.CodeObject = co
		wf.Packet = packet
		//req := mgpusim.NewDispatchWfReq(nil, cu.ToACE, 10, nil)
		wfDispatcher.DispatchWf(wf, wfDispatchInfo)

		//Expect(len(engine.ScheduledEvent)).To(Equal(1))
		Expect(wf.SIMDID).To(Equal(1))
		Expect(wf.VRegOffset).To(Equal(16))
		Expect(wf.SRegOffset).To(Equal(8))
		Expect(wf.LDSOffset).To(Equal(512))
		Expect(wf.PC()).To(Equal(uint64(65536 + 256)))
	})

	It("should pack V5 work-item IDs into v0", func() {
		rawWf := kernels.NewWavefront(32)
		rawWG := kernels.NewWorkGroup()
		rawWf.WG = rawWG
		rawWG.SizeX = 32
		rawWG.SizeY = 1
		rawWG.SizeZ = 1
		wfd := protocol.WfDispatchLocation{
			Wavefront:  rawWf,
			SIMDID:     0,
			VGPROffset: 0,
			SGPROffset: 0,
			LDSOffset:  0,
		}

		co := &insts.KernelCodeObject{KernelCodeObjectMeta: &insts.KernelCodeObjectMeta{}}
		co.Version = insts.CodeObjectV5
		packet := new(kernels.HsaKernelDispatchPacket)

		wf := wavefront.NewWavefront(rawWf)
		wg := wavefront.NewWorkGroup(rawWG, protocol.MapWGReq{})
		wf.WG = wg
		wf.CodeObject = co
		wf.Packet = packet

		wfDispatcher.DispatchWf(wf, wfd)

		access := RegisterAccess{
			Reg:        insts.VReg(0),
			RegCount:   1,
			LaneID:     7,
			WaveOffset: 0,
			Data:       make([]byte, 4),
		}
		cu.VRegFile[0].Read(access)
		Expect(insts.BytesToUint32(access.Data)).To(Equal(uint32(7)))
	})
})
