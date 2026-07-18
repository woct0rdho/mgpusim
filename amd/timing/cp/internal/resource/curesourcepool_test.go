package resource

import (
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/sarchlab/akita/v5/messaging"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/kernels"
)

type fakeDispatchableCU struct {
	port                    messaging.RemotePort
	wfPoolSizes             []int
	vregCounts              []int
	wavefrontSize           int
	sregCount               int
	ldsBytes                int
	sregGranularity         int
	vregGranularity         int
	ldsGranularity          int
	maxLDSPerWorkGroup      int
	maxBarrierWorkGroups    int
	singleWaveBypassBarrier bool
	archType                arch.Type
}

func (cu fakeDispatchableCU) DispatchingPort() messaging.RemotePort { return cu.port }
func (cu fakeDispatchableCU) WfPoolSizes() []int                    { return cu.wfPoolSizes }
func (cu fakeDispatchableCU) VRegCounts() []int                     { return cu.vregCounts }
func (cu fakeDispatchableCU) WavefrontSize() int                    { return cu.wavefrontSize }
func (cu fakeDispatchableCU) SRegCount() int                        { return cu.sregCount }
func (cu fakeDispatchableCU) LDSBytes() int                         { return cu.ldsBytes }
func (cu fakeDispatchableCU) SGPRAllocationGranularity() int        { return cu.sregGranularity }
func (cu fakeDispatchableCU) VGPRAllocationGranularity() int        { return cu.vregGranularity }
func (cu fakeDispatchableCU) LDSAllocationGranularity() int         { return cu.ldsGranularity }
func (cu fakeDispatchableCU) MaxLDSPerWorkGroup() int               { return cu.maxLDSPerWorkGroup }
func (cu fakeDispatchableCU) MaxBarrierWorkGroups() int             { return cu.maxBarrierWorkGroups }
func (cu fakeDispatchableCU) SingleWaveWGBypassBarrier() bool {
	return cu.singleWaveBypassBarrier
}
func (cu fakeDispatchableCU) ArchitectureType() arch.Type { return cu.archType }

var _ = Describe("CUResourcePool", func() {
	It("should size VGPR allocation masks by wavefront size", func() {
		pool := NewCUResourcePool()
		pool.RegisterCU(fakeDispatchableCU{
			wfPoolSizes:   []int{8, 8},
			vregCounts:    []int{16384, 16384},
			wavefrontSize: 32,
			sregCount:     3200,
			ldsBytes:      64 * 1024,
		})

		Expect(pool.cus).To(HaveLen(1))
		cu, ok := pool.cus[0].(*CUResourceImpl)
		Expect(ok).To(BeTrue())
		Expect(cu.wfPoolFreeCount).To(Equal([]int{8, 8}))
		Expect(cu.vregMasks).To(HaveLen(2))
		Expect(cu.vregMasks[0].statusCount(allocStatusFree)).To(Equal(128))
		Expect(cu.vregMasks[1].statusCount(allocStatusFree)).To(Equal(128))
	})

	It("should round CU resource totals up to allocation granularity", func() {
		pool := NewCUResourcePool()
		pool.RegisterCU(fakeDispatchableCU{
			wfPoolSizes:   []int{8},
			vregCounts:    []int{130},
			wavefrontSize: 32,
			sregCount:     106,
			ldsBytes:      257,
		})

		Expect(pool.cus).To(HaveLen(1))
		cu, ok := pool.cus[0].(*CUResourceImpl)
		Expect(ok).To(BeTrue())
		Expect(cu.sregMask.statusCount(allocStatusFree)).To(Equal(7))
		Expect(cu.vregMasks).To(HaveLen(1))
		Expect(cu.vregMasks[0].statusCount(allocStatusFree)).To(Equal(2))
		Expect(cu.ldsMask.statusCount(allocStatusFree)).To(Equal(2))
	})

	It("should cap LDS allocation to 64KB per work-group", func() {
		pool := NewCUResourcePool()
		pool.RegisterCU(fakeDispatchableCU{
			archType:                arch.RDNA35,
			wfPoolSizes:             []int{16, 16, 16, 16},
			vregCounts:              []int{49152, 49152, 49152, 49152},
			wavefrontSize:           32,
			sregCount:               6784,
			ldsBytes:                128 * 1024,
			sregGranularity:         8,
			vregGranularity:         24,
			ldsGranularity:          1024,
			maxLDSPerWorkGroup:      64 * 1024,
			maxBarrierWorkGroups:    32,
			singleWaveBypassBarrier: true,
		})

		Expect(pool.cus).To(HaveLen(1))
		cu, ok := pool.cus[0].(*CUResourceImpl)
		Expect(ok).To(BeTrue())
		Expect(cu.sregGranularity).To(Equal(8))
		Expect(cu.vregGranularity).To(Equal(24))
		Expect(cu.ldsGranularity).To(Equal(1024))
		Expect(cu.maxWGByteSize).To(Equal(64 * 1024))
		Expect(cu.maxBarrierWorkGroups).To(Equal(32))
		Expect(cu.singleWaveWGBypassBarrier).To(BeTrue())
		Expect(cu.ldsMask.statusCount(allocStatusFree)).To(Equal(128))
		Expect(cu.simdAllocationOrder).To(Equal([]int{0, 2, 1, 3}))
	})

	It("should use measured RDNA35 SIMD allocation order", func() {
		pool := NewCUResourcePool()
		pool.RegisterCU(fakeDispatchableCU{
			archType:      arch.RDNA35,
			wfPoolSizes:   []int{16, 16, 16, 16},
			vregCounts:    []int{49152, 49152, 49152, 49152},
			wavefrontSize: 32,
			sregCount:     6784,
			ldsBytes:      128 * 1024,
		})

		cu, ok := pool.cus[0].(*CUResourceImpl)
		Expect(ok).To(BeTrue())

		wg := kernels.NewWorkGroup()
		for i := 0; i < 8; i++ {
			wg.Wavefronts = append(wg.Wavefronts, kernels.NewWavefront())
		}
		wg.CodeObject = &insts.KernelCodeObject{KernelCodeObjectMeta: &insts.KernelCodeObjectMeta{}}

		locations, reserved := cu.ReserveResourceForWG(wg)
		Expect(reserved).To(BeTrue())
		Expect(locations).To(HaveLen(8))

		want := []int{0, 2, 1, 3, 0, 2, 1, 3}
		for i, location := range locations {
			Expect(location.SIMDID).To(Equal(want[i]))
		}
	})

	It("should keep default SIMD allocation order for non-RDNA35", func() {
		pool := NewCUResourcePool()
		pool.RegisterCU(fakeDispatchableCU{
			archType:      arch.GCN3,
			wfPoolSizes:   []int{10, 10, 10, 10},
			vregCounts:    []int{256, 256, 256, 256},
			wavefrontSize: 64,
			sregCount:     3200,
			ldsBytes:      64 * 1024,
		})

		cu, ok := pool.cus[0].(*CUResourceImpl)
		Expect(ok).To(BeTrue())
		Expect(cu.simdAllocationOrder).To(Equal([]int{0, 1, 2, 3}))
	})
})
