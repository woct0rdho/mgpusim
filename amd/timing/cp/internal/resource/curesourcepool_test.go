package resource

import (
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/sarchlab/akita/v5/messaging"
)

type fakeDispatchableCU struct {
	port          messaging.RemotePort
	wfPoolSizes   []int
	vregCounts    []int
	wavefrontSize int
	sregCount     int
	ldsBytes      int
}

func (cu fakeDispatchableCU) DispatchingPort() messaging.RemotePort { return cu.port }
func (cu fakeDispatchableCU) WfPoolSizes() []int                    { return cu.wfPoolSizes }
func (cu fakeDispatchableCU) VRegCounts() []int                     { return cu.vregCounts }
func (cu fakeDispatchableCU) WavefrontSize() int                    { return cu.wavefrontSize }
func (cu fakeDispatchableCU) SRegCount() int                        { return cu.sregCount }
func (cu fakeDispatchableCU) LDSBytes() int                         { return cu.ldsBytes }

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
})
