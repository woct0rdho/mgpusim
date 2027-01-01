package resource

import (
	"testing"

	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/kernels"
)

func newRDNA35Resource(config CUConfig) *CUResourceImpl {
	state := &CUState{
		FreeWavefronts: []int{16, 16, 16, 16},
		Scalar:         newResourceMask(256),
		LDS:            newResourceMask(128),
		Vector: []Mask{
			newResourceMask(128), newResourceMask(128),
			newResourceMask(128), newResourceMask(128),
		},
		Reserved: make(map[uint64][]WfLocation),
	}
	config.Architecture = arch.RDNA35
	config.LDSCapacity = 128 * 1024
	config.LDSGranularity = 1024
	config.LDSWorkGroupLimit = 64 * 1024
	config.VectorGranularity = 4
	config.ScalarGranularity = 8
	config.SIMDAllocationOrder = []int{0, 2, 1, 3}
	if config.SingleWaveBypass == false {
		config.SingleWaveBypass = true
	}
	if config.BarrierWorkGroupLimit == 0 {
		config.BarrierWorkGroupLimit = 32
	}
	return &CUResourceImpl{config: config, state: func() *CUState { return state }}
}

func newCUModeWorkgroup(id uint64, ldsBytes uint32, waves int) *kernels.WorkGroup {
	wg := kernels.NewWorkGroup(id)
	wg.CodeObject = &insts.KernelCodeObject{
		KernelCodeObjectMeta: &insts.KernelCodeObjectMeta{
			CUWorkgroupMode:      true,
			GroupSegmentByteSize: ldsBytes,
			WIVgprCount:          32,
			WFSgprCount:          16,
		},
	}
	for i := 0; i < waves; i++ {
		wf := kernels.NewWavefront(id + uint64(i) + 1)
		wg.Wavefronts = append(wg.Wavefronts, wf)
	}
	return wg
}

func TestRDNA35CUWorkgroupUsesOneCUHalf(t *testing.T) {
	r := newRDNA35Resource(CUConfig{})
	wg := newCUModeWorkgroup(1, 48*1024, 2)

	locations, ok := r.ReserveResourceForWG(wg)
	if !ok {
		t.Fatal("CU-mode workgroup reservation failed")
	}
	for i, loc := range locations {
		wantSIMD := []int{0, 2}[i]
		if loc.SIMDID != wantSIMD {
			t.Fatalf("wave %d SIMD = %d, want %d", i, loc.SIMDID, wantSIMD)
		}
		if loc.LDSOffset != 0 {
			t.Fatalf("wave %d LDS offset = %d, want 0", i, loc.LDSOffset)
		}
	}

	// A second CU-mode workgroup on the same logical WGP takes the other CU
	// half (SIMD 1/3 and LDS offset 64 KiB), so the two halves run in parallel.
	wg2 := newCUModeWorkgroup(100, 48*1024, 2)
	locations2, ok := r.ReserveResourceForWG(wg2)
	if !ok {
		t.Fatal("second CU-mode reservation failed")
	}
	for i, loc := range locations2 {
		wantSIMD := []int{1, 3}[i]
		if loc.SIMDID != wantSIMD {
			t.Fatalf("second WG wave %d SIMD = %d, want %d", i, loc.SIMDID, wantSIMD)
		}
		if loc.LDSOffset != 64*1024 {
			t.Fatalf("second WG wave %d LDS offset = %d, want %d",
				i, loc.LDSOffset, 64*1024)
		}
	}

	r.FreeResourcesForWG(wg)
	r.FreeResourcesForWG(wg2)
	if r.state().LDS.statusCount(allocStatusFree) != 128 {
		t.Fatalf("LDS not fully freed: %d", r.state().LDS.statusCount(allocStatusFree))
	}
}

func TestRDNA35CUWorkgroupRejectsOver64KiBLDS(t *testing.T) {
	r := newRDNA35Resource(CUConfig{})
	// WGP-mode kernels can allocate up to 64 KiB; CU-mode rejects > 64 KiB
	// because a CU half has only 64 KiB of LDS.
	wg := newCUModeWorkgroup(7, 64*1024+1024, 1)
	if _, ok := r.ReserveResourceForWG(wg); ok {
		t.Fatal("CU-mode workgroup above 64 KiB was accepted")
	}
}

func TestRDNA35WGPWorkgroupStillSpansAllSIMDs(t *testing.T) {
	r := newRDNA35Resource(CUConfig{})
	wg := newCUModeWorkgroup(1, 8*1024, 4)
	wg.CodeObject.CUWorkgroupMode = false
	locations, ok := r.ReserveResourceForWG(wg)
	if !ok {
		t.Fatal("WGP workgroup reservation failed")
	}
	for i, loc := range locations {
		want := []int{0, 2, 1, 3}[i]
		if loc.SIMDID != want {
			t.Fatalf("WGP wave %d SIMD = %d, want %d", i, loc.SIMDID, want)
		}
	}
}

func TestRDNA35FreeWaveVGPRsEarlyReuseAndBalancedSIMDs(t *testing.T) {
	r := newRDNA35Resource(CUConfig{})
	// 16 waves × 256 VGPRs (64 units of 4 VGPRs each) consumes 4*64 = 256 units
	// per SIMD; configure 512 VGPRs/SIMD (128 units) and 128 VGPRs/wave (32 units)
	// so 16 waves exactly fill all 4 SIMDs (4 waves × 32 units = 128 units/SIMD).
	wg1 := newCUModeWorkgroup(10, 16*1024, 16)
	wg1.CodeObject.CUWorkgroupMode = false
	wg1.CodeObject.WIVgprCount = 128
	locs1, ok := r.ReserveResourceForWG(wg1)
	if !ok {
		t.Fatal("first 16-wave VGPR-bound WG failed to reserve")
	}

	// Second identical WG cannot reserve while wg1 holds all VGPRs.
	wg2 := newCUModeWorkgroup(100, 16*1024, 16)
	wg2.CodeObject.CUWorkgroupMode = false
	wg2.CodeObject.WIVgprCount = 128
	if _, ok := r.ReserveResourceForWG(wg2); ok {
		t.Fatal("second VGPR-bound WG should be rejected before MSG_DEALLOC_VGPRS")
	}

	// Early VGPR release via FreeWaveVGPRs (MSG_DEALLOC_VGPRS) frees VGPRs
	// while wg1 still holds its wave slots/LDS, allowing wg2 to co-reside
	// with balanced 4-wave/SIMD distribution.
	for _, wf := range wg1.Wavefronts {
		r.FreeWaveVGPRs(wg1, wf.UID)
	}
	locs2, ok := r.ReserveResourceForWG(wg2)
	if !ok {
		t.Fatal("second WG failed to reserve after FreeWaveVGPRs released wg1 VGPRs")
	}
	var simdCounts [4]int
	for _, loc := range locs2 {
		simdCounts[loc.SIMDID]++
	}
	for s, cnt := range simdCounts {
		if cnt != 4 {
			t.Fatalf("wg2 SIMD %d received %d waves, want balanced 4", s, cnt)
		}
	}

	// Freeing wg1 must not double-free wg2's newly allocated VGPRs.
	_ = locs1
	r.FreeResourcesForWG(wg1)
	for s := 0; s < 4; s++ {
		if got := r.state().Vector[s].statusCount(allocStatusFree); got != 0 {
			t.Fatalf("SIMD %d free VGPR units = %d after wg1 exit, want 0 (wg2 active)", s, got)
		}
	}
	r.FreeResourcesForWG(wg2)
	for s := 0; s < 4; s++ {
		if got := r.state().Vector[s].statusCount(allocStatusFree); got != 128 {
			t.Fatalf("SIMD %d free VGPR units = %d after both WGs exit, want 128", s, got)
		}
	}
}
