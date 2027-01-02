package gfx1151

import (
	"math/bits"
	"path/filepath"
	"testing"

	"github.com/sarchlab/akita/v5/mem"
	"github.com/sarchlab/akita/v5/mem/cache"
	writethroughcache "github.com/sarchlab/akita/v5/mem/cache/writethrough"
	"github.com/sarchlab/akita/v5/mem/simplebankedmemory"
	"github.com/sarchlab/akita/v5/mem/vm"
	"github.com/sarchlab/akita/v5/mem/vm/mmu"
	"github.com/sarchlab/akita/v5/sim"
	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/akita/v5/sim/messaging/twowaybuffered"
	"github.com/sarchlab/akita/v5/sim/modeling"
	"github.com/sarchlab/akita/v5/sim/timing"
	"github.com/sarchlab/mgpusim/v5/amd/timing/cp"
	"github.com/sarchlab/mgpusim/v5/amd/timing/cu"
	"github.com/sarchlab/mgpusim/v5/amd/timing/lineadapter"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wnacache"
)

func buildTestGFX1151Simulation(
	t *testing.T, sclk, fclk timing.Freq,
) *sim.Simulation {
	t.Helper()
	s := sim.MakeBuilder().Build()
	t.Cleanup(func() {
		if err := s.Terminate(); err != nil {
			t.Error(err)
		}
	})

	mmuSpec := mmu.DefaultSpec()
	mmuSpec.Freq = sclk
	mmuSpec.Log2PageSize = 21
	mmuComp := modeling.MakeBuilder[*mmu.Comp](mmuSpec).
		WithSimulation(s).
		WithResources(mmu.Resources{PageTable: vm.NewPageTable(21)}).
		Build("MMU")
	mmuComp.BindPort("Top", twowaybuffered.MakeBuilder().WithSimulation(s).
		WithSpec(twowaybuffered.Spec{IncomingCapacity: 64, OutgoingCapacity: 64}).Build())
	mmuComp.BindPort("Control", twowaybuffered.MakeBuilder().WithSimulation(s).
		WithSpec(twowaybuffered.Spec{IncomingCapacity: 4, OutgoingCapacity: 4}).Build())

	storage := mem.MakeStorageBuilder().WithSimulation(s).
		WithCapacity(64 * mem.MB).Build("GlobalStorage")

	b := MakeBuilder().
		WithSimulation(s).
		WithFreq(sclk).
		WithMALLFreq(fclk).
		WithDramSize(64 * mem.MB).
		WithGlobalStorage(storage).
		WithMMU(mmuComp).
		WithGPUID(1).(Builder).
		WithMemAddrOffset(0).(Builder).
		WithDriverPort("Driver.ToGPUs").(Builder).
		WithRDMAAddressMapper(mem.AddressMapper{
			RangeLow:     0,
			RangeHigh:    64 * mem.MB,
			Fallback:     "HostMem.Top",
			Destinations: []messaging.RemotePort{"GPU0.RDMA.RDMARequestOutside"},
		}).(Builder)

	b.Build("GPU0")
	if err := s.Initialize(); err != nil {
		t.Fatal(err)
	}
	return s
}

type topologyCounts struct {
	cu, l0v, l0vLink, gl1Bank, gl1BankOut, gl1Link int
	l0iLink, glcBypass, glcNT, l0sLink             int
	l2Input, l2, mallIface, mallFab                int
	mall, dram                                     int
}

func recordWriteThroughCache(
	t *testing.T, comp *writethroughcache.Comp, sclk timing.Freq, counts *topologyCounts,
) {
	t.Helper()
	isL0V := comp.Spec.ByteSize() == 32*mem.KB && comp.Spec.NumWays == 32 &&
		comp.Spec.WritePolicy == writethroughcache.WritePolicyWriteEvict
	if isL0V {
		counts.l0v++
		if comp.Spec.SetIndexing.Mapping != cache.SetMappingXOR || len(comp.Spec.SetXORMasks) != 3 {
			t.Fatalf("%s expected 3-bit GF(2) XOR indexing (8 sets x 32 ways), got %+v (%d masks)",
				comp.Name(), comp.Spec.SetIndexing, len(comp.Spec.SetXORMasks))
		}
		return
	}
	if comp.Spec.ByteSize() == 64*mem.KB && comp.Spec.BankLatency == gl1BankLatency {
		counts.gl1Bank++
		if comp.Spec.Freq != sclk || !comp.Spec.DiscardNonTemporalFills {
			t.Fatalf("%s unexpected GL1 bank spec: freq=%v discardNT=%v",
				comp.Name(), comp.Spec.Freq, comp.Spec.DiscardNonTemporalFills)
		}
	}
}

func recordWriteBackCache(
	t *testing.T, comp *wnacache.Comp, sclk, fclk timing.Freq, counts *topologyCounts,
) {
	t.Helper()
	if comp.Spec.ByteSize() == 256*mem.KB && comp.Spec.BankLatency == gl2BankLatency {
		counts.l2++
		if comp.Spec.Freq != sclk || !comp.Spec.InsertNonTemporalAtLRU || !comp.Spec.SublineWriteAllocate {
			t.Fatalf("%s unexpected GL2 spec: freq=%v insertLRU=%v sublineAlloc=%v",
				comp.Name(), comp.Spec.Freq, comp.Spec.InsertNonTemporalAtLRU, comp.Spec.SublineWriteAllocate)
		}
		return
	}
	if comp.Spec.ByteSize() == 2*mem.MB && comp.Spec.BankLatency == mallBankLatency {
		counts.mall++
		if comp.Spec.Freq != fclk || comp.Spec.Log2BlockSize != log2MALLLineSize ||
			!comp.Spec.InsertNonTemporalAtLRU || !comp.Spec.SublineWriteAllocate {
			t.Fatalf("%s unexpected MALL spec: freq=%v log2Block=%d insertLRU=%v sublineAlloc=%v",
				comp.Name(), comp.Spec.Freq, comp.Spec.Log2BlockSize, comp.Spec.InsertNonTemporalAtLRU,
				comp.Spec.SublineWriteAllocate)
		}
	}
}

func recordLineAdapter(
	t *testing.T, comp *lineadapter.Comp, sclk, fclk timing.Freq, counts *topologyCounts,
) {
	t.Helper()
	sp := comp.Spec
	if recordGL1LineAdapter(t, comp.Name(), sp, sclk, counts) {
		return
	}
	switch {
	case sp.WriteBeatBytes == 64 && sp.ReadBeatBytes == 0 && sp.LowerLineBytes == 128:
		counts.l2Input++
	case sp.Latency == mallInterfaceLatency && sp.LowerLineBytes == 128 && sp.ReadBeatBytes == 64:
		counts.mallIface++
		if sp.Freq != sclk {
			t.Fatalf("%s freq = %v, want %v", comp.Name(), sp.Freq, sclk)
		}
	case sp.Latency == mallFabricLatency && sp.LowerLineBytes == 64 && sp.WriteHeaderCycles == 1:
		counts.mallFab++
		if sp.Freq != fclk {
			t.Fatalf("%s freq = %v, want %v", comp.Name(), sp.Freq, fclk)
		}
	}
}

func recordGL1LineAdapter(
	t *testing.T, name string, sp lineadapter.Spec, sclk timing.Freq, counts *topologyCounts,
) bool {
	t.Helper()
	switch {
	case sp.Width == 1 && sp.LowerLineBytes == 128 && sp.WriteBeatBytes == 0 && sp.MinWriteCycles == 0 && sp.Latency == 0:
		counts.l0vLink++
	case sp.Width == 4 && sp.WriteWidth == 1 && sp.LowerLineBytes == 128 && sp.MinWriteCycles == 2 && sp.Latency == 0:
		counts.gl1BankOut++
	case sp.Width == 2 && sp.WriteWidth == 2 && sp.WriteSectorBytes == 64 && sp.Latency == gl1LinkLatency:
		counts.gl1Link++
		if sp.Freq != sclk {
			t.Fatalf("%s freq = %v, want %v", name, sp.Freq, sclk)
		}
	case sp.Width == 8 && sp.LowerLineBytes == 128 && sp.Latency == l0iLinkLatency:
		counts.l0iLink++
	case sp.Latency == glcBypassLatency && !sp.ForceNonTemporal:
		counts.glcBypass++
	case sp.Latency == glcBypassLatency && sp.ForceNonTemporal:
		counts.glcNT++
	case sp.Latency == l0sMissLinkLatency:
		counts.l0sLink++
	default:
		return false
	}
	return true
}

func TestGFX1151FiveTierTopologyAndClockDomains(t *testing.T) {
	sclk := 2500 * timing.MHz
	fclk := 1660 * timing.MHz
	s := buildTestGFX1151Simulation(t, sclk, fclk)

	var counts topologyCounts
	for _, c := range s.Components() {
		switch comp := c.(type) {
		case *cu.Comp:
			counts.cu++
			if comp.Spec.Freq != sclk ||
				comp.Spec.L1VControlPorts[0] == "" || comp.Spec.L1VControlPorts[1] == "" {
				t.Fatalf("%s unexpected CU spec: freq=%v ctrl=%v",
					comp.Name(), comp.Spec.Freq, comp.Spec.L1VControlPorts)
			}
		case *writethroughcache.Comp:
			recordWriteThroughCache(t, comp, sclk, &counts)
		case *wnacache.Comp:
			recordWriteBackCache(t, comp, sclk, fclk, &counts)
		case *simplebankedmemory.Comp:
			counts.dram++
			if comp.Spec.Freq != defaultDRAMFreq || comp.Spec.BankPipelineDepth != dramPipelineDepth {
				t.Fatalf("%s unexpected DRAM spec: freq=%v depth=%d",
					comp.Name(), comp.Spec.Freq, comp.Spec.BankPipelineDepth)
			}
		case *lineadapter.Comp:
			recordLineAdapter(t, comp, sclk, fclk, &counts)
		}
	}

	checks := []struct {
		name      string
		got, want int
	}{
		{"WGPs", counts.cu, 20},
		{"L0V caches", counts.l0v, 40},
		{"L0V links", counts.l0vLink, 40},
		{"GL1 banks", counts.gl1Bank, 16},
		{"GL1 bank outputs", counts.gl1BankOut, 16},
		{"GL1->GL2 links", counts.gl1Link, 4},
		{"L0I->GL2 links", counts.l0iLink, 4},
		{"GLC bypasses", counts.glcBypass, 4},
		{"GLC+DLC bypasses", counts.glcNT, 4},
		{"L0S links", counts.l0sLink, 4},
		{"L2 inputs", counts.l2Input, 8},
		{"GL2 slices", counts.l2, 8},
		{"MALL interfaces", counts.mallIface, 8},
		{"MALL fabrics", counts.mallFab, 8},
		{"MALL slices", counts.mall, 16},
		{"DRAM channels", counts.dram, 16},
	}
	for _, tc := range checks {
		if tc.got != tc.want {
			t.Errorf("%s count = %d, want %d", tc.name, tc.got, tc.want)
		}
	}
}

func xorSetIndex(blockID uint64, masks []uint64) int {
	set := 0
	for bit, mask := range masks {
		if bits.OnesCount64(blockID&mask)&1 != 0 {
			set |= 1 << bit
		}
	}
	return set
}

func TestPrimitiveSetXORMasksPowerOfTwoStrideDistribution(t *testing.T) {
	// L0V: 8 sets × 32 ways (3-bit XOR), 128 B lines. Every power-of-two stride
	// from 128 B through 1 MiB must distribute 256 accesses evenly (32 per set).
	idx, masks := primitiveSetXORMasks(8, 63-7)
	if idx.Mapping != cache.SetMappingXOR || len(masks) != 3 {
		t.Fatalf("L0V indexing = %+v, masks=%d; want SetMappingXOR, 3", idx, len(masks))
	}
	for _, strideBytes := range []uint64{128, 4096, 16384, 65536, 262144, 1048576} {
		var counts [8]int
		for i := range 256 {
			blockID := (uint64(i) * strideBytes) >> 7
			counts[xorSetIndex(blockID, masks)]++
		}
		for s, cnt := range counts {
			if cnt != 32 {
				t.Fatalf("L0V stride %d B: set %d received %d lines, want 32", strideBytes, s, cnt)
			}
		}
	}

	// GL2: 8 slices at 256 B interleave (fixed block bits 1..3), 128 sets/slice.
	fixed := fixedInterleaveBits(8, 256, 7)
	if len(fixed) != 3 || fixed[0] != 1 || fixed[1] != 2 || fixed[2] != 3 {
		t.Fatalf("GL2 fixed interleave bits = %v, want [1 2 3]", fixed)
	}
	gl2Idx, gl2Masks := primitiveSetXORMasks(128, 63-7, fixed...)
	if gl2Idx.Mapping != cache.SetMappingXOR || len(gl2Masks) != 7 {
		t.Fatalf("GL2 indexing = %+v, masks=%d; want SetMappingXOR, 7", gl2Idx, len(gl2Masks))
	}
	// Striding by 2 KiB stays on slice 0 (fixed bits constant) and visits
	// consecutive non-fixed block bits; 128 accesses must hit every GL2 set once.
	var gl2Counts [128]int
	for i := range 128 {
		blockID := (uint64(i) * 2048) >> 7
		gl2Counts[xorSetIndex(blockID, gl2Masks)]++
	}
	for s, cnt := range gl2Counts {
		if cnt != 1 {
			t.Fatalf("GL2 slice-0 2 KiB stride: set %d received %d lines, want 1", s, cnt)
		}
	}
}

func TestGFX1151SaveAndLoadCheckpoint(t *testing.T) {
	path := filepath.Join(t.TempDir(), "gfx1151.zip")
	s1 := buildTestGFX1151Simulation(t, defaultSCLKFreq, defaultMALLFreq)
	if err := s1.SaveCheckpoint(path); err != nil {
		t.Fatalf("SaveCheckpoint failed: %v", err)
	}

	s2 := buildTestGFX1151Simulation(t, defaultSCLKFreq, defaultMALLFreq)
	if err := s2.LoadCheckpoint(path); err != nil {
		t.Fatalf("LoadCheckpoint failed: %v", err)
	}
}

func TestGFX1151DualClockCPAndSEGroupedTopology(t *testing.T) {
	for _, sclk := range []timing.Freq{1500 * timing.MHz, 2500 * timing.MHz} {
		s := buildTestGFX1151Simulation(t, sclk, defaultMALLFreq)
		var cpComp *cp.Comp
		for _, c := range s.Components() {
			if comp, ok := c.(*cp.Comp); ok {
				cpComp = comp
			}
		}
		if cpComp == nil {
			t.Fatal("missing CP component")
		}
		sp := cpComp.Spec
		if sp.Alg != "per-die" || sp.NumDies != 2 ||
			sp.WavefrontDispatchCycles != 1 || sp.WavefrontsPerDispatchPeriod != 1 ||
			sp.MinWorkGroupDispatchCycles != 2 {
			t.Fatalf("sclk=%v unexpected 2-SE SPI dispatch spec: %+v", sclk, sp)
		}
		wantLaunch := sclkCyclesFromMixed(cpLaunchFixedNS, cpLaunchSCLKCycles, sclk)
		wantComplete := sclkCyclesFromMixed(cpCompleteFixedNS, cpCompleteSCLKCycles, sclk)
		if sp.ConstantKernelLaunchOverhead != wantLaunch ||
			sp.SubsequentKernelLaunchOverhead != wantLaunch ||
			sp.ConstantKernelOverhead != wantComplete ||
			sp.KernelFloorCycles != 0 {
			t.Fatalf("sclk=%v CP overheads = (launch=%d sub=%d complete=%d floor=%d), want (%d,%d,%d,0)",
				sclk, sp.ConstantKernelLaunchOverhead, sp.SubsequentKernelLaunchOverhead,
				sp.ConstantKernelOverhead, sp.KernelFloorCycles,
				wantLaunch, wantLaunch, wantComplete)
		}
	}
}
