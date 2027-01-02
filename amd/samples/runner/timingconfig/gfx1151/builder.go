// Package gfx1151 contains the configuration of GPUs of the Radeon 8060S
// (gfx1151, RDNA 3.5) generation.
package gfx1151

import (
	"fmt"
	"math"
	"math/bits"

	"github.com/sarchlab/akita/v5/mem"
	"github.com/sarchlab/akita/v5/mem/cache"
	writethroughcache "github.com/sarchlab/akita/v5/mem/cache/writethrough"
	"github.com/sarchlab/akita/v5/mem/datamover"
	"github.com/sarchlab/akita/v5/mem/simplebankedmemory"
	"github.com/sarchlab/akita/v5/mem/vm/mmu"
	"github.com/sarchlab/akita/v5/mem/vm/pagetablemmu"
	"github.com/sarchlab/akita/v5/mem/vm/tlb"
	monitoring2 "github.com/sarchlab/akita/v5/monitoring"
	simulation "github.com/sarchlab/akita/v5/sim"
	"github.com/sarchlab/akita/v5/sim/messaging"
	directconnection "github.com/sarchlab/akita/v5/sim/messaging/direct"
	"github.com/sarchlab/akita/v5/sim/messaging/twowaybuffered"
	"github.com/sarchlab/akita/v5/sim/modeling"
	"github.com/sarchlab/akita/v5/sim/queueing"
	"github.com/sarchlab/akita/v5/sim/timing"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/samples/runner/timingconfig/gpubuilder"
	"github.com/sarchlab/mgpusim/v5/amd/samples/runner/timingconfig/shaderarray"
	"github.com/sarchlab/mgpusim/v5/amd/sampling"
	"github.com/sarchlab/mgpusim/v5/amd/timing/cp"
	"github.com/sarchlab/mgpusim/v5/amd/timing/cu"
	"github.com/sarchlab/mgpusim/v5/amd/timing/fairconn"
	"github.com/sarchlab/mgpusim/v5/amd/timing/lineadapter"
	"github.com/sarchlab/mgpusim/v5/amd/timing/rdma"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wnacache"
)

// Port buffer sizes and physical topology constants for Radeon 8060S (gfx1151).
const (
	cpPortBufSize      = 4096
	rdmaPortBufSize    = 128
	dramTopPortBufSize = 1024
	l2TLBPortBufSize   = 1024
	ctrlPortBufSize    = 1
	l0vLinkPortBufSize = 16
	gl1PortBufSize     = 16
	gl1LinkPortBufSize = 64
	l2CachePortBufSize = 64
	mallPortBufSize    = 64

	// Physical topology: 2 SE × 2 SA = 4 Shader Arrays, 5 WGPs/SA, 4 GL1 banks/SA.
	numPhysShaderArrays = 4
	gl1BanksPerSA       = 4
	gl1SizePerSA        = 256 * mem.KB
	gl1BankInterleaveB  = 256 // addr[9:8] selects GL1 bank 0..3
	log2MALLLineSize    = 6   // 64 B MALL and LPDDR5X service lines

	// Default multi-clock domains calibrated from cache-hierarchy-bw-probe and
	// mm-fp16 stride sweeps at 1500 MHz and 2500 MHz SCLK:
	//   - SCLK: 1500 MHz default (overridable via WithFreq / -gfx1151-sclk-mhz).
	//   - MALL (FCLK): 2133 MHz across 16 × 2 MiB slices interleaved at 256 B
	//     (addr[11:8], 16 × 32 B × 2133 MHz = 1092 GB/s vs 1079–1123 GB/s HW).
	//   - DRAM (LPDDR5X-8000): 16 × 16-bit subchannels at 230 MHz effective
	//     64 B service rate (16 × 64 B × 230 MHz = 235.5 GB/s vs 235–241 GB/s
	//     HW, saturating at S=4096 B = 16 × 256 B stride, independent of SCLK).
	defaultSCLKFreq = 1500 * timing.MHz
	defaultMALLFreq = 2133 * timing.MHz
	defaultDRAMFreq = 230 * timing.MHz

	// Silicon-calibrated primitive tier bank/link latencies:
	//   L0V -> GL1 -> GL2 -> MALL -> LPDDR5X
	//   75.9 / 122.9 / 217.2 / 346.7..367 / 515.6 SCLK cy @ 1500 MHz
	//   75.9 / 122.9 / 217.2 / 390.0 / 658.3 SCLK cy @ 2500 MHz
	// GL2 latency splits into the 37-cy GL1->GL2 crossbar link (1-cy BankOut
	// hop + 36-cy GL1Link) plus the 50-cy GL2 bank access (L2Cache). L0I
	// fetches bypass GL1 allocation while crossing the 37-cy SA<->GL2 link
	// (1-cy hop + 36-cy L0ILink) with 256 B (even+odd) pair prefetch, matching
	// fp65536 ATT (144-cy even GL2 miss + 47-cy odd L0I hit).
	// MALL FCLK latency splits into the 75-FCLK-cy (35.2 ns) GCEA<->SDF fabric
	// crossing (8 FCLK MALLFabric bridges with shared 64 B/FCLK-cy R+W data
	// port and 1-cycle write header, splitting on addr[11] into 16 × 2 MiB
	// MALL slices) plus the 12-FCLK-cy (5.6 ns) MALL SRAM bank access, so DRAM
	// fills/evictions only pay the SRAM bank latency once per access.
	gl1BankLatency            = 40
	gl1LinkLatency            = 35
	l0iLinkLatency            = 36
	l0iPairPrefetchHitLatency = 16
	gl2BankLatency            = 50
	glcBypassLatency          = 82
	l0sMissLinkLatency        = 9
	mallInterfaceLatency      = 65
	mallFabricLatency         = 75
	mallBankLatency           = 12
	dramPipelineDepth         = 21

	// Dual-clock CP/MEC kernel dispatch overheads calibrated from uninstrumented
	// hipEvent empty-kernel sweeps at 1500 MHz and 2500 MHz SCLK (Study 1):
	//   - Launch + completion (gx=1..2560, after subtracting 2-SE SPI wave
	//     dispatch and ~30 cy empty s_endpgm round-trip): 900 ns fixed
	//     (off-SCLK MEC/doorbell) + 2520 SCLK cycles, split evenly between
	//     pre-dispatch launch setup and post-WG completion drain (~2600 ns @
	//     1500 MHz, ~1920 ns @ 2500 MHz on gx=1; matches gx=1..2560 across
	//     wg=32,128,256 without an artificial floor).
	cpLaunchFixedNS      = 450.0
	cpLaunchSCLKCycles   = 1260
	cpCompleteFixedNS    = 450.0
	cpCompleteSCLKCycles = 1260
	cpFloorFixedNS       = 0.0
	cpFloorSCLKCycles    = 0
)

// Builder builds a hardware platform for timing simulation.
type Builder struct {
	sampler    *sampling.SampledEngine
	simulation *simulation.Simulation
	monitor    *monitoring2.Monitor

	gpuID                          uint64
	name                           string
	freq                           timing.Freq
	mallFreq                       timing.Freq
	dramFreq                       timing.Freq
	numCUPerShaderArray            int
	numShaderArray                 int
	l2CacheSize                    uint64
	mallCacheSize                  uint64
	numMemoryBank                  int
	log2CacheLineSize              uint64
	log2PageSize                   uint64
	log2MemoryBankInterleavingSize uint64
	memAddrOffset                  uint64
	dramSize                       uint64
	globalStorage                  *mem.Storage
	translation                    messaging.RemotePort
	walkerSpec                     *pagetablemmu.Spec
	walker                         *pagetablemmu.Comp
	rdmaAddressMapper              mem.AddressMapper
	driverPort                     messaging.RemotePort
	pageMigration                  gpubuilder.PageMigrationConfig

	gpu                *gpubuilder.GPU
	cp                 *cp.Comp
	rdmaEngine         *rdma.Comp
	hostMover          *datamover.Comp
	dataMover          *datamover.Comp
	sas                []*shaderarray.ShaderArray
	saPhysIdx          []int
	l0vLinks           [][]*lineadapter.Comp
	gl1Banks           [numPhysShaderArrays][]*writethroughcache.Comp
	gl1BankOuts        [numPhysShaderArrays][]*lineadapter.Comp
	gl1Links           [numPhysShaderArrays]*lineadapter.Comp
	l0iLinks           [numPhysShaderArrays]*lineadapter.Comp
	glcBypasses        [numPhysShaderArrays]*lineadapter.Comp
	glcNTBypasses      [numPhysShaderArrays]*lineadapter.Comp
	l0sLinks           [numPhysShaderArrays]*lineadapter.Comp
	gl1Mappers         [numPhysShaderArrays]mem.AddressMapper
	l0iMappers         [numPhysShaderArrays]mem.AddressMapper
	glcMappers         [numPhysShaderArrays]mem.AddressMapper
	glcNTMappers       [numPhysShaderArrays]mem.AddressMapper
	l0sMappers         [numPhysShaderArrays]mem.AddressMapper
	gl2Inputs          []*lineadapter.Comp
	l2Caches           []*wnacache.Comp
	mallInterfaces     []*lineadapter.Comp
	mallFabrics        []*lineadapter.Comp
	malls              []*wnacache.Comp
	l2TLBs             []*tlb.Comp
	drams              []*simplebankedmemory.Comp
	internalConn       *directconnection.Connection
	gl2AddressMapper   *mem.AddressMapper
	gl2DirectMapper    *mem.AddressMapper
	mallAddressMapper  *mem.AddressMapper
	l1TLBAddressMapper *mem.AddressMapper
}

// WithSampler shares the simulation's recoverable wavefront sampling state.
func (b Builder) WithSampler(s *sampling.SampledEngine) Builder { b.sampler = s; return b }

// MakeBuilder creates a new builder.
func MakeBuilder() Builder {
	return Builder{
		freq:                           defaultSCLKFreq,
		mallFreq:                       defaultMALLFreq,
		dramFreq:                       defaultDRAMFreq,
		numCUPerShaderArray:            arch.RDNA35Config.TimingNumCUPerShaderArray,
		numShaderArray:                 arch.RDNA35Config.TimingNumShaderArrays,
		l2CacheSize:                    2 * mem.MB,
		mallCacheSize:                  32 * mem.MB,
		numMemoryBank:                  8,
		log2CacheLineSize:              7,
		log2PageSize:                   21,
		log2MemoryBankInterleavingSize: 8, // 256 B interleave: addr[10:8] across 8 slices
		memAddrOffset:                  0,
		dramSize:                       4 * mem.GB,
	}
}

// WithMonitor sets the optional dispatch progress monitor.
func (b Builder) WithMonitor(m *monitoring2.Monitor) Builder { b.monitor = m; return b }

// WithSimulation sets the simulation to use.
func (b Builder) WithSimulation(sim *simulation.Simulation) Builder {
	b.simulation = sim
	return b
}

// WithGPUID sets the GPU ID to use.
func (b Builder) WithGPUID(id uint64) gpubuilder.GPUBuilder {
	b.gpuID = id
	return b
}

// WithFreq sets the shader clock (SCLK) frequency of the GPU. MALL (FCLK) and
// LPDDR5X DRAM remain in their fixed off-SCLK clock domains.
func (b Builder) WithFreq(freq timing.Freq) Builder {
	b.freq = freq
	return b
}

// WithMALLFreq sets the Infinity Fabric / MALL (FCLK) frequency of the GPU
// (default 2133 MHz sustained; ~1600 MHz under low-traffic single-WGP DPM).
func (b Builder) WithMALLFreq(freq timing.Freq) Builder {
	b.mallFreq = freq
	return b
}

// WithLog2MemoryBankInterleavingSize sets the log2 memory bank interleaving
// size.
func (b Builder) WithLog2MemoryBankInterleavingSize(size uint64) Builder {
	b.log2MemoryBankInterleavingSize = size
	return b
}

// WithLog2CacheLineSize sets the log2 cache line size.
func (b Builder) WithLog2CacheLineSize(size uint64) Builder {
	b.log2CacheLineSize = size
	return b
}

// WithLog2PageSize sets the log2 page size.
func (b Builder) WithLog2PageSize(size uint64) Builder {
	b.log2PageSize = size
	return b
}

// WithMemAddrOffset sets the memory address offset.
func (b Builder) WithMemAddrOffset(offset uint64) gpubuilder.GPUBuilder {
	b.memAddrOffset = offset
	return b
}

// WithNumCUPerShaderArray sets the number of CUs per shader array.
func (b Builder) WithNumCUPerShaderArray(numCUPerShaderArray int) Builder {
	b.numCUPerShaderArray = numCUPerShaderArray
	return b
}

// WithNumShaderArray sets the number of logical WGP arrays.
func (b Builder) WithNumShaderArray(numShaderArray int) Builder {
	b.numShaderArray = numShaderArray
	return b
}

// WithL2CacheSize sets the size of the L2 cache.
func (b Builder) WithL2CacheSize(size uint64) Builder {
	b.l2CacheSize = size
	return b
}

// WithMALLCacheSize sets the size of the MALL (Infinity Cache).
func (b Builder) WithMALLCacheSize(size uint64) Builder {
	b.mallCacheSize = size
	return b
}

// WithNumMemoryBank sets the number of GL2/MALL/DRAM slices.
func (b Builder) WithNumMemoryBank(numMemoryBank int) Builder {
	b.numMemoryBank = numMemoryBank
	return b
}

// WithDramSize sets the size of the DRAM.
func (b Builder) WithDramSize(size uint64) Builder {
	b.dramSize = size
	return b
}

// WithMMU sets the MMU that can provide the ultimate address translation.
func (b Builder) WithMMU(mmu *mmu.Comp) Builder {
	b.walkerSpec = nil
	b.translation = mmu.Ports.Top.AsRemote()
	return b
}

// WithPageTableMMU builds a local walker whose PTE requests use this GPU's
// ordinary L2 banks. The platform configures its pool and fault handler.
func (b Builder) WithPageTableMMU(spec pagetablemmu.Spec) Builder {
	b.walkerSpec = &spec
	return b
}

// WithGlobalStorage sets the global storage that backs the memories of all
// the devices.
func (b Builder) WithGlobalStorage(
	globalStorage *mem.Storage,
) Builder {
	b.globalStorage = globalStorage
	return b
}

// WithRDMAAddressMapper sets the RDMA address mapper.
func (b Builder) WithRDMAAddressMapper(
	mapper mem.AddressMapper,
) gpubuilder.GPUBuilder {
	b.rdmaAddressMapper = mapper
	return b
}

// WithDriverPort sets the driver port that the command processor responds
// to.
func (b Builder) WithDriverPort(
	port messaging.RemotePort,
) gpubuilder.GPUBuilder {
	b.driverPort = port
	return b
}

// WithPageMigration sets how the GPU takes part in page migration: the
// access counters of its RDMA engine and its data mover. It is optional: a
// GPU that is built without it counts nothing and has no data mover.
func (b Builder) WithPageMigration(
	cfg gpubuilder.PageMigrationConfig,
) gpubuilder.GPUBuilder {
	b.pageMigration = cfg
	return b
}

// Build builds the hardware platform.
func (b Builder) Build(name string) *gpubuilder.GPU {
	b.name = name
	if b.mallFreq == 0 {
		b.mallFreq = defaultMALLFreq
	}
	if b.dramFreq == 0 {
		b.dramFreq = defaultDRAMFreq
	}
	if b.mallCacheSize == 0 {
		b.mallCacheSize = 32 * mem.MB
	}

	b.gl2AddressMapper = &mem.AddressMapper{
		InterleavingSize: 1 << b.log2MemoryBankInterleavingSize,
		RangeLow:         b.memAddrOffset,
		RangeHigh:        b.memAddrOffset + b.dramSize,
		Fallback:         messaging.RemotePort(b.name + ".RDMA.RDMARequestInside"),
	}
	b.gl2DirectMapper = &mem.AddressMapper{
		InterleavingSize: 1 << b.log2MemoryBankInterleavingSize,
	}
	b.mallAddressMapper = &mem.AddressMapper{
		InterleavingSize: 1 << b.log2MemoryBankInterleavingSize,
	}
	b.l1TLBAddressMapper = &mem.AddressMapper{}

	// Build bottom-up so every downstream address mapper is fully populated
	// before upper tiers snapshot it into their Spec.
	b.buildDRAMControllers()
	b.buildMALL()
	b.buildMALLInterfaces()
	b.buildL2Caches()
	b.buildGL1Caches()
	b.buildHostMover()
	b.buildDataMover()
	b.buildRDMAEngine()
	if b.walkerSpec != nil {
		spec := *b.walkerSpec
		spec.Memory = *b.gl2DirectMapper
		spec.Log2PageSize = uint(b.log2PageSize)
		b.walker = gpubuilder.BuildLocalPageTableMMU(b.simulation, name+".GMMU", spec, b.log2CacheLineSize)
		b.translation = b.walker.Ports.Top.AsRemote()
	}
	b.buildL2TLB()
	b.buildSAs()
	b.buildCP()

	b.connectCP()
	b.connectL2AndMALLAndDRAM()
	b.connectGL1AndGL2()
	b.connectL0AndGL1()
	b.connectL1TLBToL2TLB()

	b.populateGPU()

	return b.gpu
}

// buildPort creates a port instance for a declared port and assigns it to
// the component.
func (b *Builder) buildPort(
	comp interface{ BindPort(string, messaging.Port) },
	name string,
	bufSize int,
) messaging.Port {
	port := twowaybuffered.MakeBuilder().
		WithSimulation(b.simulation).
		WithSpec(twowaybuffered.Spec{IncomingCapacity: bufSize, OutgoingCapacity: bufSize}).
		Build()
	comp.BindPort(name, port)

	return port
}

// primitiveSetXORMasks builds hardware-style GF(2) primitive-polynomial XOR
// set masks across all varying cache-line bit positions in [0, maxBit],
// skipping any bit positions fixed by upstream bank/slice interleaving. Every
// nBits consecutive non-fixed address bits are linearly independent, matching
// silicon's conflict-free power-of-two stride behavior (l0v_assoc_and_tlb).
func primitiveSetXORMasks(numSets, maxBit int, fixedBits ...int) (cache.SetIndexing, []uint64) {
	if numSets < 2 || numSets&(numSets-1) != 0 {
		return cache.SetIndexing{Mapping: cache.SetMappingHash}, nil
	}
	nBits := bits.Len(uint(numSets)) - 1
	// Primitive feedback polynomials over GF(2) (low nBits coefficients, x^n implicit).
	polyByWidth := map[int]uint32{
		3:  0b011,             // x^3 + x + 1 (L0V: 8 sets × 32 ways)
		4:  0b0011,            // x^4 + x + 1
		5:  0b00101,           // x^5 + x^2 + 1 (L0S, GL1)
		6:  0b000011,          // x^6 + x + 1
		7:  0b0001001,         // x^7 + x^3 + 1 (GL2)
		8:  0b00011101,        // x^8 + x^4 + x^3 + x^2 + 1
		9:  0b000010001,       // x^9 + x^4 + 1
		10: 0b0000001001,      // x^10 + x^3 + 1
		11: 0b00000000101,     // x^11 + x^2 + 1
		12: 0b000001010011,    // x^12 + x^6 + x^4 + x + 1 (MALL)
		13: 0b0000000011011,   // x^13 + x^4 + x^3 + x + 1
		14: 0b000001000100011, // x^14 + x^10 + x^6 + x + 1
	}
	poly, ok := polyByWidth[nBits]
	if !ok {
		return cache.SetIndexing{Mapping: cache.SetMappingHash}, nil
	}
	fixed := make(map[int]bool, len(fixedBits))
	for _, bit := range fixedBits {
		fixed[bit] = true
	}
	masks := make([]uint64, nBits)
	topBit := uint32(1) << (nBits - 1)
	state := uint32(1)
	availIdx := 0
	for bit := 0; bit <= maxBit; bit++ {
		if fixed[bit] {
			continue
		}
		for s := range nBits {
			if (state>>s)&1 != 0 {
				masks[s] |= 1 << bit
			}
		}
		if state&topBit != 0 {
			state = ((state ^ topBit) << 1) ^ poly
		} else {
			state <<= 1
		}
		availIdx++
	}
	if availIdx < nBits {
		return cache.SetIndexing{Mapping: cache.SetMappingHash}, nil
	}
	return cache.SetIndexing{Mapping: cache.SetMappingXOR}, masks
}

// fixedInterleaveBits returns the cache-line bit positions that are fixed
// within one slice/bank given bank count, interleave bytes, and log2 block size.
func fixedInterleaveBits(numSlices int, interleaveBytes, log2BlockSize uint64) []int {
	if numSlices < 2 || numSlices&(numSlices-1) != 0 ||
		interleaveBytes == 0 || interleaveBytes&(interleaveBytes-1) != 0 {
		return nil
	}
	log2Interleave := uint64(bits.TrailingZeros64(interleaveBytes))
	if log2Interleave < log2BlockSize {
		return nil
	}
	startBit := int(log2Interleave - log2BlockSize)
	nSliceBits := bits.Len(uint(numSlices)) - 1
	fixed := make([]int, nSliceBits)
	for i := range nSliceBits {
		fixed[i] = startBit + i
	}
	return fixed
}

func (b *Builder) populateGPU() {
	b.gpu = &gpubuilder.GPU{
		Name:                 b.name,
		PageTableMMU:         b.walker,
		CommandProcessor:     b.cp,
		HostCopyPort:         b.hostMover.Ports.Outside,
		CommandProcessorPort: b.cp.Ports.ToDriver,
		RDMARequestPort:      b.rdmaEngine.Ports.RDMARequestOutside,
		RDMADataPort:         b.rdmaEngine.Ports.RDMADataOutside,
		PageMigrationPort:    b.cp.Ports.PageMigration,
		AccessCounterPort:    b.rdmaEngine.Ports.AccessCounter,
		MigrationDataPort:    b.rdmaEngine.Ports.MigrationOutside,
		CacheLineBytes:       uint64(1) << b.log2CacheLineSize,
	}

	if b.dataMover != nil {
		b.gpu.DataMoverPort = b.dataMover.Ports.Outside
	}

	for _, l2TLB := range b.l2TLBs {
		b.gpu.TranslationPorts = append(b.gpu.TranslationPorts,
			l2TLB.Ports.Bottom)
	}
}

func (b *Builder) connectCP() {
	b.internalConn = directconnection.NewConnection(b.name+".InternalConn", b.simulation, b.freq)

	b.internalConn.BindPort(b.cp.Ports.ToHostMover)
	b.internalConn.BindPort(b.cp.Ports.ToCaches)
	b.internalConn.BindPort(b.cp.Ports.ToCUs)
	b.internalConn.BindPort(b.cp.Ports.ToRDMA)
	b.internalConn.BindPort(b.cp.Ports.ToTranslation)
	b.internalConn.BindPort(b.cp.Ports.ToDataMover)

	if b.dataMover != nil {
		b.internalConn.BindPort(b.dataMover.Ports.Top)
		b.internalConn.BindPort(b.dataMover.Ports.Control)
	}

	b.internalConn.BindPort(b.rdmaEngine.Ports.Ctrl)
	b.internalConn.BindPort(b.hostMover.Ports.Top)
	b.internalConn.BindPort(b.hostMover.Ports.Control)

	b.connectCPWithCUs()
	b.connectCPWithCaches()
	b.connectCPWithMigrationPeers()
	b.connectCPWithDRAMControllers()
}

func (b *Builder) connectCPWithCUs() {
	for _, sa := range b.sas {
		for _, cuComp := range sa.CUs {
			b.internalConn.BindPort(cuComp.Ports.Top)
			for _, port := range cuComp.Ports.L1VControl {
				b.internalConn.BindPort(port)
			}
		}
	}
}

func (b *Builder) connectCPWithCaches() {
	for _, sa := range b.sas {
		for _, c := range sa.L1VCaches {
			b.internalConn.BindPort(c.Ports.Control)
		}
		b.internalConn.BindPort(sa.L1SCache.Ports.Control)
		b.internalConn.BindPort(sa.L1ICache.Ports.Control)
	}

	for physSA := range numPhysShaderArrays {
		for _, bank := range b.gl1Banks[physSA] {
			b.internalConn.BindPort(bank.Ports.Control)
		}
	}

	for _, c := range b.l2Caches {
		b.internalConn.BindPort(c.Ports.Control)
	}

	// MALL is a write-back cache coherent with HostMover/DataMover/RDMA; bind
	// Control ports for Akita lifecycle validation.
	for _, c := range b.malls {
		b.internalConn.BindPort(c.Ports.Control)
	}
}

// connectCPWithDRAMControllers binds unused DRAM control ports for lifecycle validation.
func (b *Builder) connectCPWithDRAMControllers() {
	for _, dramComp := range b.drams {
		b.internalConn.BindPort(dramComp.Ports.Control)
	}
}

func (b *Builder) connectL0AndGL1() {
	for physSA := range numPhysShaderArrays {
		// Use fair per-destination round-robin crossbar connections for
		// L0->GL1 (10 CUs -> 4 GL1 banks) and GL1->GL2Link (6 ports -> 1 link)
		// so N:M port ratios never starve subsets of CUs under store saturation.
		l0ToGL1 := fairconn.NewConnection(
			fmt.Sprintf("%s.SA%d.L0ToGL1", b.name, physSA), b.simulation, b.freq)
		l0sToLink := directconnection.NewConnection(
			fmt.Sprintf("%s.SA%d.L0SToLink", b.name, physSA), b.simulation, b.freq)
		glcToBypass := fairconn.NewConnection(
			fmt.Sprintf("%s.SA%d.GLCToBypass", b.name, physSA), b.simulation, b.freq)
		glcNTToBypass := fairconn.NewConnection(
			fmt.Sprintf("%s.SA%d.GLCNTToBypass", b.name, physSA), b.simulation, b.freq)
		gl1ToLink := fairconn.NewConnection(
			fmt.Sprintf("%s.SA%d.GL1ToLink", b.name, physSA), b.simulation, b.freq)

		for bankIdx, bank := range b.gl1Banks[physSA] {
			l0ToGL1.BindPort(bank.Ports.Top)
			bankOut := b.gl1BankOuts[physSA][bankIdx]
			bankToOut := directconnection.NewConnection(
				fmt.Sprintf("%s.SA%d.GL1Bank%dToOut", b.name, physSA, bankIdx), b.simulation, b.freq)
			bankToOut.BindPort(bank.Ports.Bottom)
			bankToOut.BindPort(bankOut.Ports.Top)
			gl1ToLink.BindPort(bankOut.Ports.Bottom)
		}
		l0ToGL1.BindPort(b.l0sLinks[physSA].Ports.Bottom)
		l0sToLink.BindPort(b.l0sLinks[physSA].Ports.Top)

		gl1ToLink.BindPort(b.glcBypasses[physSA].Ports.Bottom)
		gl1ToLink.BindPort(b.glcNTBypasses[physSA].Ports.Bottom)
		gl1ToLink.BindPort(b.gl1Links[physSA].Ports.Top)

		glcToBypass.BindPort(b.glcBypasses[physSA].Ports.Top)
		glcNTToBypass.BindPort(b.glcNTBypasses[physSA].Ports.Top)

		for i, sa := range b.sas {
			if b.saPhysIdx[i] != physSA {
				continue
			}
			for p, c := range sa.L1VCaches {
				l0ToLink := directconnection.NewConnection(
					fmt.Sprintf("%s.SA%d.L0V%dToLink", b.name, i, p), b.simulation, b.freq)
				l0ToLink.BindPort(c.Ports.Bottom)
				l0ToLink.BindPort(b.l0vLinks[i][p].Ports.Top)
				l0ToGL1.BindPort(b.l0vLinks[i][p].Ports.Bottom)
			}
			l0sToLink.BindPort(sa.L1SCache.Ports.Bottom)
			if len(sa.L1VGLCATs) == 2 {
				glcToBypass.BindPort(sa.L1VGLCATs[0].Ports.Bottom)
				glcToBypass.BindPort(sa.L1VGLCATs[1].Ports.Bottom)
			}
			if len(sa.L1VGLCNTATs) == 2 {
				glcNTToBypass.BindPort(sa.L1VGLCNTATs[0].Ports.Bottom)
				glcNTToBypass.BindPort(sa.L1VGLCNTATs[1].Ports.Bottom)
			}
		}
	}
}

func (b *Builder) connectGL1AndGL2() {
	// Per-destination round-robin crossbar between the 4 physical SAs and the
	// 8 GL2 slice inputs.
	gl1ToGL2 := fairconn.NewConnection(b.name+".GL1ToGL2", b.simulation, b.freq)
	for physSA := range numPhysShaderArrays {
		gl1ToGL2.BindPort(b.gl1Links[physSA].Ports.Bottom)
	}
	for i := range b.gl2Inputs {
		gl1ToGL2.BindPort(b.gl2Inputs[i].Ports.Top)
	}

	// Connect GL2Input.Bottom, per-SA L0I->GL2 crossbar links (bypassing GL1
	// allocation, verified by fp65536 PMCs), RDMA, and the page walker
	// directly to L2Cache.Top.
	gl2Direct := directconnection.NewConnection(b.name+".GL2Direct", b.simulation, b.freq)
	for i := range b.l2Caches {
		gl2Direct.BindPort(b.gl2Inputs[i].Ports.Bottom)
		gl2Direct.BindPort(b.l2Caches[i].Ports.Top)
	}
	gl2Direct.BindPort(b.rdmaEngine.Ports.RDMARequestInside)
	gl2Direct.BindPort(b.rdmaEngine.Ports.RDMADataInside)
	for physSA := range numPhysShaderArrays {
		l0iToLink := directconnection.NewConnection(
			fmt.Sprintf("%s.SA%d.L0IToLink", b.name, physSA), b.simulation, b.freq)
		l0iToLink.BindPort(b.l0iLinks[physSA].Ports.Top)
		for i, sa := range b.sas {
			if b.saPhysIdx[i] == physSA {
				l0iToLink.BindPort(sa.L1IAT.Ports.Bottom)
			}
		}
		gl2Direct.BindPort(b.l0iLinks[physSA].Ports.Bottom)
	}
	if b.walker != nil {
		gl2Direct.BindPort(b.walker.Ports.Memory)
	}
}

func (b *Builder) connectL2AndMALLAndDRAM() {
	l2ToIF := directconnection.NewConnection(b.name+".L2ToMALLInterface", b.simulation, b.freq)
	for i := range b.l2Caches {
		l2ToIF.BindPort(b.l2Caches[i].Ports.Bottom)
		l2ToIF.BindPort(b.mallInterfaces[i].Ports.Top)
	}

	// Connect MALLInterface.Bottom (8 GL2 slices) -> MALLFabric.Top (8 FCLK
	// bridges splitting on addr[11]) -> MALL.Top (16 MALL slices, alongside
	// HostMover/DataMover/RDMA) and MALL.Bottom -> DRAM.Top (16 LPDDR5X
	// subchannels) in the FCLK domain.
	mallTopConn := directconnection.NewConnection(b.name+".MALLTop", b.simulation, b.mallFreq)
	for i := range b.mallInterfaces {
		mallTopConn.BindPort(b.mallInterfaces[i].Ports.Bottom)
		mallTopConn.BindPort(b.mallFabrics[i].Ports.Top)
		mallTopConn.BindPort(b.mallFabrics[i].Ports.Bottom)
	}
	for i := range b.malls {
		mallTopConn.BindPort(b.malls[i].Ports.Top)
	}
	mallTopConn.BindPort(b.hostMover.Ports.Inside)
	if b.dataMover != nil {
		mallTopConn.BindPort(b.dataMover.Ports.Inside)
	}
	mallTopConn.BindPort(b.rdmaEngine.Ports.MigrationInside)

	mallToDRAM := directconnection.NewConnection(b.name+".MALLToDRAM", b.simulation, b.mallFreq)
	for i := range b.malls {
		mallToDRAM.BindPort(b.malls[i].Ports.Bottom)
		mallToDRAM.BindPort(b.drams[i].Ports.Top)
	}

	if b.walker != nil {
		local := directconnection.NewConnection(b.name+".Translation", b.simulation, b.freq)
		local.BindPort(b.walker.Ports.Top)
		for _, t := range b.l2TLBs {
			local.BindPort(t.Ports.Bottom)
		}
	}
}

func (b *Builder) connectL1TLBToL2TLB() {
	tlbConn := directconnection.NewConnection(b.name+".L1TLBToL2TLB", b.simulation, b.freq)

	tlbConn.BindPort(b.l2TLBs[0].Ports.Top)

	for _, sa := range b.sas {
		for _, t := range sa.L1VTLBs {
			tlbConn.BindPort(t.Ports.Bottom)
		}
		tlbConn.BindPort(sa.L1STLB.Ports.Bottom)
		tlbConn.BindPort(sa.L1ITLB.Ports.Bottom)
	}
}

func defaultGFX1151CUSpec() cu.Spec {
	cuSpec := cu.SpecForArchitecture(arch.RDNA35)
	// Global stores on RDNA 3.5 commit through TCP/GL1/GL2 to global visibility
	// before releasing vscnt (~255.2 SCLK cy for st128 vscnt(0) and ~232.8 cy
	// for scratch_store_b32 vscnt(0) at both 1500 and 2500 MHz).
	cuSpec.VMemStoreAckLatency = 108
	cuSpec.VecMemInstPipelineStages = 1
	cuSpec.VecMemTransPipelineWidth = 4
	cuSpec.InFlightVectorMemAccessLimit = 1024
	cuSpec.ScalarUnitCount = 4
	cuSpec.InstBlockByteSize = 64
	cuSpec.InstBlockFetchCycles = 0
	cuSpec.InstBufByteSize = 64 * 4
	cuSpec.InstPrefetchLines = 1
	cuSpec.RDNA35LDSReturnCycles = 29
	cuSpec.RDNA35LDSStoreExtraCycles = 2
	cuSpec.RDNA35LDSBarrierActiveCycles = 4
	cuSpec.RDNA35LDSBarrierReleaseCycles = 7
	cuSpec.RDNA35VGPRReturnTailCycles = 18
	return cuSpec
}

func (b *Builder) newSABuilder() shaderarray.Builder {
	// 32 KiB L0V per physical CU with GF(2) primitive-polynomial XOR set
	// indexing: fits all 256 lines at every power-of-two stride (4..256 KiB in
	// l0v_assoc_and_tlb). Silicon cyclic pointer-chase steps (N=257 -> 33/257 =
	// 12.7% miss, N=258 -> 25.6%, N=260 -> 50.8%, N=264 -> 100.0%) prove
	// 8 sets × 32 ways × 128 B = 32 KiB strict LRU.
	const l0vNumWays = 32
	l0vSets := int((32 * mem.KB) / (l0vNumWays * (1 << b.log2CacheLineSize)))
	l0vIndexing, l0vXORMasks := primitiveSetXORMasks(l0vSets, int(63-b.log2CacheLineSize))
	l0sSets := int((16 * mem.KB) / (4 * (1 << b.log2CacheLineSize)))
	l0sIndexing, l0sXORMasks := primitiveSetXORMasks(l0sSets, int(63-b.log2CacheLineSize))

	decoder := insts.NewDisassembler()
	decoder.SetArchitecture(arch.RDNA35)

	return shaderarray.MakeBuilder().WithSampler(b.sampler).
		WithSimulation(b.simulation).
		WithFreq(b.freq).
		WithGPUID(b.gpuID).
		WithDecoder(decoder).
		WithNumCUs(b.numCUPerShaderArray).
		// A logical timing CU is one WGP with two physical CU halves. Each
		// half has its own 32 KiB write-evict L0V and vector service path.
		WithL1VPartitions(2).
		WithL1VCacheSize(32 * mem.KB).
		WithL1VWritePolicy(writethroughcache.WritePolicyWriteEvict).
		WithL1VMSHREntries(512).
		WithL1VMaxInFlight(512).
		WithL1VROBBufferSize(1024).
		WithL1VNumWays(l0vNumWays).
		WithL1VSetIndexing(l0vIndexing).
		WithL1VSetXORMasks(l0vXORMasks).
		WithL1VControlEnabled(true).
		// L0V hit latency splits into 26-cycle cache bank access plus the
		// shared 18-cycle CU VGPR writeback tail (RDNA35VGPRReturnTailCycles)
		// after the per-CU TD/LDS return crossbar.
		WithL1VBankLatency(26).
		WithL1IBankLatency(6).
		WithL1ISetIndexing(cache.SetIndexing{
			Mapping: cache.SetMappingModulo, LineStride: 1,
		}).
		WithL1SBankLatency(7).
		WithL1SSetIndexing(l0sIndexing).
		WithL1SSetXORMasks(l0sXORMasks).
		WithLog2CacheLineSize(b.log2CacheLineSize).
		WithLog2PageSize(b.log2PageSize).
		WithL1TLBAddressMapper(b.l1TLBAddressMapper)
}

func (b *Builder) buildSAs() {
	cuSpec := defaultGFX1151CUSpec()
	saBuilder := b.newSABuilder()

	// Group WGPs by Shader Engine (SA[0..9] = SE0 SA0/SA1 WGP0..4;
	// SA[10..19] = SE1 SA0/SA1 WGP0..4) so the 2-SE per-die SPI dispatcher
	// stripes WG 0,1,2,... across SE0/SE1 on SA0 first, then SA1, matching
	// silicon HWS placement (g1 -> 1 SA, g2..g10 -> 2 SAs with 3+2 split at
	// g5, g20 -> all 4 SAs) while keeping SA[0] at (SE0, SA0, WGP0).
	perSE := max(1, b.numShaderArray/2)
	for i := 0; i < b.numShaderArray; i++ {
		saName := fmt.Sprintf("%s.SA[%d]", b.name, i)
		se := 0
		inSE := i
		if b.numShaderArray >= 2 && b.numShaderArray%2 == 0 {
			se = i / perSE
			inSE = i % perSE
		}
		saIdx := (inSE / 5) % 2
		wgp := inSE % 5
		physSA := (se*2 + saIdx) % numPhysShaderArrays

		saSpec := cuSpec
		saSpec.HardwareWGPID = wgp
		saSpec.HardwareShaderArrayID = saIdx
		saSpec.HardwareShaderEngineID = se

		cuLinks, partMappers := b.buildSAL0VLinks(saName, physSA)
		b.l0vLinks = append(b.l0vLinks, cuLinks)

		sa := saBuilder.
			WithL1AddressMapper(&b.gl1Mappers[physSA]).
			WithL1VPartitionAddressMappers(partMappers).
			WithL1SAddressMapper(&b.l0sMappers[physSA]).
			WithL1IAddressMapper(&b.l0iMappers[physSA]).
			WithL1VGLCAddressMapper(&b.glcMappers[physSA]).
			WithL1VGLCNTAddressMapper(&b.glcNTMappers[physSA]).
			WithCUSpec(saSpec).
			Build(saName)

		b.sas = append(b.sas, sa)
		b.saPhysIdx = append(b.saPhysIdx, physSA)
	}
}

// buildSAL0VLinks builds each physical CU's 128 B/SCLK-cy TCP->GL1 miss/fill
// link (256 B/cy per WGP, matching Study 2A gl1_g1 and Study 4A uncoalesced
// b32_s128_l0v/gl2).
func (b *Builder) buildSAL0VLinks(
	saName string, physSA int,
) ([]*lineadapter.Comp, []*mem.AddressMapper) {
	cuLinks := make([]*lineadapter.Comp, 2)
	partMappers := make([]*mem.AddressMapper, 2)
	for p := range 2 {
		l0vLinkSpec := lineadapter.DefaultSpec()
		l0vLinkSpec.Freq = b.freq
		l0vLinkSpec.Width = 1
		l0vLinkSpec.LowerLineBytes = 1 << b.log2CacheLineSize
		l0vLinkSpec.LowerMemory = b.gl1Mappers[physSA]
		l0vLinkName := fmt.Sprintf("%s.L0VLink[%d]", saName, p)
		l0vLink := modeling.MakeBuilder[*lineadapter.Comp](l0vLinkSpec).
			WithSimulation(b.simulation).Build(l0vLinkName)
		b.buildPort(l0vLink, "Top", l0vLinkPortBufSize)
		b.buildPort(l0vLink, "Bottom", l0vLinkPortBufSize)
		cuLinks[p] = l0vLink
		partMappers[p] = &mem.AddressMapper{
			Destinations: []messaging.RemotePort{l0vLink.Ports.Top.AsRemote()},
		}
	}
	return cuLinks, partMappers
}

func (b *Builder) buildGL1Caches() {
	bankBytes := gl1SizePerSA / uint64(gl1BanksPerSA)
	bankSets := int(bankBytes / (16 * (1 << b.log2CacheLineSize)))
	fixedBits := fixedInterleaveBits(gl1BanksPerSA, gl1BankInterleaveB, b.log2CacheLineSize)
	gl1Indexing, gl1XORMasks := primitiveSetXORMasks(bankSets, int(63-b.log2CacheLineSize), fixedBits...)

	for physSA := range numPhysShaderArrays {
		link := b.buildGL1SALinks(physSA)
		b.buildGL1SABanks(physSA, bankSets, gl1Indexing, gl1XORMasks, link)
		b.buildL0SLink(physSA)
	}
}

func (b *Builder) buildGL1SALinks(physSA int) *lineadapter.Comp {
	// Per-SA GL1<->GL2 link: 2 × 128 B/SCLK-cy read (256 B/cy per SA,
	// 1024 B/cy across 4 SAs == 8 GL2 slices × 128 B/cy; Study 2A) and
	// 2 × 64 B/SCLK-cy dirty write sectors (128 B/cy per SA, 512 B/cy across
	// 4 SAs == 8 × 64 B/cy; 1 full 128 B store/cy or 2 partial 32 B/64 B
	// single-sector stores/cy; Study 3A/3B).
	linkSpec := lineadapter.DefaultSpec()
	linkSpec.Freq = b.freq
	linkSpec.Width = 2
	linkSpec.WriteWidth = 2
	linkSpec.WriteSectorBytes = 64
	linkSpec.LowerLineBytes = 1 << b.log2CacheLineSize
	linkSpec.Latency = gl1LinkLatency
	linkSpec.LowerMemory = *b.gl2AddressMapper
	linkName := fmt.Sprintf("%s.GL1[%d].GL2Link", b.name, physSA)
	link := modeling.MakeBuilder[*lineadapter.Comp](linkSpec).
		WithSimulation(b.simulation).Build(linkName)
	b.buildPort(link, "Top", gl1LinkPortBufSize)
	b.buildPort(link, "Bottom", gl1LinkPortBufSize)
	b.gl1Links[physSA] = link

	// GLC bypass path: skips L0V and GL1 allocation while preserving the
	// L0V+GL1 miss traversal latency and sharing the SA's 256 B/cy GL2Link.
	bypassSpec := lineadapter.DefaultSpec()
	bypassSpec.Freq = b.freq
	bypassSpec.Width = 8
	bypassSpec.LowerLineBytes = 1 << b.log2CacheLineSize
	bypassSpec.Latency = glcBypassLatency
	bypassSpec.Destination = link.Ports.Top.AsRemote()
	bypassName := fmt.Sprintf("%s.GL1[%d].GLCBypass", b.name, physSA)
	bypass := modeling.MakeBuilder[*lineadapter.Comp](bypassSpec).
		WithSimulation(b.simulation).Build(bypassName)
	b.buildPort(bypass, "Top", gl1LinkPortBufSize)
	b.buildPort(bypass, "Bottom", gl1LinkPortBufSize)
	b.glcBypasses[physSA] = bypass

	// GLC+DLC non-temporal bypass path: marks outgoing ReadReqs non-temporal
	// past L1VGLCNTAddrTrans so GL2 and MALL insert at LRU.
	ntSpec := bypassSpec
	ntSpec.ForceNonTemporal = true
	ntName := fmt.Sprintf("%s.GL1[%d].GLCBypassNT", b.name, physSA)
	ntBypass := modeling.MakeBuilder[*lineadapter.Comp](ntSpec).
		WithSimulation(b.simulation).Build(ntName)
	b.buildPort(ntBypass, "Top", gl1LinkPortBufSize)
	b.buildPort(ntBypass, "Bottom", gl1LinkPortBufSize)
	b.glcNTBypasses[physSA] = ntBypass

	b.buildGL1L0ILink(physSA)

	b.gl1Mappers[physSA] = mem.AddressMapper{InterleavingSize: gl1BankInterleaveB}
	b.glcMappers[physSA] = mem.AddressMapper{
		Destinations: []messaging.RemotePort{bypass.Ports.Top.AsRemote()},
	}
	b.glcNTMappers[physSA] = mem.AddressMapper{
		Destinations: []messaging.RemotePort{ntBypass.Ports.Top.AsRemote()},
	}
	return link
}

func (b *Builder) buildGL1L0ILink(physSA int) {
	// Per-SA L0I->GL2 crossbar link with GL1-side 256 B (even+odd) pair
	// prefetch buffer: instruction fetches bypass GL1 vector allocation
	// (GL1C_REQ = 0 on fp65536), pay l0iLinkLatency on even-line GL2 misses
	// (~144 cy ATT), and hit the prefetched odd line in l0iPairPrefetchHitLatency
	// (~47 cy ATT on 0x01; hidden behind 64 VALUs on 0xff).
	l0iSpec := lineadapter.DefaultSpec()
	l0iSpec.Freq = b.freq
	l0iSpec.Width = 8
	l0iSpec.LowerLineBytes = 1 << b.log2CacheLineSize
	l0iSpec.Latency = l0iLinkLatency
	l0iSpec.PairPrefetchHitLatency = l0iPairPrefetchHitLatency
	l0iSpec.LowerMemory = *b.gl2DirectMapper
	l0iName := fmt.Sprintf("%s.GL1[%d].L0ILink", b.name, physSA)
	l0iLink := modeling.MakeBuilder[*lineadapter.Comp](l0iSpec).
		WithSimulation(b.simulation).Build(l0iName)
	b.buildPort(l0iLink, "Top", gl1LinkPortBufSize)
	b.buildPort(l0iLink, "Bottom", gl1LinkPortBufSize)
	b.l0iLinks[physSA] = l0iLink
	b.l0iMappers[physSA] = mem.AddressMapper{
		Destinations: []messaging.RemotePort{l0iLink.Ports.Top.AsRemote()},
	}
}

func (b *Builder) buildGL1SABanks(
	physSA, bankSets int,
	gl1Indexing cache.SetIndexing,
	gl1XORMasks []uint64,
	link *lineadapter.Comp,
) {
	bankSpec := writethroughcache.DefaultSpec()
	bankSpec.Freq = b.freq
	bankSpec.WritePolicy = writethroughcache.WritePolicyWriteEvict
	bankSpec.DiscardNonTemporalFills = true
	bankSpec.Log2BlockSize = b.log2CacheLineSize
	bankSpec.NumWays = 16
	bankSpec.NumSets = bankSets
	bankSpec.SetIndexing = gl1Indexing
	bankSpec.SetXORMasks = gl1XORMasks
	bankSpec.NumBanks = 4
	bankSpec.NumMSHREntries = 256
	bankSpec.MaxInFlightRequests = 256
	bankSpec.NumReqPerCycle = 16
	bankSpec.DirectoryWidth = bankSpec.NumReqPerCycle
	bankSpec.BankWidth = bankSpec.NumReqPerCycle
	// 1 tag lookup/SCLK-cy per GL1 bank × 4 banks = 512 B/SCLK-cy per SA.
	bankSpec.TagBanks = cache.TagBanks{
		NumBanks: 1, PortsPerBank: 1, Mapping: cache.TagBankMappingModulo,
	}
	bankSpec.DirLatency = 2
	bankSpec.DirIssueWindow = 32
	bankSpec.DirPipelineStall = queueing.PipelineStallLastStageBlocking
	bankSpec.BankLatency = gl1BankLatency
	bankSpec.Bottom = mem.AddressMapper{
		Destinations: []messaging.RemotePort{link.Ports.Top.AsRemote()},
	}

	bankOutSpec := b.gl1BankOutSpec(link)
	for bankIdx := range gl1BanksPerSA {
		bankOut := b.buildGL1BankOut(physSA, bankIdx, bankOutSpec)
		spec := bankSpec
		spec.Bottom = mem.AddressMapper{
			Destinations: []messaging.RemotePort{bankOut.Ports.Top.AsRemote()},
		}
		bankName := fmt.Sprintf("%s.GL1[%d].Bank[%d]", b.name, physSA, bankIdx)
		bank := modeling.MakeBuilder[*writethroughcache.Comp](spec).
			WithSimulation(b.simulation).
			WithResources(writethroughcache.Resources{
				Storage: mem.MakeStorageBuilder().
					WithSimulation(b.simulation).
					WithCapacity(spec.ByteSize()).
					Build(bankName + ".Storage"),
			}).
			Build(bankName)
		b.buildPort(bank, "Top", gl1PortBufSize)
		b.buildPort(bank, "Bottom", gl1PortBufSize)
		b.buildPort(bank, "Control", gl1PortBufSize)
		b.gl1Banks[physSA] = append(b.gl1Banks[physSA], bank)
		b.gl1Mappers[physSA].Destinations = append(
			b.gl1Mappers[physSA].Destinations, bank.Ports.Top.AsRemote())
	}
}

func (b *Builder) gl1BankOutSpec(link *lineadapter.Comp) lineadapter.Spec {
	// Each GL1 bank forwards read misses at 128 B/cy and write-evict stores at
	// 1 write every 2 SCLK cycles (2 writes/cy across 4 balanced banks/SA,
	// halving to 1 write/cy when row-stride/SE placement concentrates stores
	// onto 2 banks/SA; proven by probe_store_banks m0..m4: 22.0k vs 11.6k cy).
	spec := lineadapter.DefaultSpec()
	spec.Freq = b.freq
	spec.Width = 4
	spec.WriteWidth = 1
	spec.LowerLineBytes = 1 << b.log2CacheLineSize
	spec.MinWriteCycles = 2
	spec.MaxOutstanding = 256
	spec.Destination = link.Ports.Top.AsRemote()
	return spec
}

func (b *Builder) buildGL1BankOut(
	physSA, bankIdx int, spec lineadapter.Spec,
) *lineadapter.Comp {
	name := fmt.Sprintf("%s.GL1[%d].BankOut[%d]", b.name, physSA, bankIdx)
	bankOut := modeling.MakeBuilder[*lineadapter.Comp](spec).
		WithSimulation(b.simulation).Build(name)
	b.buildPort(bankOut, "Top", gl1PortBufSize)
	b.buildPort(bankOut, "Bottom", gl1PortBufSize)
	b.gl1BankOuts[physSA] = append(b.gl1BankOuts[physSA], bankOut)
	return bankOut
}

func (b *Builder) buildL0SLink(physSA int) {
	// SQC L0S -> GL1 fabric crossing (Study 1C: L0S->GL1 miss delta is
	// +57 cy vs +47 cy for L0V->GL1; constant across GL1/GL2/MALL/DRAM).
	l0sSpec := lineadapter.DefaultSpec()
	l0sSpec.Freq = b.freq
	l0sSpec.Width = 8
	l0sSpec.LowerLineBytes = 1 << b.log2CacheLineSize
	l0sSpec.Latency = l0sMissLinkLatency
	l0sSpec.LowerMemory = b.gl1Mappers[physSA]
	l0sLinkName := fmt.Sprintf("%s.GL1[%d].L0SLink", b.name, physSA)
	l0sLink := modeling.MakeBuilder[*lineadapter.Comp](l0sSpec).
		WithSimulation(b.simulation).Build(l0sLinkName)
	b.buildPort(l0sLink, "Top", gl1LinkPortBufSize)
	b.buildPort(l0sLink, "Bottom", gl1LinkPortBufSize)
	b.l0sLinks[physSA] = l0sLink
	b.l0sMappers[physSA] = mem.AddressMapper{
		Destinations: []messaging.RemotePort{l0sLink.Ports.Top.AsRemote()},
	}
}

func (b *Builder) buildL2Caches() {
	byteSize := b.l2CacheSize / uint64(b.numMemoryBank)
	numSets := int(byteSize / (16 * (1 << b.log2CacheLineSize)))
	fixedBits := fixedInterleaveBits(b.numMemoryBank, 1<<b.log2MemoryBankInterleavingSize, b.log2CacheLineSize)
	l2Indexing, l2XORMasks := primitiveSetXORMasks(numSets, int(63-b.log2CacheLineSize), fixedBits...)

	// 2 MiB write-back GL2 with subline byte-valid write-allocate (zero RFO):
	// silicon PMCs (Study 3B gl2_part32/mall_part32) confirm cold 32 B partial
	// stores allocate in GL2 with GL2C_MC_RDREQ=0 and GL2C_MC_WRREQ=0, hit
	// 100% on subsequent writes, and evict only dirty 32 B sublines to MALL.
	spec := wnacache.DefaultSpec()
	spec.Freq = b.freq
	spec.Log2BlockSize = b.log2CacheLineSize
	spec.NumWays = 16
	spec.NumSets = numSets
	spec.SetIndexing = l2Indexing
	spec.SetXORMasks = l2XORMasks
	spec.InsertNonTemporalAtLRU = true
	spec.SublineWriteAllocate = true
	spec.WriteNoAllocatePartial = false
	spec.NumMSHREntries = 256
	spec.MaxInFlightFetches = 256
	spec.MaxInFlightWrites = 64
	spec.WriteBufferCapacity = 64
	spec.NumReqPerCycle = 32
	spec.TagLookupsPerCycle = 1
	spec.DirLatency = 2
	spec.DirIssueWindow = 32
	spec.SameLineWriteHitInterval = 1
	spec.BankLatency = gl2BankLatency

	for i := 0; i < b.numMemoryBank; i++ {
		cacheName := fmt.Sprintf("%s.L2Cache[%d]", b.name, i)
		spec.Bottom = mem.AddressMapper{
			Destinations: []messaging.RemotePort{b.mallInterfaces[i].Ports.Top.AsRemote()},
		}
		l2 := modeling.MakeBuilder[*wnacache.Comp](spec).WithSimulation(b.simulation).
			WithResources(wnacache.Resources{
				Storage: mem.MakeStorageBuilder().
					WithSimulation(b.simulation).
					WithCapacity(spec.ByteSize()).
					Build(cacheName + ".Storage"),
			}).
			Build(cacheName)

		b.buildPort(l2, "Top", l2CachePortBufSize)
		b.buildPort(l2, "Bottom", l2CachePortBufSize)
		b.buildPort(l2, "Control", l2CachePortBufSize)
		b.l2Caches = append(b.l2Caches, l2)
		b.buildL2InputAdapter(i, l2)
	}
}

func (b *Builder) buildL2InputAdapter(i int, l2 *wnacache.Comp) {
	// Each GL2 slice accepts 128 B/SCLK-cy reads and 1 cache-line write every
	// 2 SCLK cycles (8 × 128 = 1024 B/cy read; 8 × 64 = 512 B/cy full-line
	// write; 10,240 cy for 40,960 partial 32 B lines; Study 2A, 3A &
	// probe_store_slices).
	inSpec := lineadapter.DefaultSpec()
	inSpec.Freq = b.freq
	inSpec.Width = 1
	inSpec.LowerLineBytes = 1 << b.log2CacheLineSize
	inSpec.WriteBeatBytes = 64
	inSpec.Destination = l2.Ports.Top.AsRemote()
	inName := fmt.Sprintf("%s.L2Input[%d]", b.name, i)
	in := modeling.MakeBuilder[*lineadapter.Comp](inSpec).
		WithSimulation(b.simulation).Build(inName)
	b.buildPort(in, "Top", l2CachePortBufSize)
	b.buildPort(in, "Bottom", l2CachePortBufSize)
	b.gl2Inputs = append(b.gl2Inputs, in)

	b.gl2AddressMapper.Destinations = append(
		b.gl2AddressMapper.Destinations, in.Ports.Top.AsRemote())
	b.gl2DirectMapper.Destinations = append(
		b.gl2DirectMapper.Destinations, l2.Ports.Top.AsRemote())
}

func (b *Builder) numMALLSlices() int {
	return 2 * b.numMemoryBank
}

func (b *Builder) buildMALLInterfaces() {
	splitInterleave := (uint64(1) << b.log2MemoryBankInterleavingSize) * uint64(b.numMemoryBank)
	for i := 0; i < b.numMemoryBank; i++ {
		// FCLK-domain GCEA<->SDF Infinity Fabric crossing (75 FCLK cy = 35.2 ns)
		// fronting each GL2 slice and splitting on addr[11] (2048 B interleave)
		// between paired 2 MiB MALL slices i and i+8:
		//   - Shared 64 B/FCLK-cy R+W data port (Width=1): 1092 GB/s pure read
		//     or 50/50 copy across 8 GCEA ports, independent of addr[11] phase.
		//   - Write channel adds 1 FCLK header cycle per 128 B GL2 writeback
		//     (3 FCLK cy / 128 B = 728 GB/s pure write vs 732 GB/s HW; overlaps
		//     with reads on 50/50 copy and skips untouched clean 64 B halves).
		fabSpec := lineadapter.DefaultSpec()
		fabSpec.Freq = b.mallFreq
		fabSpec.Width = 1
		fabSpec.LowerLineBytes = 1 << log2MALLLineSize
		fabSpec.ReadBeatBytes = 1 << log2MALLLineSize
		fabSpec.WriteBeatBytes = 1 << log2MALLLineSize
		fabSpec.WriteHeaderCycles = 1
		fabSpec.SkipCleanWriteFragments = true
		fabSpec.Latency = mallFabricLatency
		fabSpec.LowerMemory = mem.AddressMapper{
			InterleavingSize: splitInterleave,
			Destinations: []messaging.RemotePort{
				b.malls[i].Ports.Top.AsRemote(),
				b.malls[i+b.numMemoryBank].Ports.Top.AsRemote(),
			},
		}
		fabName := fmt.Sprintf("%s.MALLFabric[%d]", b.name, i)
		fab := modeling.MakeBuilder[*lineadapter.Comp](fabSpec).
			WithSimulation(b.simulation).Build(fabName)
		b.buildPort(fab, "Top", mallPortBufSize)
		b.buildPort(fab, "Bottom", mallPortBufSize)
		b.mallFabrics = append(b.mallFabrics, fab)

		// Full-duplex SCLK-domain GL2<->GCEA interface: independent 64 B/SCLK-cy
		// read and 64 B/SCLK-cy write channels per GL2 slice plus 65-SCLK-cy delay.
		spec := lineadapter.DefaultSpec()
		spec.Freq = b.freq
		spec.Width = 2
		spec.LowerLineBytes = 1 << b.log2CacheLineSize
		spec.ReadBeatBytes = 1 << log2MALLLineSize
		spec.WriteBeatBytes = 1 << log2MALLLineSize
		spec.Latency = mallInterfaceLatency
		spec.Destination = fab.Ports.Top.AsRemote()
		name := fmt.Sprintf("%s.MALLInterface[%d]", b.name, i)
		adapter := modeling.MakeBuilder[*lineadapter.Comp](spec).
			WithSimulation(b.simulation).Build(name)
		b.buildPort(adapter, "Top", mallPortBufSize)
		b.buildPort(adapter, "Bottom", mallPortBufSize)
		b.mallInterfaces = append(b.mallInterfaces, adapter)
	}
}

func (b *Builder) buildMALL() {
	numMALL := b.numMALLSlices()
	byteSize := b.mallCacheSize / uint64(numMALL)
	numSets := int(byteSize / (16 * (1 << log2MALLLineSize)))
	fixedBits := fixedInterleaveBits(numMALL, 1<<b.log2MemoryBankInterleavingSize, log2MALLLineSize)
	mallIndexing, mallXORMasks := primitiveSetXORMasks(numSets, int(63-log2MALLLineSize), fixedBits...)

	// 32 MiB write-back MALL (16 × 2 MiB slices interleaved on addr[11:8])
	// in the 2133 MHz FCLK domain with subline byte-valid write-allocate.
	spec := wnacache.DefaultSpec()
	spec.Freq = b.mallFreq
	spec.Log2BlockSize = log2MALLLineSize
	spec.NumWays = 16
	spec.NumSets = numSets
	spec.SetIndexing = mallIndexing
	spec.SetXORMasks = mallXORMasks
	spec.InsertNonTemporalAtLRU = true
	spec.SublineWriteAllocate = true
	spec.WriteNoAllocatePartial = false
	spec.SameLineWriteHitInterval = 1
	spec.NumMSHREntries = 256
	spec.MaxInFlightFetches = 256
	spec.MaxInFlightWrites = 64
	spec.WriteBufferCapacity = 64
	spec.NumReqPerCycle = 64
	spec.TagLookupsPerCycle = 1
	spec.DirLatency = 2
	spec.DirIssueWindow = 64
	spec.BankLatency = mallBankLatency

	for j := 0; j < numMALL; j++ {
		cacheName := fmt.Sprintf("%s.MALL[%d]", b.name, j)
		spec.Bottom = mem.AddressMapper{
			Destinations: []messaging.RemotePort{b.drams[j].Ports.Top.AsRemote()},
		}
		mall := modeling.MakeBuilder[*wnacache.Comp](spec).WithSimulation(b.simulation).
			WithResources(wnacache.Resources{
				Storage: mem.MakeStorageBuilder().
					WithSimulation(b.simulation).
					WithCapacity(spec.ByteSize()).
					Build(cacheName + ".Storage"),
			}).
			Build(cacheName)
		b.buildPort(mall, "Top", mallPortBufSize)
		b.buildPort(mall, "Bottom", mallPortBufSize)
		b.buildPort(mall, "Control", mallPortBufSize)
		b.malls = append(b.malls, mall)
		b.mallAddressMapper.Destinations = append(
			b.mallAddressMapper.Destinations, mall.Ports.Top.AsRemote())
	}
}

func (b *Builder) buildDRAMControllers() {
	numSubch := b.numMALLSlices()
	spec := simplebankedmemory.DefaultSpec()
	spec.Freq = b.dramFreq
	spec.NumBanks = 1
	spec.BankPipelineWidth = 1
	spec.BankPipelineDepth = dramPipelineDepth
	spec.StageLatency = 1
	spec.BankSelectorLog2InterleaveSize = log2MALLLineSize

	for j := 0; j < numSubch; j++ {
		dramName := fmt.Sprintf("%s.DRAM[%d]", b.name, j)
		dramComp := modeling.MakeBuilder[*simplebankedmemory.Comp](spec).WithSimulation(b.simulation).
			WithResources(simplebankedmemory.Resources{
				Storage: b.globalStorage,
			}).
			Build(dramName)

		b.buildPort(dramComp, "Top", dramTopPortBufSize)
		b.buildPort(dramComp, "Control", ctrlPortBufSize)
		b.drams = append(b.drams, dramComp)
	}
}

func (b *Builder) buildHostMover() {
	b.hostMover = gpubuilder.BuildHostMover(b.simulation, b.name, b.mallFreq,
		1<<log2MALLLineSize, *b.mallAddressMapper, b.rdmaAddressMapper)
}

func (b *Builder) buildRDMAEngine() {
	name := fmt.Sprintf("%s.RDMA", b.name)

	spec := rdma.DefaultSpec()
	spec.Freq = 1 * timing.GHz
	spec.LocalModules = *b.gl2DirectMapper
	spec.LocalModules.RangeLow = b.memAddrOffset
	spec.LocalModules.RangeHigh = b.memAddrOffset + b.dramSize
	spec.LocalModules.Fallback = messaging.RemotePort(b.name + ".RDMA.RDMARequestInside")
	spec.RemoteRDMAAddressTable = b.rdmaAddressMapper
	spec.DeviceID = b.gpuID
	spec.Log2PageSize = b.log2PageSize
	spec.MigrationModules = *b.mallAddressMapper

	if b.pageMigration.AccessCounterHandler != "" {
		spec.AccessCounterHandler = b.pageMigration.AccessCounterHandler
		spec.AccessCounterThreshold = b.pageMigration.AccessCounterThreshold
	}

	b.rdmaEngine = rdma.MakeBuilder().
		WithSimulation(b.simulation).
		WithSpec(spec).
		Build(name)

	b.buildPort(b.rdmaEngine, "RDMARequestInside", rdmaPortBufSize)
	b.buildPort(b.rdmaEngine, "RDMARequestOutside", rdmaPortBufSize)
	b.buildPort(b.rdmaEngine, "RDMADataInside", rdmaPortBufSize)
	b.buildPort(b.rdmaEngine, "RDMADataOutside", rdmaPortBufSize)
	b.buildPort(b.rdmaEngine, "Ctrl", rdmaPortBufSize)
	b.buildPort(b.rdmaEngine, "AccessCounter", rdmaPortBufSize)
	b.buildPort(b.rdmaEngine, "MigrationOutside", rdmaPortBufSize)
	b.buildPort(b.rdmaEngine, "MigrationInside", rdmaPortBufSize)
}

func sclkCyclesFromMixed(fixedNS float64, sclkCycles int, freq timing.Freq) int {
	return int(math.Round(fixedNS*float64(freq)/1e9)) + sclkCycles
}

func (b *Builder) configureGFX1151CPSpec(spec *cp.Spec) {
	// Radeon 8060S (gfx1151) has 2 independent Shader Engines (SE0, SE1), each
	// dispatching at 1 wave/SCLK cycle with a minimum of 2 SCLK cycles/WG
	// (Study 1: 1.0 cy/WG for wg=32, 2.0 cy/WG for wg=128, 4.0 cy/WG for
	// wg=256, 8.0 cy/WG for wg=512; exact dt=40/80/160 cy on same-WGP waves).
	if b.numShaderArray >= 2 && b.numShaderArray%2 == 0 {
		spec.Alg = "per-die"
		spec.NumDies = 2
		spec.WavefrontDispatchCycles = 1
		spec.WavefrontsPerDispatchPeriod = 1
		spec.MinWorkGroupDispatchCycles = 2
	}
	spec.ConstantKernelLaunchOverhead = sclkCyclesFromMixed(
		cpLaunchFixedNS, cpLaunchSCLKCycles, b.freq)
	spec.SubsequentKernelLaunchOverhead = spec.ConstantKernelLaunchOverhead
	spec.WGScalingThreshold = 0
	spec.ConstantKernelOverhead = sclkCyclesFromMixed(
		cpCompleteFixedNS, cpCompleteSCLKCycles, b.freq)
	spec.KernelFloorCycles = sclkCyclesFromMixed(
		cpFloorFixedNS, cpFloorSCLKCycles, b.freq)
}

func (b *Builder) buildCP() {
	spec := cp.DefaultSpec()
	spec.Freq = b.freq
	b.configureGFX1151CPSpec(&spec)

	spec.Driver = b.driverPort
	spec.HostMover = b.hostMover.Ports.Top.AsRemote()
	spec.RDMA = b.rdmaEngine.Ports.Ctrl.AsRemote()
	for _, sa := range b.sas {
		for _, c := range sa.CUs {
			spec.CUs = append(spec.CUs, cp.DescribeCU(cu.DispatcherView{CU: c}))
		}
		for _, c := range sa.L1VCaches {
			spec.L1VCaches = append(spec.L1VCaches, c.Ports.Control.AsRemote())
		}
		spec.L1SCaches = append(spec.L1SCaches, sa.L1SCache.Ports.Control.AsRemote())
		spec.L1ICaches = append(spec.L1ICaches, sa.L1ICache.Ports.Control.AsRemote())
	}
	for physSA := range numPhysShaderArrays {
		for _, bank := range b.gl1Banks[physSA] {
			spec.L1VCaches = append(spec.L1VCaches, bank.Ports.Control.AsRemote())
		}
	}
	for _, c := range b.l2Caches {
		spec.L2Caches = append(spec.L2Caches, c.Ports.Control.AsRemote())
	}
	ats, tlbs := gpubuilder.MigrationPeers(b.sas, b.l2TLBs)
	spec.AddressTranslators = gpubuilder.RemotePorts(ats)
	spec.TLBs = gpubuilder.RemotePorts(tlbs)
	if b.dataMover != nil {
		spec.DataMover = b.dataMover.Ports.Top.AsRemote()
	}

	b.cp = cp.MakeBuilder().WithSampler(b.sampler).
		WithSimulation(b.simulation).
		WithSpec(spec).
		WithMonitor(b.monitor).
		Build(b.name + ".CommandProcessor")

	b.buildPort(b.cp, "ToDriver", cpPortBufSize)
	b.buildPort(b.cp, "ToHostMover", cpPortBufSize)
	b.buildPort(b.cp, "ToCUs", cpPortBufSize)
	b.buildPort(b.cp, "ToCaches", cpPortBufSize)
	b.buildPort(b.cp, "ToRDMA", cpPortBufSize)
	b.buildPort(b.cp, "ToTranslation", cpPortBufSize)
	b.buildPort(b.cp, "ToDataMover", cpPortBufSize)
	b.buildPort(b.cp, "PageMigration", cpPortBufSize)
}

func (b *Builder) buildDataMover() {
	b.dataMover = gpubuilder.BuildDataMover(b.simulation,
		b.name, b.mallFreq, 1<<log2MALLLineSize,
		*b.mallAddressMapper, b.pageMigration)
}

func (b *Builder) connectCPWithMigrationPeers() {
	ats, tlbs := gpubuilder.MigrationPeers(b.sas, b.l2TLBs)
	for _, port := range append(ats, tlbs...) {
		b.internalConn.BindPort(port)
	}
}

func (b *Builder) buildL2TLB() {
	numWays := 64

	spec := tlb.DefaultSpec()
	spec.Freq = b.freq
	spec.NumWays = numWays
	spec.NumSets = int(b.dramSize / (1 << b.log2PageSize) / uint64(numWays))
	spec.NumMSHREntries = 64
	spec.NumReqPerCycle = 1024
	spec.Log2PageSize = b.log2PageSize

	spec.Bottom = mem.AddressMapper{Destinations: []messaging.RemotePort{b.translation}}
	l2TLB := modeling.MakeBuilder[*tlb.Comp](spec).WithSimulation(b.simulation).
		Build(fmt.Sprintf("%s.L2TLB", b.name))

	b.buildPort(l2TLB, "Top", l2TLBPortBufSize)
	b.buildPort(l2TLB, "Bottom", l2TLBPortBufSize)
	b.buildPort(l2TLB, "Control", ctrlPortBufSize)

	b.l2TLBs = append(b.l2TLBs, l2TLB)

	b.l1TLBAddressMapper.Destinations = []messaging.RemotePort{l2TLB.Ports.Top.AsRemote()}
}

// NumCUPerShaderArray is the number of logical timing CUs (WGPs) in one
// shader array.
const NumCUPerShaderArray = 1

// NumShaderArray is the number of logical WGP arrays in a Radeon 8060S.
const NumShaderArray = 20
