package main

import (
	"encoding/binary"
	"flag"
	"fmt"
	"math"
	"math/bits"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"

	"github.com/sarchlab/mgpusim/v5/amd/insts"
	gpuruntime "github.com/sarchlab/mgpusim/v5/amd/runtime"
	"github.com/sarchlab/mgpusim/v5/amd/tests/deterministic/internal/harness"
)

const (
	float32ByteSize       = 4
	uint32ByteSize        = 4
	loadElementsPerVector = 4
	hiddenArgOffset       = 56
	waveSize              = 32
	maxWavesPerWG         = 32
	wmmaOpsPerRepeatGroup = 8
	wmmaProductsPerWMMAOp = 16
	snapshotFieldCount    = 10
	snapshotByteSize      = snapshotFieldCount * uint32ByteSize
	defaultKernelName     = "load_wmma_dualwave_scheduler_placement_probe_kernel"
	defaultWGX            = 256
	maxWGX                = 1024
)

type kernelMode uint32

const (
	modeOverlap kernelMode = iota
	modeWMMAOnly
	modeLoadOnly
)

var hsacoPathFlag = flag.String(
	"hsaco",
	"",
	"Optional path to an extracted HSACO file. If empty, extract from -fatbin-object.",
)

var fatbinObjectFlag = flag.String(
	"fatbin-object",
	defaultFatbinObjectPath(),
	"Path to the host object that contains the embedded placement-probe fatbin.",
)

var kernelNameFlag = flag.String("kernel", defaultKernelName, "Kernel symbol name.")
var repeatGroupsFlag = flag.Uint("repeat-groups", 16384, "Number of repeat groups each wave executes.")
var loadsPerGroupFlag = flag.Uint("loads-per-group", 1, "Number of vector loads per load wave and repeat group.")
var modeFlag = flag.String("mode", "overlap", "Kernel mode: overlap, wmma-only, or load-only.")
var loadWaveCountFlag = flag.Int("load-wave-count", -1, "Optional number of leading load waves per workgroup.")
var loadWaveMaskFlag = flag.String("load-wave-mask", "", "Optional bitmask of load waves within each workgroup.")
var gridXFlag = flag.Uint("grid-x", 1, "Grid size X in workgroups.")
var wgXFlag = flag.Uint("wg-x", defaultWGX, "Workgroup size X in threads (32..1024, multiple of 32).")
var launchesFlag = flag.Uint("launches", 1, "Number of launches to record in the snapshot buffer.")
var dumpPlacementFlag = flag.Bool("dump-placement", false, "Print decoded simulated placement IDs.")

func blockThreads() int       { return int(*wgXFlag) }
func wavesPerBlock() int      { return blockThreads() / waveSize }
func loadWaveMaskValid() bool { return *loadWaveMaskFlag != "" }

type Benchmark struct {
	sg *harness.SingleGPU

	hsaco        *insts.KernelCodeObject
	inputData    []byte
	outData      []byte
	snapshots    []byte
	mode         kernelMode
	loadWaveMask uint32
	verification bool
}

func sourceDir() string {
	_, file, _, ok := runtime.Caller(0)
	if !ok {
		panic("failed to resolve source path")
	}

	return filepath.Dir(file)
}

func defaultFatbinObjectPath() string {
	return filepath.Join(sourceDir(), "hip", "build", "placement_probe.cuda.o")
}

func parseKernelMode(raw string) kernelMode {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "overlap":
		return modeOverlap
	case "wmma-only":
		return modeWMMAOnly
	case "load-only":
		return modeLoadOnly
	default:
		panic(fmt.Sprintf("invalid -mode %q: want overlap, wmma-only, or load-only", raw))
	}
}

func (m kernelMode) String() string {
	switch m {
	case modeOverlap:
		return "overlap"
	case modeWMMAOnly:
		return "wmma-only"
	case modeLoadOnly:
		return "load-only"
	default:
		return "unknown"
	}
}

func NewBenchmark(mode kernelMode, loadWaveMask uint32) *Benchmark {
	return &Benchmark{
		mode:         mode,
		loadWaveMask: loadWaveMask,
	}
}

func (b *Benchmark) EnableVerification() {
	b.verification = true
}

func (b *Benchmark) Verify() {
	if !b.verification {
		return
	}

	threadCount := int(*gridXFlag) * blockThreads()
	for threadID := 0; threadID < threadCount; threadID++ {
		offset := threadID * float32ByteSize
		gotBits := binary.LittleEndian.Uint32(b.outData[offset : offset+float32ByteSize])
		wantBits := math.Float32bits(expectedOutput(threadID, b.mode, b.loadWaveMask))
		if gotBits != wantBits {
			panic(fmt.Sprintf(
				"unexpected output at thread %d: got %g want %g",
				threadID,
				math.Float32frombits(gotBits),
				math.Float32frombits(wantBits),
			))
		}
	}

	for launch := 0; launch < int(*launchesFlag); launch++ {
		for block := 0; block < int(*gridXFlag); block++ {
			for wave := 0; wave < wavesPerBlock(); wave++ {
				index := (launch*int(*gridXFlag)*wavesPerBlock() + block*wavesPerBlock() + wave) * snapshotByteSize
				fields := b.snapshots[index : index+snapshotByteSize]
				expectSnapshotField(fields, 0, uint32(launch), launch, block, wave)
				expectSnapshotField(fields, 1, uint32(block), launch, block, wave)
				expectSnapshotField(fields, 2, uint32(wave), launch, block, wave)
				expectSnapshotField(
					fields,
					3,
					boolAsUint32(waveRunsLoad(wave, b.mode, b.loadWaveMask)),
					launch,
					block,
					wave,
				)

				entryID1 := snapshotField(fields, 4)
				entryID2 := snapshotField(fields, 5)
				if snapshotField(fields, 6) != entryID1 || snapshotField(fields, 7) != entryID2 ||
					snapshotField(fields, 8) != entryID1 || snapshotField(fields, 9) != entryID2 {
					panic(fmt.Sprintf(
						"placement IDs changed during launch %d block %d wave %d",
						launch,
						block,
						wave,
					))
				}
			}
		}
	}

	if *dumpPlacementFlag {
		printPlacements(b)
	}
}

func printPlacements(b *Benchmark) {
	for launch := 0; launch < int(*launchesFlag); launch++ {
		for block := 0; block < int(*gridXFlag); block++ {
			for wave := 0; wave < wavesPerBlock(); wave++ {
				index := (launch*int(*gridXFlag)*wavesPerBlock() + block*wavesPerBlock() + wave) * snapshotByteSize
				fields := b.snapshots[index : index+snapshotByteSize]
				id1 := snapshotField(fields, 4)
				id2 := snapshotField(fields, 5)
				fmt.Printf(
					"placement launch=%d block=%d wave=%d simd=%d wave_id=%d wgp=%d sa=%d se=%d hw_id1=%#x hw_id2=%#x\n",
					launch, block, wave,
					(id1>>8)&0x3, id1&0x1f, (id1>>10)&0xf, (id1>>16)&0x1, (id1>>18)&0x7,
					id1, id2,
				)
			}
		}
	}
}

func expectSnapshotField(fields []byte, field int, want uint32, launch, block, wave int) {
	got := snapshotField(fields, field)
	if got != want {
		panic(fmt.Sprintf(
			"unexpected snapshot field %d at launch %d block %d wave %d: got %d want %d",
			field,
			launch,
			block,
			wave,
			got,
			want,
		))
	}
}

func snapshotField(fields []byte, field int) uint32 {
	offset := field * uint32ByteSize
	return binary.LittleEndian.Uint32(fields[offset : offset+uint32ByteSize])
}

func boolAsUint32(value bool) uint32 {
	if value {
		return 1
	}
	return 0
}

func (b *Benchmark) submit(sg *harness.SingleGPU) error {
	b.sg = sg
	b.loadProgram()
	b.initBuffers()
	b.exec()
	return nil
}

func (b *Benchmark) verify(sg *harness.SingleGPU) error {
	b.Verify()
	return nil
}

func (b *Benchmark) loadProgram() {
	b.hsaco = harness.LoadKernelCodeObject(*hsacoPathFlag, *fatbinObjectFlag, *kernelNameFlag, 0)
}

func (b *Benchmark) initBuffers() {
	loadWaves := loadWaveCount(b.mode, b.loadWaveMask)
	inputWaves := loadWaves
	if inputWaves > 0 {
		inputWaves = wavesPerBlock()
	}
	inputVectors := int(*gridXFlag) * inputWaves * int(*repeatGroupsFlag) * int(*loadsPerGroupFlag) * waveSize
	if inputVectors == 0 {
		inputVectors = 1
	}
	b.inputData = make([]byte, inputVectors*loadElementsPerVector*uint32ByteSize)
	for offset := 0; offset < len(b.inputData); offset += uint32ByteSize {
		binary.LittleEndian.PutUint32(b.inputData[offset:offset+uint32ByteSize], 1)
	}

	b.outData = make([]byte, int(*gridXFlag)*blockThreads()*float32ByteSize)
	b.snapshots = make([]byte, int(*launchesFlag)*int(*gridXFlag)*wavesPerBlock()*snapshotByteSize)
}

func (b *Benchmark) exec() {
	inPtr := b.sg.AllocateAndCopy(b.inputData)
	outPtr := b.sg.AllocateOutput(uint64(len(b.outData)))
	snapshotPtr := b.sg.AllocateOutput(uint64(len(b.snapshots)))
	launchDims := harness.NewLaunchDims(uint32(*gridXFlag), 1, 1, uint16(blockThreads()), 1, 1)

	fmt.Printf(
		"placement_probe: mode=%s kernel=%s grid=(%d,1,1) block=(%d,1,1) "+
			"repeat_groups=%d loads_per_group=%d load_wave_count=%d load_wave_mask=%#x launches=%d "+
			"input=%#x (%dB) out=%#x (%dB) snapshots=%#x (%dB) kernarg=%dB\n",
		b.mode,
		*kernelNameFlag,
		*gridXFlag,
		blockThreads(),
		*repeatGroupsFlag,
		*loadsPerGroupFlag,
		loadWaveCount(b.mode, b.loadWaveMask),
		b.loadWaveMask,
		*launchesFlag,
		inPtr,
		len(b.inputData),
		outPtr,
		len(b.outData),
		snapshotPtr,
		len(b.snapshots),
		b.hsaco.KernargSegmentByteSize,
	)

	for launch := uint32(0); launch < uint32(*launchesFlag); launch++ {
		b.sg.LaunchKernel(
			b.hsaco,
			launchDims.GlobalSize(),
			launchDims.WorkgroupSize(),
			makeKernelArgs(
				b.hsaco.KernargSegmentByteSize,
				outPtr,
				inPtr,
				snapshotPtr,
				b.mode,
				b.loadWaveMask,
				loadWaveMaskValid(),
				launch,
				launchDims,
			),
		)
	}

	b.sg.EnqueueCopyD2H(b.outData, outPtr)
	b.sg.EnqueueCopyD2H(b.snapshots, snapshotPtr)
}

func makeKernelArgs(
	expectedSize uint64,
	outPtr, inPtr, snapshotPtr gpuruntime.Ptr,
	mode kernelMode,
	loadWaveMask uint32,
	loadWaveMaskValid bool,
	launch uint32,
	launchDims harness.LaunchDims,
) []byte {
	args := make([]byte, expectedSize)
	binary.LittleEndian.PutUint64(args[0:8], uint64(outPtr))
	binary.LittleEndian.PutUint64(args[8:16], uint64(inPtr))
	binary.LittleEndian.PutUint32(args[16:20], uint32(*repeatGroupsFlag))
	binary.LittleEndian.PutUint32(args[20:24], uint32(mode))
	binary.LittleEndian.PutUint32(args[24:28], uint32(*loadsPerGroupFlag))
	binary.LittleEndian.PutUint32(args[28:32], uint32(loadWaveCount(mode, loadWaveMask)))
	binary.LittleEndian.PutUint32(args[32:36], loadWaveMask)
	binary.LittleEndian.PutUint32(args[36:40], boolAsUint32(loadWaveMaskValid))
	binary.LittleEndian.PutUint64(args[40:48], uint64(snapshotPtr))
	binary.LittleEndian.PutUint32(args[48:52], launch)
	harness.WriteDispatchHiddenArgs(args, hiddenArgOffset, launchDims)
	return args
}

func expectedOutput(threadID int, mode kernelMode, loadWaveMask uint32) float32 {
	wave := (threadID % blockThreads()) / waveSize
	if waveRunsLoad(wave, mode, loadWaveMask) {
		return float32(*repeatGroupsFlag * *loadsPerGroupFlag * loadElementsPerVector)
	}
	if mode == modeLoadOnly {
		return 0
	}
	return float32(*repeatGroupsFlag * wmmaOpsPerRepeatGroup * wmmaProductsPerWMMAOp)
}

func waveRunsLoad(wave int, mode kernelMode, loadWaveMask uint32) bool {
	if *loadWaveMaskFlag != "" {
		return loadWaveMask&(uint32(1)<<wave) != 0
	}
	return wave < loadWaveCount(mode, loadWaveMask)
}

func loadWaveCount(mode kernelMode, loadWaveMask uint32) int {
	if *loadWaveMaskFlag != "" {
		return bits.OnesCount32(loadWaveMask)
	}
	if *loadWaveCountFlag >= 0 {
		return *loadWaveCountFlag
	}

	switch mode {
	case modeOverlap:
		return wavesPerBlock() / 2
	case modeWMMAOnly:
		return 0
	case modeLoadOnly:
		return wavesPerBlock()
	default:
		panic(fmt.Sprintf("unsupported mode %d", uint32(mode)))
	}
}

func validateFlags() (kernelMode, uint32) {
	if *gridXFlag == 0 || *launchesFlag == 0 || *repeatGroupsFlag == 0 || *loadsPerGroupFlag == 0 {
		panic("-grid-x, -launches, -repeat-groups, and -loads-per-group must be positive")
	}
	if *wgXFlag < waveSize || *wgXFlag > maxWGX || *wgXFlag%waveSize != 0 {
		panic("-wg-x must be a multiple of 32 between 32 and 1024")
	}
	if *loadWaveCountFlag < -1 || *loadWaveCountFlag > wavesPerBlock() {
		panic(fmt.Sprintf("-load-wave-count must be between 0 and %d", wavesPerBlock()))
	}
	if *loadWaveCountFlag >= 0 && *loadWaveMaskFlag != "" {
		panic("-load-wave-count and -load-wave-mask cannot be used together")
	}

	loadWaveMask := uint32(0)
	if *loadWaveMaskFlag != "" {
		value, err := strconv.ParseUint(*loadWaveMaskFlag, 0, 32)
		if err != nil {
			panic(fmt.Sprintf("invalid -load-wave-mask %q: %v", *loadWaveMaskFlag, err))
		}
		loadWaveMask = uint32(value)
		if wavesPerBlock() < maxWavesPerWG && loadWaveMask>>wavesPerBlock() != 0 {
			panic(fmt.Sprintf(
				"-load-wave-mask has bits outside the %d-wave workgroup",
				wavesPerBlock(),
			))
		}
	}

	return parseKernelMode(*modeFlag), loadWaveMask
}

func main() {
	flag.Parse()
	mode, loadWaveMask := validateFlags()

	b := NewBenchmark(mode, loadWaveMask)
	b.EnableVerification()
	harness.RunExperiment(b.submit, b.verify)
}
