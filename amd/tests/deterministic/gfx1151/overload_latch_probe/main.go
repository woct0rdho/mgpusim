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

	"github.com/sarchlab/mgpusim/v5/amd/benchmarks"
	"github.com/sarchlab/mgpusim/v5/amd/driver"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/samples/runner"
	"github.com/sarchlab/mgpusim/v5/amd/tests/deterministic/internal/harness"
)

const (
	float32ByteSize       = 4
	uint32ByteSize        = 4
	loadElementsPerVector = 4
	hiddenArgOffset       = 44
	waveSize              = 32
	defaultKernelName     = "overload_latch_probe_kernel"
	defaultWGX            = 256
	loadWaveMaskEnableBit = uint32(1) << 31
)

var hsacoPathFlag = flag.String(
	"hsaco",
	"",
	"Optional path to an extracted HSACO file. If empty, extract from -fatbin-object.",
)

var fatbinObjectFlag = flag.String(
	"fatbin-object",
	defaultFatbinObjectPath(),
	"Path to the host object that contains the embedded overload-latch probe fatbin.",
)

var kernelNameFlag = flag.String(
	"kernel",
	defaultKernelName,
	"Kernel symbol name.",
)

var phase0GroupsFlag = flag.Uint(
	"phase0-groups",
	8192,
	"Number of repeat groups in phase 0.",
)

var phase1GroupsFlag = flag.Uint(
	"phase1-groups",
	8192,
	"Number of repeat groups in phase 1.",
)

var loadsPerGroupFlag = flag.Uint(
	"loads-per-group",
	1,
	"Number of global_load_b128-equivalent vector loads each load wave executes per repeat group.",
)

var phase0MaskFlag = flag.String(
	"phase0-mask",
	"0x0f",
	"Bitmask of load waves within each workgroup for phase 0.",
)

var phase1MaskFlag = flag.String(
	"phase1-mask",
	"0x1f",
	"Bitmask of load waves within each workgroup for phase 1.",
)

type Benchmark struct {
	harness.SingleGPU

	hsaco        *insts.KernelCodeObject
	inputData    []byte
	outData      []byte
	verification bool
}

var _ benchmarks.Benchmark = (*Benchmark)(nil)

var (
	parsedPhase0Mask uint32
	parsedPhase1Mask uint32
)

func sourceDir() string {
	_, file, _, ok := runtime.Caller(0)
	if !ok {
		panic("failed to resolve source path")
	}

	return filepath.Dir(file)
}

func defaultFatbinObjectPath() string {
	return filepath.Join(sourceDir(), "hip", "build", "overload_latch_probe.cuda.o")
}

func NewBenchmark(driver *driver.Driver) *Benchmark {
	return &Benchmark{SingleGPU: harness.NewSingleGPU(driver)}
}

func (b *Benchmark) EnableVerification() {
	b.verification = true
}

func (b *Benchmark) Verify() {
	if !b.verification {
		return
	}

	for i := 0; i < len(b.outData); i += float32ByteSize {
		gotBits := binary.LittleEndian.Uint32(b.outData[i : i+float32ByteSize])
		wantBits := math.Float32bits(expectedOutput(i / float32ByteSize))
		if gotBits == wantBits {
			continue
		}

		panic(fmt.Sprintf(
			"unexpected output at thread %d: got %g want %g",
			i/float32ByteSize,
			math.Float32frombits(gotBits),
			math.Float32frombits(wantBits),
		))
	}
}

func (b *Benchmark) Run() {
	b.Driver.SelectGPU(b.Context, b.GPU)
	b.loadProgram()
	b.initInput()
	b.initOutput()
	b.exec()
}

func (b *Benchmark) loadProgram() {
	b.hsaco = harness.LoadKernelCodeObject(*hsacoPathFlag, *fatbinObjectFlag, *kernelNameFlag, 0)
}

func (b *Benchmark) initInput() {
	b.inputData = make([]byte, inputElementCount()*uint32ByteSize)
	for offset := 0; offset < len(b.inputData); offset += uint32ByteSize {
		binary.LittleEndian.PutUint32(b.inputData[offset:offset+uint32ByteSize], 1)
	}
}

func (b *Benchmark) initOutput() {
	b.outData = make([]byte, defaultWGX*float32ByteSize)
}

func (b *Benchmark) exec() {
	inPtr := b.AllocateAndCopy(b.inputData)
	outPtr := b.AllocateOutput(uint64(len(b.outData)))
	launch := harness.NewLaunchDims(1, 1, 1, defaultWGX, 1, 1)

	fmt.Printf(
		"overload_latch_probe: kernel=%s grid=(1,1,1) block=(%d,1,1) "+
			"phase0_groups=%d phase1_groups=%d loads_per_group=%d phase0_mask=%#x phase1_mask=%#x "+
			"input=%#x (%dB) hsaco_vgpr=%d hsaco_sgpr=%d lds=%dB kernarg=%dB out=%#x (%dB)\n",
		*kernelNameFlag,
		defaultWGX,
		*phase0GroupsFlag,
		*phase1GroupsFlag,
		*loadsPerGroupFlag,
		parsedPhase0Mask,
		parsedPhase1Mask,
		inPtr,
		len(b.inputData),
		b.hsaco.WIVgprCount,
		b.hsaco.WFSgprCount,
		b.hsaco.GroupSegmentByteSize,
		b.hsaco.KernargSegmentByteSize,
		outPtr,
		len(b.outData),
	)

	b.Driver.LaunchKernel(
		b.Context,
		b.hsaco,
		launch.GlobalSize(),
		launch.WorkgroupSize(),
		makeKernelArgs(b.hsaco.KernargSegmentByteSize, outPtr, inPtr, launch),
	)

	b.Driver.MemCopyD2H(b.Context, b.outData, outPtr)
}

func makeKernelArgs(
	expectedSize uint64,
	outPtr, inPtr driver.Ptr,
	launch harness.LaunchDims,
) []byte {
	args := make([]byte, expectedSize)
	binary.LittleEndian.PutUint64(args[0:8], uint64(outPtr))
	binary.LittleEndian.PutUint64(args[8:16], uint64(inPtr))
	binary.LittleEndian.PutUint32(args[16:20], uint32(*phase0GroupsFlag))
	binary.LittleEndian.PutUint32(args[20:24], uint32(*phase1GroupsFlag))
	binary.LittleEndian.PutUint32(args[24:28], uint32(*loadsPerGroupFlag))
	binary.LittleEndian.PutUint32(args[28:32], loadWaveMaskEnableBit|parsedPhase0Mask)
	binary.LittleEndian.PutUint32(args[32:36], loadWaveMaskEnableBit|parsedPhase1Mask)
	binary.LittleEndian.PutUint32(args[36:40], encodeLoadWaveRanks(parsedPhase0Mask))
	binary.LittleEndian.PutUint32(args[40:44], encodeLoadWaveRanks(parsedPhase1Mask))
	harness.WriteDispatchHiddenArgs(args, hiddenArgOffset, launch)
	return args
}

func expectedOutput(threadID int) float32 {
	waveInWG := (threadID % defaultWGX) / waveSize
	totalGroups := 0
	if waveRunsLoad(waveInWG, parsedPhase0Mask) {
		totalGroups += int(*phase0GroupsFlag)
	}
	if waveRunsLoad(waveInWG, parsedPhase1Mask) {
		totalGroups += int(*phase1GroupsFlag)
	}
	return float32(totalGroups * int(*loadsPerGroupFlag) * loadElementsPerVector)
}

func inputElementCount() int {
	count := bits.OnesCount32(parsedPhase0Mask)*int(*phase0GroupsFlag)*int(*loadsPerGroupFlag)*waveSize +
		bits.OnesCount32(parsedPhase1Mask)*int(*phase1GroupsFlag)*int(*loadsPerGroupFlag)*waveSize
	if count == 0 {
		return loadElementsPerVector
	}
	return count * loadElementsPerVector
}

func waveRunsLoad(waveInWG int, mask uint32) bool {
	return mask&(uint32(1)<<waveInWG) != 0
}

func encodeLoadWaveRanks(mask uint32) uint32 {
	encoded := uint32(0)
	nextRank := uint32(0)
	for waveInWG := 0; waveInWG < defaultWGX/waveSize; waveInWG++ {
		if !waveRunsLoad(waveInWG, mask) {
			continue
		}

		encoded |= (nextRank & 0xf) << (waveInWG * 4)
		nextRank++
	}

	return encoded
}

func validateFlags() {
	if *phase0GroupsFlag == 0 || *phase1GroupsFlag == 0 {
		panic("-phase0-groups and -phase1-groups must be positive")
	}
	if *loadsPerGroupFlag == 0 {
		panic("-loads-per-group must be positive")
	}

	phase0, err := strconv.ParseUint(*phase0MaskFlag, 0, 32)
	if err != nil {
		panic(fmt.Sprintf("invalid -phase0-mask %q: %v", *phase0MaskFlag, err))
	}
	phase1, err := strconv.ParseUint(*phase1MaskFlag, 0, 32)
	if err != nil {
		panic(fmt.Sprintf("invalid -phase1-mask %q: %v", *phase1MaskFlag, err))
	}

	parsedPhase0Mask = uint32(phase0)
	parsedPhase1Mask = uint32(phase1)
	if parsedPhase0Mask >= (uint32(1) << (defaultWGX / waveSize)) {
		panic("-phase0-mask must use only the low 8 bits")
	}
	if parsedPhase1Mask >= (uint32(1) << (defaultWGX / waveSize)) {
		panic("-phase1-mask must use only the low 8 bits")
	}
}

func main() {
	flag.Parse()
	validateFlags()

	r := new(runner.Runner).Init()
	b := NewBenchmark(r.Driver())
	r.AddBenchmark(b)
	r.Run()
}
