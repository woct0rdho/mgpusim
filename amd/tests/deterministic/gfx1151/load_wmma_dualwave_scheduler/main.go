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
	hiddenArgOffset       = 52
	pipeHiddenArgOffset   = 48
	waveSize              = 32
	wmmaOpsPerRepeatGroup = 8
	wmmaProductsPerWMMAOp = 16
	defaultRepeatGroups   = 16384
	defaultLoadsPerGroup  = 1
	defaultKernelName     = "load_wmma_dualwave_scheduler_kernel"
	defaultWGX            = 256
	defaultLoadWaveCount  = -1
	defaultLDSPitch       = 144
	defaultWMMAPerFrag    = 1
	loadWaveMaskEnableBit = uint32(1) << 31
	stagedFragmentHalfOne = uint32(0x3c003c00)
)

type kernelMode uint32

const (
	modeOverlap kernelMode = iota
	modeWMMAOnly
	modeLoadOnly
	modeStaged
	modePipelined
)

type schedulePolicy uint32

const (
	scheduleLockstep schedulePolicy = iota
	scheduleDephase
	scheduleClause
	scheduleSetprio
	scheduleSleepWakeup
	schedulePartialWait
)

var hsacoPathFlag = flag.String(
	"hsaco",
	"",
	"Optional path to an extracted HSACO file. If empty, extract from -fatbin-object.",
)

var fatbinObjectFlag = flag.String(
	"fatbin-object",
	defaultFatbinObjectPath(),
	"Path to the host object that contains the embedded scheduler microbenchmark fatbin.",
)

var kernelNameFlag = flag.String(
	"kernel",
	defaultKernelName,
	"Kernel symbol name.",
)

var repeatGroupsFlag = flag.Uint(
	"repeat-groups",
	defaultRepeatGroups,
	"Number of steady-state repeat groups each wave executes.",
)

var loadsPerGroupFlag = flag.Uint(
	"loads-per-group",
	defaultLoadsPerGroup,
	"Number of global_load_b128-equivalent vector loads each load wave executes per repeat group.",
)

var modeFlag = flag.String(
	"mode",
	"overlap",
	"Kernel mode: overlap, wmma-only, load-only, staged, or pipelined.",
)

var ldsPitchFlag = flag.Uint(
	"lds-pitch",
	defaultLDSPitch,
	"LDS fragment row pitch in bytes for staged/pipelined mode.",
)

var wmmaPerFragmentFlag = flag.Uint(
	"wmma-per-fragment",
	defaultWMMAPerFrag,
	"Number of WMMAs applied to each LDS-loaded fragment in staged/pipelined mode.",
)

var scheduleFlag = flag.String(
	"schedule",
	"lockstep",
	"Staged/pipelined schedule policy: lockstep, dephase, clause, setprio, sleepwakeup, or partialwait.",
)

var ringGroupsFlag = flag.Uint(
	"ring-groups",
	0,
	"Ring modulo in groups for pipelined mode (0 = streaming warm MALL; power-of-2 = L0V ring).",
)

var loadWaveCountFlag = flag.Int(
	"load-wave-count",
	defaultLoadWaveCount,
	"Optional total number of load waves per workgroup. If unset, derive from -mode.",
)

var loadWaveMaskFlag = flag.String(
	"load-wave-mask",
	"",
	"Optional bitmask of load waves within each workgroup. If set, overrides -load-wave-count.",
)

var gridXFlag = flag.Uint(
	"grid-x",
	1,
	"Grid size X in workgroups.",
)

var wgXFlag = flag.Uint(
	"wg-x",
	defaultWGX,
	"Workgroup size X in threads. This probe requires 256 threads to create two paired waves per SIMD.",
)

type Benchmark struct {
	sg *harness.SingleGPU

	hsaco        *insts.KernelCodeObject
	inputData    []byte
	inputVectors int
	outData      []byte
	mode         kernelMode
	verification bool
}

var (
	parsedLoadWaveMask uint32
	hasLoadWaveMask    bool
	parsedSchedule     schedulePolicy
)

func (m kernelMode) String() string {
	switch m {
	case modeOverlap:
		return "overlap"
	case modeWMMAOnly:
		return "wmma-only"
	case modeLoadOnly:
		return "load-only"
	case modeStaged:
		return "staged"
	case modePipelined:
		return "pipelined"
	default:
		panic(fmt.Sprintf("unsupported mode %d", uint32(m)))
	}
}

func (p schedulePolicy) String() string {
	switch p {
	case scheduleLockstep:
		return "lockstep"
	case scheduleDephase:
		return "dephase"
	case scheduleClause:
		return "clause"
	case scheduleSetprio:
		return "setprio"
	case scheduleSleepWakeup:
		return "sleepwakeup"
	case schedulePartialWait:
		return "partialwait"
	default:
		panic(fmt.Sprintf("unsupported schedule policy %d", uint32(p)))
	}
}

func parseSchedulePolicy(raw string) schedulePolicy {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "lockstep":
		return scheduleLockstep
	case "dephase":
		return scheduleDephase
	case "clause":
		return scheduleClause
	case "setprio":
		return scheduleSetprio
	case "sleepwakeup":
		return scheduleSleepWakeup
	case "partialwait":
		return schedulePartialWait
	default:
		panic(fmt.Sprintf("invalid -schedule %q", raw))
	}
}

func sourceDir() string {
	_, file, _, ok := runtime.Caller(0)
	if !ok {
		panic("failed to resolve source path")
	}

	return filepath.Dir(file)
}

func defaultFatbinObjectPath() string {
	return filepath.Join(sourceDir(), "hip", "build", "load_wmma_dualwave_scheduler.cuda.o")
}

func parseKernelMode(raw string) kernelMode {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "overlap":
		return modeOverlap
	case "wmma-only":
		return modeWMMAOnly
	case "load-only":
		return modeLoadOnly
	case "staged":
		return modeStaged
	case "pipelined":
		return modePipelined
	default:
		panic(fmt.Sprintf("invalid -mode %q: want overlap, wmma-only, load-only, staged, or pipelined", raw))
	}
}

func NewBenchmark(mode kernelMode) *Benchmark {
	return &Benchmark{
		mode: mode,
	}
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
		wantBits := math.Float32bits(expectedOutput(i/float32ByteSize, b.mode))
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

func (b *Benchmark) submit(sg *harness.SingleGPU) error {
	b.sg = sg
	b.loadProgram()
	b.initInput()
	b.initOutput()
	b.exec()
	return nil
}

func (b *Benchmark) verify(sg *harness.SingleGPU) error {
	b.Verify()
	return nil
}

func resolvedKernelName(mode kernelMode) string {
	if mode != modePipelined {
		return *kernelNameFlag
	}
	suffix := "std"
	if parsedSchedule == scheduleClause {
		suffix = "clause"
	} else if parsedSchedule == schedulePartialWait {
		suffix = "partial"
	}
	return fmt.Sprintf("load_wmma_pipe_l%d_w%d_%s", *loadsPerGroupFlag, *wmmaPerFragmentFlag, suffix)
}

func (b *Benchmark) loadProgram() {
	b.hsaco = harness.LoadKernelCodeObject(*hsacoPathFlag, *fatbinObjectFlag, resolvedKernelName(b.mode), 0)
}

func (b *Benchmark) initInput() {
	b.inputVectors = inputVectorCount(b.mode)
	b.inputData = make([]byte, b.inputVectors*loadElementsPerVector*uint32ByteSize)
	word := uint32(1)
	if b.mode == modeStaged || b.mode == modePipelined {
		word = stagedFragmentHalfOne
	}
	for offset := 0; offset < len(b.inputData); offset += uint32ByteSize {
		binary.LittleEndian.PutUint32(b.inputData[offset:offset+uint32ByteSize], word)
	}
}

func (b *Benchmark) initOutput() {
	threadCount := int(*gridXFlag * *wgXFlag)
	b.outData = make([]byte, threadCount*float32ByteSize)
}

func (b *Benchmark) exec() {
	inPtr := b.sg.AllocateAndCopy(b.inputData)
	outPtr := b.sg.AllocateOutput(uint64(len(b.outData)))
	launch := harness.NewLaunchDims(uint32(*gridXFlag), 1, 1, uint16(*wgXFlag), 1, 1)

	fmt.Printf(
		"load_wmma_dualwave_scheduler: mode=%s kernel=%s grid=(%d,1,1) block=(%d,1,1) "+
			"repeat_groups=%d loads_per_group=%d load_wave_count=%d load_wave_mask=%#x "+
			"lds_pitch=%d wmma_per_fragment=%d schedule=%s ring_groups=%d input_vectors=%d "+
			"input=%#x (%dB) hsaco_vgpr=%d hsaco_sgpr=%d "+
			"lds=%dB kernarg=%dB out=%#x (%dB)\n",
		b.mode,
		resolvedKernelName(b.mode),
		*gridXFlag,
		*wgXFlag,
		*repeatGroupsFlag,
		*loadsPerGroupFlag,
		effectiveLoadWaveCount(b.mode),
		loadWaveMaskBits(),
		*ldsPitchFlag,
		*wmmaPerFragmentFlag,
		parsedSchedule,
		*ringGroupsFlag,
		b.inputVectors,
		inPtr,
		len(b.inputData),
		b.hsaco.WIVgprCount,
		b.hsaco.WFSgprCount,
		b.hsaco.GroupSegmentByteSize,
		b.hsaco.KernargSegmentByteSize,
		outPtr,
		len(b.outData),
	)

	b.sg.LaunchKernel(
		b.hsaco,
		launch.GlobalSize(),
		launch.WorkgroupSize(),
		makeKernelArgs(b.hsaco.KernargSegmentByteSize, outPtr, inPtr, b.mode, launch),
	)

	b.sg.EnqueueCopyD2H(b.outData, outPtr)
}

func makeKernelArgs(
	expectedSize uint64,
	outPtr, inPtr gpuruntime.Ptr,
	mode kernelMode,
	launch harness.LaunchDims,
) []byte {
	args := make([]byte, expectedSize)
	binary.LittleEndian.PutUint64(args[0:8], uint64(outPtr))
	binary.LittleEndian.PutUint64(args[8:16], uint64(inPtr))
	binary.LittleEndian.PutUint32(args[16:20], uint32(*repeatGroupsFlag))
	if mode == modePipelined {
		binary.LittleEndian.PutUint32(args[20:24], uint32(effectiveLoadWaveCount(mode)))
		binary.LittleEndian.PutUint32(args[24:28], effectiveLoadWaveMask())
		binary.LittleEndian.PutUint32(args[28:32], effectiveLoadWaveRanks(mode))
		binary.LittleEndian.PutUint32(args[32:36], uint32(*ldsPitchFlag))
		binary.LittleEndian.PutUint32(args[36:40], uint32(parsedSchedule))
		binary.LittleEndian.PutUint32(args[40:44], uint32(*ringGroupsFlag))
		harness.WriteDispatchHiddenArgs(args, pipeHiddenArgOffset, launch)
		return args
	}
	binary.LittleEndian.PutUint32(args[20:24], uint32(mode))
	binary.LittleEndian.PutUint32(args[24:28], uint32(*loadsPerGroupFlag))
	binary.LittleEndian.PutUint32(args[28:32], uint32(effectiveLoadWaveCount(mode)))
	binary.LittleEndian.PutUint32(args[32:36], effectiveLoadWaveMask())
	binary.LittleEndian.PutUint32(args[36:40], effectiveLoadWaveRanks(mode))
	binary.LittleEndian.PutUint32(args[40:44], uint32(*ldsPitchFlag))
	binary.LittleEndian.PutUint32(args[44:48], uint32(*wmmaPerFragmentFlag))
	binary.LittleEndian.PutUint32(args[48:52], uint32(parsedSchedule))
	harness.WriteDispatchHiddenArgs(args, hiddenArgOffset, launch)
	return args
}

func expectedOutput(threadID int, mode kernelMode) float32 {
	if mode == modeStaged || mode == modePipelined {
		return float32(*repeatGroupsFlag * *wmmaPerFragmentFlag * wmmaProductsPerWMMAOp)
	}

	waveInWG := (threadID % int(*wgXFlag)) / waveSize
	if waveRunsLoad(waveInWG, mode) {
		return float32(*repeatGroupsFlag * *loadsPerGroupFlag * loadElementsPerVector)
	}

	if mode == modeLoadOnly {
		return 0
	}

	return float32(*repeatGroupsFlag * wmmaOpsPerRepeatGroup * wmmaProductsPerWMMAOp)
}

func waveRunsLoad(waveInWG int, mode kernelMode) bool {
	if hasLoadWaveMask {
		return parsedLoadWaveMask&(uint32(1)<<waveInWG) != 0
	}

	loadWaveCount := effectiveLoadWaveCount(mode)
	return waveInWG < loadWaveCount
}

func inputVectorCount(mode kernelMode) int {
	loadWavesPerWG := effectiveLoadWaveCount(mode)
	if loadWavesPerWG == 0 {
		return 1
	}

	groupsPerWave := int(*repeatGroupsFlag)
	if mode == modePipelined {
		if *ringGroupsFlag != 0 {
			groupsPerWave = int(*ringGroupsFlag)
		} else {
			groupsPerWave = int(*repeatGroupsFlag) + 1
		}
	}

	return int(*gridXFlag) * loadWavesPerWG * groupsPerWave * int(*loadsPerGroupFlag) * waveSize
}

func effectiveLoadWaveCount(mode kernelMode) int {
	if hasLoadWaveMask {
		return bits.OnesCount32(parsedLoadWaveMask)
	}

	if *loadWaveCountFlag >= 0 {
		return *loadWaveCountFlag
	}

	switch mode {
	case modeOverlap:
		return wavesPerWorkgroup() / 2
	case modeWMMAOnly:
		return 0
	case modeLoadOnly, modeStaged, modePipelined:
		return wavesPerWorkgroup()
	default:
		panic(fmt.Sprintf("unsupported mode %d", uint32(mode)))
	}
}

func effectiveLoadWaveMask() uint32 {
	if !hasLoadWaveMask {
		return 0
	}

	return loadWaveMaskEnableBit | parsedLoadWaveMask
}

func effectiveLoadWaveRanks(mode kernelMode) uint32 {
	encoded := uint32(0)
	nextRank := uint32(0)
	for waveInWG := 0; waveInWG < wavesPerWorkgroup(); waveInWG++ {
		if !waveRunsLoad(waveInWG, mode) {
			continue
		}

		encoded |= (nextRank & 0xf) << (waveInWG * 4)
		nextRank++
	}

	return encoded
}

func loadWaveMaskBits() uint32 {
	if !hasLoadWaveMask {
		return 0
	}

	return parsedLoadWaveMask
}

func wavesPerWorkgroup() int {
	return int(*wgXFlag) / waveSize
}

func validateFlags() kernelMode {
	if *gridXFlag == 0 {
		panic("-grid-x must be positive")
	}

	if *wgXFlag != defaultWGX {
		panic("-wg-x must be 256 to guarantee one load wave and one WMMA wave per SIMD")
	}

	if *repeatGroupsFlag == 0 {
		panic("-repeat-groups must be positive")
	}

	if *loadsPerGroupFlag == 0 {
		panic("-loads-per-group must be positive")
	}
	if *wmmaPerFragmentFlag == 0 || *wmmaPerFragmentFlag > 8 {
		panic("-wmma-per-fragment must be between 1 and 8")
	}
	if *ldsPitchFlag < 16 || *ldsPitchFlag > 256 || (*ldsPitchFlag%16) != 0 {
		panic("-lds-pitch must be a multiple of 16 between 16 and 256")
	}

	parsedSchedule = parseSchedulePolicy(*scheduleFlag)

	if *loadWaveCountFlag < defaultLoadWaveCount || *loadWaveCountFlag > wavesPerWorkgroup() {
		panic(fmt.Sprintf("-load-wave-count must be between 0 and %d", wavesPerWorkgroup()))
	}

	if *loadWaveMaskFlag != "" {
		value, err := strconv.ParseUint(*loadWaveMaskFlag, 0, 32)
		if err != nil {
			panic(fmt.Sprintf("invalid -load-wave-mask %q: %v", *loadWaveMaskFlag, err))
		}

		parsedLoadWaveMask = uint32(value)
		hasLoadWaveMask = true
		if parsedLoadWaveMask >= (uint32(1) << wavesPerWorkgroup()) {
			panic("-load-wave-mask must use only the low 8 bits")
		}
	}

	if *ringGroupsFlag != 0 && (*ringGroupsFlag&(*ringGroupsFlag-1)) != 0 {
		panic("-ring-groups must be 0 or a power of two")
	}

	return parseKernelMode(*modeFlag)
}

func main() {
	flag.Parse()
	mode := validateFlags()

	b := NewBenchmark(mode)
	b.EnableVerification()
	harness.RunExperiment(b.submit, b.verify)
}
