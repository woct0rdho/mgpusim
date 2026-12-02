package main

import (
	"encoding/binary"
	"flag"
	"fmt"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"

	"github.com/sarchlab/mgpusim/v5/amd/insts"
	gpuruntime "github.com/sarchlab/mgpusim/v5/amd/runtime"
	"github.com/sarchlab/mgpusim/v5/amd/tests/deterministic/internal/harness"
)

const (
	uint32ByteSize        = 4
	uint64ByteSize        = 8
	loadElementsPerVector = 4
	hiddenArgOffset       = 76
	hiddenArgEnableOffset = hiddenArgOffset + 64
	waveSize              = 32
	defaultWGX            = 256
	wavesPerWG            = defaultWGX / waveSize
)

type consumerMode int

const (
	consumerDependent consumerMode = iota
	consumerIndependent
)

var hsacoPathFlag = flag.String(
	"hsaco",
	"",
	"Optional path to an extracted HSACO file. If empty, extract from -fatbin-object.",
)

var fatbinObjectFlag = flag.String(
	"fatbin-object",
	defaultFatbinObjectPath(),
	"Path to the host object that contains the embedded load-use probe fatbin.",
)

var kernelNameFlag = flag.String(
	"kernel",
	"",
	"Optional explicit kernel symbol name.",
)

var consumerFlag = flag.String(
	"consumer",
	"dependent",
	"Probe consumer mode: dependent or independent.",
)

var repeatGroupsFlag = flag.Uint(
	"repeat-groups",
	256,
	"Number of timed repeat groups per active load wave.",
)

var loadsPerGroupFlag = flag.Uint(
	"loads-per-group",
	1,
	"Number of vector loads each active load wave executes per repeat group.",
)

var burstLoadsFlag = flag.Uint(
	"burst-loads",
	0,
	"Number of back-to-back loads issued before one vmcnt wait; 0 uses the latency sequence.",
)

var burstKeepFlag = flag.Uint(
	"burst-keep",
	0,
	"Number of vmcnt entries the burst kernel leaves outstanding at its measured wait.",
)

var burstConsumeFlag = flag.Uint(
	"burst-consume",
	0,
	"Burst consumer: 0=checksum, 1=load-only, 2=independent accumulators.",
)

var ringLoadsFlag = flag.Uint(
	"ring-loads",
	0,
	"Reuse this many b128 vectors per wave within a dispatch (16/32/64/128; 0 streams).",
)

var ringWaveMaskFlag = flag.String(
	"ring-wave-mask",
	"0x0",
	"Bitmask of load waves that use ring reuse; other load waves stream.",
)

var preUseFillerOpsFlag = flag.Uint(
	"pre-use-filler-ops",
	0,
	"Number of independent VALU filler ops inserted before the explicit waits and first consumer.",
)

var postUseFillerOpsFlag = flag.Uint(
	"post-use-filler-ops",
	64,
	"Number of independent VALU filler ops inserted between the first consumer and the mandatory late consume.",
)

var loadMaskFlag = flag.String(
	"load-mask",
	"0x1",
	"Bitmask of active load waves within the workgroup.",
)

var valuMaskFlag = flag.String(
	"valu-mask",
	"0x0",
	"Bitmask of active VALU peer waves within the workgroup.",
)

type Benchmark struct {
	sg *harness.SingleGPU

	hsaco             *insts.KernelCodeObject
	inputData         []byte
	waveCycles        []byte
	waveVMCntWaits    []byte
	waveVDSTWaits     []byte
	waveChecksums     []byte
	waveSinks         []byte
	consumer          consumerMode
	burstLoads        uint32
	burstKeep         uint32
	burstConsume      uint32
	ringWaveMask      uint32
	verification      bool
	parsedLoadMask    uint32
	parsedValuMask    uint32
	expectedChecksums [wavesPerWG]uint32
	expectedSinks     [wavesPerWG]uint32
	loadWaveCount     int
	encodedLoadRanks  uint32
}

func sourceDir() string {
	_, file, _, ok := runtime.Caller(0)
	if !ok {
		panic("failed to resolve source path")
	}

	return filepath.Dir(file)
}

func defaultFatbinObjectPath() string {
	return filepath.Join(sourceDir(), "hip", "build", "load_use_delay_probe.cuda.o")
}

func parseConsumerMode(raw string) consumerMode {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "dependent":
		return consumerDependent
	case "independent":
		return consumerIndependent
	default:
		panic(fmt.Sprintf("invalid -consumer %q: want dependent or independent", raw))
	}
}

func kernelNameForConsumer(
	mode consumerMode, preUseFillerOps, postUseFillerOps, ringLoads uint32,
) string {
	var name string
	switch mode {
	case consumerDependent:
		name = "dependent"
	case consumerIndependent:
		name = "independent"
	default:
		panic("unsupported consumer mode")
	}

	suffix := ""
	if ringLoads != 0 {
		suffix = fmt.Sprintf("_ring%d", ringLoads)
	}

	return fmt.Sprintf("load_use_delay_probe_%s_p%d_q%d%s_kernel",
		name, preUseFillerOps, postUseFillerOps, suffix)
}

func NewBenchmark(consumer consumerMode, loadMask, valuMask uint32) *Benchmark {
	b := &Benchmark{
		consumer:       consumer,
		burstLoads:     uint32(*burstLoadsFlag),
		burstKeep:      uint32(*burstKeepFlag),
		burstConsume:   uint32(*burstConsumeFlag),
		ringWaveMask:   parseMask(*ringWaveMaskFlag, "ring-wave-mask"),
		parsedLoadMask: loadMask,
		parsedValuMask: valuMask,
	}
	b.loadWaveCount = countMaskBits(loadMask)
	b.encodedLoadRanks = encodeLoadWaveRanks(loadMask)
	for wave := 0; wave < wavesPerWG; wave++ {
		if waveRunsLoad(wave, loadMask) {
			if b.burstLoads != 0 {
				b.expectedChecksums[wave] = uint32(*repeatGroupsFlag) * b.burstLoads * 4
				if b.burstConsume == 1 {
					b.expectedChecksums[wave] = uint32(*repeatGroupsFlag)
				}
			} else {
				b.expectedChecksums[wave] = uint32(*repeatGroupsFlag) * uint32(*loadsPerGroupFlag) * 5
			}
		}
		if b.burstLoads != 0 && waveRunsLoad(wave, loadMask) {
			b.expectedSinks[wave] = uint32(wave+1) * 0x9e3779b9
		} else {
			b.expectedSinks[wave] = expectedSink(wave, loadMask, valuMask)
		}
	}
	return b
}

func (b *Benchmark) EnableVerification() {
	b.verification = true
}

func (b *Benchmark) Verify() {
	if !b.verification {
		return
	}

	for wave := 0; wave < wavesPerWG; wave++ {
		checksumOffset := wave * uint32ByteSize
		gotChecksum := binary.LittleEndian.Uint32(b.waveChecksums[checksumOffset : checksumOffset+uint32ByteSize])
		if gotChecksum != b.expectedChecksums[wave] {
			panic(fmt.Sprintf(
				"unexpected checksum for wave %d: got %d want %d",
				wave,
				gotChecksum,
				b.expectedChecksums[wave],
			))
		}

		gotSink := binary.LittleEndian.Uint32(b.waveSinks[checksumOffset : checksumOffset+uint32ByteSize])
		if gotSink != b.expectedSinks[wave] {
			panic(fmt.Sprintf(
				"unexpected sink for wave %d: got %#x want %#x",
				wave,
				gotSink,
				b.expectedSinks[wave],
			))
		}
	}
}

func (b *Benchmark) submit(sg *harness.SingleGPU) error {
	b.sg = sg
	b.loadProgram()
	b.initInput()
	b.initOutputs()
	b.exec()
	b.dumpResults()
	return nil
}

func (b *Benchmark) verify(sg *harness.SingleGPU) error {
	b.dumpResults()
	b.Verify()
	return nil
}

func (b *Benchmark) loadProgram() {
	kernelName := *kernelNameFlag
	if kernelName == "" {
		if b.burstLoads != 0 {
			if b.ringWaveMask != 0 {
				kernelName = fmt.Sprintf(
					"load_use_delay_probe_burst%d_ring%d_mask_kernel",
					b.burstLoads, *ringLoadsFlag)
			} else if b.burstConsume != 0 {
				if b.burstLoads != 16 {
					panic("burst consumer modes are implemented for 16 loads")
				}
				kernelName = fmt.Sprintf(
					"load_use_delay_probe_burst%d_consume%d_kernel",
					b.burstLoads, b.burstConsume)
			} else if *ringLoadsFlag != 0 {
				kernelName = fmt.Sprintf(
					"load_use_delay_probe_burst%d_ring%d_kernel",
					b.burstLoads, *ringLoadsFlag)
			} else if b.burstKeep != 0 {
				kernelName = fmt.Sprintf(
					"load_use_delay_probe_burst%d_keep%d_kernel",
					b.burstLoads, b.burstKeep)
			} else {
				kernelName = fmt.Sprintf(
					"load_use_delay_probe_burst%d_kernel", b.burstLoads)
			}
		} else {
			kernelName = kernelNameForConsumer(b.consumer,
				uint32(*preUseFillerOpsFlag), uint32(*postUseFillerOpsFlag),
				uint32(*ringLoadsFlag))
		}
	}
	b.hsaco = harness.LoadKernelCodeObject(*hsacoPathFlag, *fatbinObjectFlag, kernelName, 0)
}

func (b *Benchmark) initInput() {
	elements := inputElementCount(b.parsedLoadMask)
	b.inputData = make([]byte, elements*uint32ByteSize)
	for offset := 0; offset < len(b.inputData); offset += uint32ByteSize {
		binary.LittleEndian.PutUint32(b.inputData[offset:offset+uint32ByteSize], 1)
	}
}

func (b *Benchmark) initOutputs() {
	b.waveCycles = make([]byte, wavesPerWG*uint64ByteSize)
	b.waveVMCntWaits = make([]byte, wavesPerWG*uint32ByteSize)
	b.waveVDSTWaits = make([]byte, wavesPerWG*uint32ByteSize)
	b.waveChecksums = make([]byte, wavesPerWG*uint32ByteSize)
	b.waveSinks = make([]byte, wavesPerWG*uint32ByteSize)
}

//nolint:funlen
func (b *Benchmark) exec() {
	inPtr := b.sg.AllocateAndCopy(b.inputData)
	cyclesPtr := b.sg.AllocateOutput(uint64(len(b.waveCycles)))
	vmcntPtr := b.sg.AllocateOutput(uint64(len(b.waveVMCntWaits)))
	vdstPtr := b.sg.AllocateOutput(uint64(len(b.waveVDSTWaits)))
	checksumsPtr := b.sg.AllocateOutput(uint64(len(b.waveChecksums)))
	sinksPtr := b.sg.AllocateOutput(uint64(len(b.waveSinks)))
	launch := harness.NewLaunchDims(1, 1, 1, defaultWGX, 1, 1)

	fmt.Printf(
		"load_use_delay_probe: consumer=%s kernel=%s grid=(1,1,1) block=(%d,1,1) "+
			"repeat_groups=%d loads_per_group=%d burst_loads=%d burst_keep=%d "+
			"burst_consume=%d ring_loads=%d pre_use_filler_ops=%d post_use_filler_ops=%d "+
			"load_mask=%#x valu_mask=%#x "+
			"input=%#x (%dB) hsaco_vgpr=%d hsaco_sgpr=%d lds=%dB kernarg=%dB "+
			"cycles=%#x vmcnt=%#x vdst=%#x checksums=%#x sinks=%#x\n",
		consumerModeName(b.consumer),
		b.hsaco.Symbol.Name,
		defaultWGX,
		*repeatGroupsFlag,
		*loadsPerGroupFlag,
		*burstLoadsFlag,
		*burstKeepFlag,
		*burstConsumeFlag,
		*ringLoadsFlag,
		*preUseFillerOpsFlag,
		*postUseFillerOpsFlag,
		b.parsedLoadMask,
		b.parsedValuMask,
		inPtr,
		len(b.inputData),
		b.hsaco.WIVgprCount,
		b.hsaco.WFSgprCount,
		b.hsaco.GroupSegmentByteSize,
		b.hsaco.KernargSegmentByteSize,
		cyclesPtr,
		vmcntPtr,
		vdstPtr,
		checksumsPtr,
		sinksPtr,
	)

	b.sg.LaunchKernel(
		b.hsaco,
		launch.GlobalSize(),
		launch.WorkgroupSize(),
		makeKernelArgs(
			b.hsaco.KernargSegmentByteSize,
			cyclesPtr,
			vmcntPtr,
			vdstPtr,
			checksumsPtr,
			sinksPtr,
			inPtr,
			b,
			launch,
		),
	)

	b.sg.EnqueueCopyD2H(b.waveCycles, cyclesPtr)
	b.sg.EnqueueCopyD2H(b.waveVMCntWaits, vmcntPtr)
	b.sg.EnqueueCopyD2H(b.waveVDSTWaits, vdstPtr)
	b.sg.EnqueueCopyD2H(b.waveChecksums, checksumsPtr)
	b.sg.EnqueueCopyD2H(b.waveSinks, sinksPtr)
}

func (b *Benchmark) dumpResults() {
	effectiveLoads := *loadsPerGroupFlag
	if b.burstLoads != 0 {
		effectiveLoads = uint(b.burstLoads)
	}
	loadsPerWave := float64(*repeatGroupsFlag) * float64(effectiveLoads)
	for wave := 0; wave < wavesPerWG; wave++ {
		cycleOffset := wave * uint64ByteSize
		cycles := binary.LittleEndian.Uint64(b.waveCycles[cycleOffset : cycleOffset+uint64ByteSize])
		waitOffset := wave * uint32ByteSize
		vmcnt := binary.LittleEndian.Uint32(b.waveVMCntWaits[waitOffset : waitOffset+uint32ByteSize])
		vdst := binary.LittleEndian.Uint32(b.waveVDSTWaits[waitOffset : waitOffset+uint32ByteSize])
		checksum := binary.LittleEndian.Uint32(b.waveChecksums[waitOffset : waitOffset+uint32ByteSize])

		fmt.Printf(
			"  wave%d: cycles=%d cycles_per_load=%.2f vmcnt_wait_per_load=%.2f vdst_wait_per_load=%.2f checksum=%d\n",
			wave,
			cycles,
			float64(cycles)/loadsPerWave,
			float64(vmcnt)/loadsPerWave,
			float64(vdst)/loadsPerWave,
			checksum,
		)
	}
}

func makeKernelArgs(
	expectedSize uint64,
	cyclesPtr, vmcntPtr, vdstPtr, checksumsPtr, sinksPtr, inPtr gpuruntime.Ptr,
	b *Benchmark,
	launch harness.LaunchDims,
) []byte {
	args := make([]byte, expectedSize)
	binary.LittleEndian.PutUint64(args[0:8], uint64(cyclesPtr))
	binary.LittleEndian.PutUint64(args[8:16], uint64(vmcntPtr))
	binary.LittleEndian.PutUint64(args[16:24], uint64(vdstPtr))
	binary.LittleEndian.PutUint64(args[24:32], uint64(checksumsPtr))
	binary.LittleEndian.PutUint64(args[32:40], uint64(sinksPtr))
	binary.LittleEndian.PutUint64(args[40:48], uint64(inPtr))
	binary.LittleEndian.PutUint32(args[48:52], uint32(*repeatGroupsFlag))
	binary.LittleEndian.PutUint32(args[52:56], uint32(*loadsPerGroupFlag))
	binary.LittleEndian.PutUint32(args[56:60], uint32(*preUseFillerOpsFlag))
	binary.LittleEndian.PutUint32(args[60:64], uint32(*postUseFillerOpsFlag))
	binary.LittleEndian.PutUint32(args[64:68], b.parsedLoadMask)
	consumeOrValuMask := b.parsedValuMask
	if b.burstLoads != 0 {
		consumeOrValuMask = b.burstConsume
		if b.ringWaveMask != 0 {
			consumeOrValuMask = b.ringWaveMask
		}
	}
	binary.LittleEndian.PutUint32(args[68:72], consumeOrValuMask)
	binary.LittleEndian.PutUint32(args[72:76], b.encodedLoadRanks)
	if hiddenArgEnableOffset+2 <= expectedSize {
		harness.WriteDispatchHiddenArgs(args, hiddenArgOffset, launch)
	}
	return args
}

func waveRunsLoad(wave int, loadMask uint32) bool {
	return loadMask&(uint32(1)<<wave) != 0
}

func countMaskBits(mask uint32) int {
	count := 0
	for wave := 0; wave < wavesPerWG; wave++ {
		if waveRunsLoad(wave, mask) {
			count++
		}
	}
	return count
}

func encodeLoadWaveRanks(mask uint32) uint32 {
	encoded := uint32(0)
	nextRank := uint32(0)
	for wave := 0; wave < wavesPerWG; wave++ {
		if !waveRunsLoad(wave, mask) {
			continue
		}
		encoded |= (nextRank & 0xf) << (wave * 4)
		nextRank++
	}
	return encoded
}

func inputElementCount(loadMask uint32) int {
	loads := *loadsPerGroupFlag
	if *burstLoadsFlag != 0 {
		loads = *burstLoadsFlag
	}
	count := countMaskBits(loadMask) * int(*repeatGroupsFlag) * int(loads) * waveSize
	if count == 0 {
		return loadElementsPerVector
	}
	return count * loadElementsPerVector
}

func expectedSink(wave int, loadMask, valuMask uint32) uint32 {
	sink := uint32(wave+1) * 0x9e3779b9
	repeatGroups := uint32(*repeatGroupsFlag)
	loadsPerGroup := uint32(*loadsPerGroupFlag)
	preUseFillerOps := uint32(*preUseFillerOpsFlag)
	postUseFillerOps := uint32(*postUseFillerOpsFlag)

	if waveRunsLoad(wave, loadMask) {
		return sink + repeatGroups*loadsPerGroup*(preUseFillerOps+postUseFillerOps)
	}
	if !waveRunsLoad(wave, valuMask) {
		return sink
	}

	peerOps := preUseFillerOps + postUseFillerOps + 8
	for group := uint32(0); group < repeatGroups; group++ {
		for loadIdx := uint32(0); loadIdx < loadsPerGroup; loadIdx++ {
			salt := (group+1)*0x85ebca6b ^ (loadIdx+1)*0xc2b2ae35
			for i := uint32(0); i < peerOps; i++ {
				sink ^= salt + i + 0x9e3779b9
				sink = sink*1664525 + 1013904223
			}
		}
	}

	return sink
}

func consumerModeName(mode consumerMode) string {
	switch mode {
	case consumerDependent:
		return "dependent"
	case consumerIndependent:
		return "independent"
	default:
		return "unknown"
	}
}

func parseMask(raw string, name string) uint32 {
	value, err := strconv.ParseUint(raw, 0, 32)
	if err != nil {
		panic(fmt.Sprintf("invalid %s %q: %v", name, raw, err))
	}
	mask := uint32(value)
	if mask >= (uint32(1) << wavesPerWG) {
		panic(fmt.Sprintf("%s must use only the low 8 bits", name))
	}
	return mask
}

func validateBurstFlags() {
	if *burstConsumeFlag > 2 {
		panic("-burst-consume must be 0, 1, or 2")
	}
	if *burstConsumeFlag != 0 && *burstKeepFlag != 0 {
		panic("-burst-consume and -burst-keep cannot be combined")
	}
	if *burstConsumeFlag != 0 && *burstLoadsFlag != 16 {
		panic("-burst-consume currently supports 16 loads")
	}

	switch *burstLoadsFlag {
	case 0, 1, 2, 4, 8, 16:
	default:
		panic("-burst-loads must be 0, 1, 2, 4, 8, or 16")
	}

	supportedKeep := *burstKeepFlag == 0 ||
		(*burstLoadsFlag == 8 &&
			(*burstKeepFlag == 2 || *burstKeepFlag == 4 || *burstKeepFlag == 6)) ||
		(*burstLoadsFlag == 16 &&
			(*burstKeepFlag == 4 || *burstKeepFlag == 8 || *burstKeepFlag == 12))
	if !supportedKeep {
		panic("unsupported -burst-keep for this burst depth")
	}
}

func ringWaveMaskEnabled() bool {
	return *ringWaveMaskFlag != "0x0" && *ringWaveMaskFlag != "0"
}

func validateRingFlags() {
	if *ringLoadsFlag == 0 {
		return
	}

	if *burstLoadsFlag != 0 && *burstLoadsFlag != 1 &&
		!(*burstLoadsFlag == 4 && ringWaveMaskEnabled()) {
		panic("-ring-loads requires the latency kernel, burst 1, or burst 4 with -ring-wave-mask")
	}
	switch *ringLoadsFlag {
	case 16, 32, 64, 128:
	default:
		panic("-ring-loads must be 16, 32, 64, or 128")
	}
	if *ringLoadsFlag > *repeatGroupsFlag {
		panic("-ring-loads must not exceed -repeat-groups")
	}
	if *burstLoadsFlag == 0 && (*postUseFillerOpsFlag != 64 ||
		(*ringLoadsFlag != 16 && *ringLoadsFlag != 64)) {
		panic("latency-kernel ring loads require -post-use-filler-ops 64 and ring 16 or 64")
	}

	if !ringWaveMaskEnabled() {
		return
	}
	if *burstLoadsFlag != 1 && *burstLoadsFlag != 4 {
		panic("-ring-wave-mask requires -burst-loads 1 or 4")
	}
	if *ringLoadsFlag != 16 && *ringLoadsFlag != 64 {
		panic("-ring-wave-mask requires -ring-loads 16 or 64")
	}
	rm := parseMask(*ringWaveMaskFlag, "ring-wave-mask")
	loadMask := parseMask(*loadMaskFlag, "load-mask")
	if rm&^loadMask != 0 {
		panic("-ring-wave-mask must select only load waves")
	}
}

func validateFlags() (consumerMode, uint32, uint32) {
	if *repeatGroupsFlag == 0 || *loadsPerGroupFlag == 0 {
		panic("-repeat-groups and -loads-per-group must be positive")
	}
	validateBurstFlags()
	validateRingFlags()

	loadMask := parseMask(*loadMaskFlag, "-load-mask")
	valuMask := parseMask(*valuMaskFlag, "-valu-mask")
	if loadMask == 0 {
		panic("-load-mask must select at least one load wave")
	}
	if loadMask&valuMask != 0 {
		panic("-load-mask and -valu-mask must be disjoint")
	}

	return parseConsumerMode(*consumerFlag), loadMask, valuMask
}

func main() {
	flag.Parse()
	consumer, loadMask, valuMask := validateFlags()

	b := NewBenchmark(consumer, loadMask, valuMask)
	b.EnableVerification()
	harness.RunExperiment(b.submit, b.verify)
}
