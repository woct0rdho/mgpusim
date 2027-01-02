package main

import (
	"encoding/binary"
	"flag"
	"fmt"
	"math"
	"os"
	"regexp"
	"strconv"

	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/kernels"
	gpuruntime "github.com/sarchlab/mgpusim/v5/amd/runtime"
	"github.com/sarchlab/mgpusim/v5/amd/tests/deterministic/internal/harness"
)

var fatbinObjectFlag = flag.String(
	"fatbin-object",
	harness.FindFeatherObject("hip_kernel_fp16.cu.o"),
	"Path to the host object that contains the embedded gfx1151 HIP fatbin.",
)

var hsacoPathFlag = flag.String(
	"hsaco",
	"",
	"Optional path to an extracted HSACO file. If empty, extract from -fatbin-object.",
)

var kernelNameFlag = flag.String(
	"kernel",
	"_ZN12_GLOBAL__N_114mm_fp16_kernelILi1ELi1ELi2ELi1ELi2ELb0ELb0EEEvPK6__halfS3_S3_PS1_llli",
	"Kernel symbol to launch.",
)

var kernelConfigFlag = flag.String(
	"kernel-config",
	"",
	"Optional kernel config as block_warps_m,block_warps_n,unroll_k,repeat_m,repeat_n.",
)

var mFlag = flag.Int64("m", 16, "Matrix M dimension.")
var nFlag = flag.Int64("n", 32, "Matrix N dimension.")
var kFlag = flag.Int64("k", 32, "Matrix K dimension.")
var hasBiasFlag = flag.Bool("bias", false, "Enable bias addition.")
var aWSGRFlag = flag.Int("a-wsgr", -1, "Override kAWsgr specialization (-1=auto, 0=off, 1=on).")
var bPrefetchFlag = flag.Int("b-prefetch", -1, "Override kBPrefetch specialization (-1=auto, 0=off, 1=on).")
var tailFreeFlag = flag.Int("tail-free", -1, "Override kTailFree specialization (-1=auto, 0=off, 1=on).")
var groupMFlag = flag.Int("group-m", 0, "Override group_m block swizzle (0=auto).")
var groupNFlag = flag.Int("group-n", 0, "Override group_n block swizzle (0=auto).")
var wgFirstFlag = flag.Uint64("wg-first", 0, "First flattened work-group index when -wg-end > 0.")
var wgEndFlag = flag.Uint64("wg-end", 0, "Exclusive end work-group index (0=launch entire grid).")
var skipD2HFlag = flag.Bool("skip-d2h", false, "Skip D2H output copy and host output allocation (timing-only runs).")
var inputPatternFlag = flag.String(
	"input-pattern",
	"zero",
	"Input pattern: zero or checker.",
)

var hardwareOutputFlag = flag.String(
	"hardware-output",
	"",
	"Optional path to a raw output buffer captured on gfx1151 hardware.",
)

const (
	kernelArgSize = 68
	kWaveSize     = 32
	kWmmaM        = 16
	kWmmaN        = 16
	kWmmaK        = 16
	halfByteSize  = 2
)

var kernelConfigPattern = regexp.MustCompile(
	`mm_fp16_kernelILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELb([01])ELb([01])ELb([01])E`,
)

// kernelConfig is one autotune tile. The A-WSGR, B-prefetch, and tail-free
// template booleans are derived from the tile and the launch shape, exactly as
// launch_mm_fp16_configured does on the host.
type kernelConfig struct {
	blockWarpsM int
	blockWarpsN int
	unrollK     int
	repeatM     int
	repeatN     int
}

// specialization is the concrete kernel instantiation for one launch shape.
type specialization struct {
	name      string
	aWSGR     bool
	bPrefetch bool
	tailFree  bool
	groupM    int
	groupN    int
	gridX     uint32
}

func (c kernelConfig) aWSGR(m int64) bool {
	if c.blockWarpsN == 1 {
		return false
	}

	if c.repeatM == 1 || c.repeatM >= 8 {
		return false
	}

	if c.repeatM == 2 {
		if c.blockWarpsM > c.blockWarpsN {
			return c.unrollK == 2 || m >= 512
		}
		return false
	}

	return c.blockWarpsM == c.blockWarpsN && c.unrollK == 2
}

func (c kernelConfig) bPrefetch(m, n, k int64) bool {
	blockN := int64(kWmmaN * c.blockWarpsN * c.repeatN)

	if k >= 8192 {
		if c.blockWarpsN >= 4 {
			return true
		}

		if c.blockWarpsM == c.blockWarpsN {
			return m <= 512
		}

		return m <= 256 || m >= 2048
	}

	if k <= 2048 && n >= 8192 {
		if blockN >= 256 {
			return m <= 2048
		}
		return false
	}

	return false
}

func resolveBoolOverride(flagVal int, autoVal bool) bool {
	switch flagVal {
	case -1:
		return autoVal
	case 0:
		return false
	case 1:
		return true
	default:
		panic(fmt.Sprintf("invalid boolean override %d (want -1, 0, or 1)", flagVal))
	}
}

func (c kernelConfig) specialization(m, n, k int64) specialization {
	blockM := c.blockM()
	blockN := c.blockN()
	chunkK := c.chunkK()

	aWSGR := resolveBoolOverride(*aWSGRFlag, c.aWSGR(m))
	bPrefetch := resolveBoolOverride(*bPrefetchFlag, c.bPrefetch(m, n, k))
	autoTailFree := m%blockM == 0 && n%blockN == 0 && k%chunkK == 0
	tailFree := resolveBoolOverride(*tailFreeFlag, autoTailFree)
	if tailFree && !autoTailFree {
		panic(fmt.Sprintf(
			"tail-free=1 requires M%%%d==0, N%%%d==0, K%%%d==0 (got M=%d N=%d K=%d)",
			blockM, blockN, chunkK, m, n, k,
		))
	}

	groupM, groupN := 1, 1
	numMBlocks := (m + blockM - 1) / blockM
	if m <= 512 && numMBlocks > 1 && n*k*2 >= (512<<20) {
		groupM = 8
	}
	if *groupMFlag > 0 {
		groupM = *groupMFlag
	}
	if *groupNFlag > 0 {
		groupN = *groupNFlag
	}

	numNBlocks := (n + blockN - 1) / blockN
	numMGroups := (numMBlocks + int64(groupM) - 1) / int64(groupM)
	numNGroups := (numNBlocks + int64(groupN) - 1) / int64(groupN)
	gridX := uint32(numMGroups * numNGroups * int64(groupM) * int64(groupN))

	return specialization{
		name:      c.formatKernelSymbol(aWSGR, bPrefetch, tailFree),
		aWSGR:     aWSGR,
		bPrefetch: bPrefetch,
		tailFree:  tailFree,
		groupM:    groupM,
		groupN:    groupN,
		gridX:     gridX,
	}
}

func (c kernelConfig) blockM() int64 {
	return int64(kWmmaM * c.blockWarpsM * c.repeatM)
}

func (c kernelConfig) blockN() int64 {
	return int64(kWmmaN * c.blockWarpsN * c.repeatN)
}

func (c kernelConfig) chunkK() int64 {
	return int64(kWmmaK * c.unrollK)
}

func (c kernelConfig) threadsPerBlock() uint16 {
	return uint16(kWaveSize * c.blockWarpsM * c.blockWarpsN)
}

func (c kernelConfig) formatKernelSymbol(aWSGR, bPrefetch, tailFree bool) string {
	return fmt.Sprintf(
		"_ZN12_GLOBAL__N_114mm_fp16_kernelILi%dELi%dELi%dELi%dELi%dELb%dELb%dELb%dEEEvPK6__halfS3_S3_PS1_llliii",
		c.blockWarpsM,
		c.blockWarpsN,
		c.unrollK,
		c.repeatM,
		c.repeatN,
		boolToInt(aWSGR),
		boolToInt(bPrefetch),
		boolToInt(tailFree),
	)
}

func (c kernelConfig) kernelSymbolFor(m, n int64) string {
	return c.specialization(m, n, *kFlag).name
}

func (c kernelConfig) String() string {
	return fmt.Sprintf(
		"%d,%d,%d,%d,%d",
		c.blockWarpsM,
		c.blockWarpsN,
		c.unrollK,
		c.repeatM,
		c.repeatN,
	)
}

type kernelSelection = harness.KernelSelection[kernelConfig]

// Benchmark launches one concrete FP16 gfx1151 kernel specialization.
type Benchmark struct {
	sg *harness.SingleGPU

	kernelName string
	config     kernelConfig

	hsaco *insts.KernelCodeObject

	aData       []byte
	bPrepacked  []byte
	biasData    []byte
	outData     []byte
	outBytes    uint64
	expectedOut []byte
}

func NewBenchmark(selection kernelSelection) *Benchmark {
	return &Benchmark{
		kernelName: selection.Name,
		config:     selection.Config,
	}
}

func (b *Benchmark) specialization() specialization {
	return b.config.specialization(*mFlag, *nFlag, *kFlag)
}

func (b *Benchmark) compareWithHardwareOutput() {
	if *hardwareOutputFlag == "" {
		return
	}

	hardwareOut, err := os.ReadFile(*hardwareOutputFlag)
	if err != nil {
		panic(err)
	}

	b.compareOutput(hardwareOut, fmt.Sprintf("hardware output %q", *hardwareOutputFlag))
}

func (b *Benchmark) compareOutput(wantBytes []byte, wantLabel string) {
	if len(wantBytes) != len(b.outData) {
		panic(fmt.Sprintf(
			"unexpected %s size: got %dB, want %dB",
			wantLabel,
			len(wantBytes),
			len(b.outData),
		))
	}

	for i := 0; i < len(b.outData); i += halfByteSize {
		got := binary.LittleEndian.Uint16(b.outData[i : i+halfByteSize])
		want := binary.LittleEndian.Uint16(wantBytes[i : i+halfByteSize])
		if got == want {
			continue
		}

		panic(fmt.Sprintf(
			"unexpected output at half %d against %s: got %#04x (%g), want %#04x (%g)",
			i/halfByteSize,
			wantLabel,
			got,
			halfBitsToFloat32(got),
			want,
			halfBitsToFloat32(want),
		))
	}
}

func (b *Benchmark) submit(sg *harness.SingleGPU) error {
	b.sg = sg
	b.loadProgram()
	b.initInputs()
	b.exec()
	return nil
}

func (b *Benchmark) verify(sg *harness.SingleGPU) error {
	b.compareWithHardwareOutput()
	b.compareOutput(b.expectedOut, "expected output")
	return nil
}

func (b *Benchmark) loadProgram() {
	if *kernelConfigFlag != "" {
		b.kernelName = b.specialization().name
	}
	b.hsaco = harness.LoadKernelCodeObject(
		*hsacoPathFlag,
		*fatbinObjectFlag,
		b.kernelName,
		kernelArgSize,
	)
}

func (b *Benchmark) initInputs() {
	aElems := int(*mFlag * *kFlag)
	kPad := ((*kFlag + 127) / 128) * 128
	bElems := int(kPad * *nFlag)
	biasElems := int(*nFlag)
	outElems := int(*mFlag * *nFlag)

	b.aData = make([]byte, aElems*halfByteSize)
	b.bPrepacked = make([]byte, bElems*halfByteSize)
	b.biasData = make([]byte, biasElems*halfByteSize)
	b.outBytes = uint64(outElems) * halfByteSize
	if !*skipD2HFlag {
		b.outData = make([]byte, b.outBytes)
		b.expectedOut = make([]byte, b.outBytes)
	}

	switch *inputPatternFlag {
	case "zero":
		return
	case "checker":
		b.initCheckerInputs(int(*mFlag), int(*nFlag), int(*kFlag))
		return
	default:
		panic(fmt.Sprintf("unsupported input pattern %q", *inputPatternFlag))
	}
}

func (b *Benchmark) initCheckerInputs(m, n, k int) {
	aVals := make([]float32, m*k)
	bVals := make([]float32, k*n)
	biasVals := make([]float32, n)

	for row := 0; row < m; row++ {
		for kk := 0; kk < k; kk++ {
			aVals[row*k+kk] = float32((row + kk) & 1)
			setHalfValue(b.aData, row*k+kk, aVals[row*k+kk])
		}
	}

	for kk := 0; kk < k; kk++ {
		for col := 0; col < n; col++ {
			bVals[kk*n+col] = float32((kk + col) & 1)
		}
	}
	b.packPrepackedB(bVals, n, k)

	if *hasBiasFlag {
		for col := 0; col < n; col++ {
			biasVals[col] = float32(col & 1)
			setHalfValue(b.biasData, col, biasVals[col])
		}
	}

	for row := 0; row < m; row++ {
		for col := 0; col < n; col++ {
			acc := float32(0)
			for kk := 0; kk < k; kk++ {
				acc += aVals[row*k+kk] * bVals[kk*n+col]
			}
			if *hasBiasFlag {
				acc += biasVals[col]
			}
			setHalfValue(b.expectedOut, row*n+col, acc)
		}
	}
}

func (b *Benchmark) packPrepackedB(bVals []float32, n, k int) {
	for kkBase := 0; kkBase < k; kkBase += 8 {
		for col := 0; col < n; col++ {
			for kk1 := 0; kk1 < 8; kk1++ {
				dstElem := kkBase*n + col*8 + kk1
				srcElem := (kkBase+kk1)*n + col
				setHalfValue(b.bPrepacked, dstElem, bVals[srcElem])
			}
		}
	}
}

func (b *Benchmark) exec() {
	aPtr := b.sg.AllocateAndCopy(b.aData)
	bPtr := b.sg.AllocateAndCopy(b.bPrepacked)
	biasPtr := b.sg.AllocateAndCopy(b.biasData)
	outPtr := b.sg.AllocateOutput(b.outBytes)
	spec := b.specialization()
	var selection kernels.WGSelection
	wgRange := fmt.Sprintf("[0,%d)", spec.gridX)
	if *wgEndFlag > 0 {
		selection = kernels.WGSelection{
			Partitioned: true,
			First:       *wgFirstFlag,
			End:         *wgEndFlag,
		}
		wgRange = fmt.Sprintf("[%d,%d)", selection.First, selection.End)
	}
	fmt.Printf(
		"mm_fp16_gfx1151: kernel=%s config=%s grid=(%d,1,1) wg_range=%s block=(%d,1,1) "+
			"a_wsgr=%t b_prefetch=%t tail_free=%t group=(%d,%d) "+
			"hsaco_vgpr=%d hsaco_sgpr=%d lds=%dB kernarg=%dB "+
			"a=%#x (%dB) b=%#x (%dB) bias=%#x (%dB) out=%#x (%dB)\n",
		b.kernelName,
		b.config,
		spec.gridX,
		wgRange,
		b.config.threadsPerBlock(),
		spec.aWSGR,
		spec.bPrefetch,
		spec.tailFree,
		spec.groupM,
		spec.groupN,
		b.hsaco.WIVgprCount,
		b.hsaco.WFSgprCount,
		b.hsaco.GroupSegmentByteSize,
		b.hsaco.KernargSegmentByteSize,
		aPtr, len(b.aData),
		bPtr, len(b.bPrepacked),
		biasPtr, len(b.biasData),
		outPtr, b.outBytes,
	)

	args := makeKernelArgs(aPtr, bPtr, biasPtr, outPtr, spec)

	globalSize := [3]uint32{spec.gridX * uint32(b.config.threadsPerBlock()), 1, 1}
	groupSize := [3]uint16{b.config.threadsPerBlock(), 1, 1}
	if selection.Partitioned {
		b.sg.LaunchKernelWithSelection(b.hsaco, globalSize, groupSize, args, selection)
	} else {
		b.sg.LaunchKernel(b.hsaco, globalSize, groupSize, args)
	}

	if !*skipD2HFlag {
		b.sg.EnqueueCopyD2H(b.outData, outPtr)
	}
}

func makeKernelArgs(
	aPtr, bPtr, biasPtr, outPtr gpuruntime.Ptr,
	spec specialization,
) []byte {
	args := make([]byte, kernelArgSize)
	binary.LittleEndian.PutUint64(args[0:8], uint64(aPtr))
	binary.LittleEndian.PutUint64(args[8:16], uint64(bPtr))
	binary.LittleEndian.PutUint64(args[16:24], uint64(biasPtr))
	binary.LittleEndian.PutUint64(args[24:32], uint64(outPtr))
	binary.LittleEndian.PutUint64(args[32:40], uint64(*mFlag))
	binary.LittleEndian.PutUint64(args[40:48], uint64(*nFlag))
	binary.LittleEndian.PutUint64(args[48:56], uint64(*kFlag))
	if *hasBiasFlag {
		binary.LittleEndian.PutUint32(args[56:60], 1)
	}
	binary.LittleEndian.PutUint32(args[60:64], uint32(spec.groupM))
	binary.LittleEndian.PutUint32(args[64:68], uint32(spec.groupN))
	return args
}

func setHalfValue(buf []byte, elem int, value float32) {
	offset := elem * halfByteSize
	binary.LittleEndian.PutUint16(buf[offset:offset+halfByteSize], float32ToHalfBits(value))
}

func halfBitsToFloat32(h uint16) float32 {
	sign := uint32(h>>15) & 0x1
	exp := uint32(h>>10) & 0x1f
	frac := uint32(h & 0x03ff)

	var bits uint32
	switch {
	case exp == 0:
		if frac == 0 {
			bits = sign << 31
			break
		}

		exp = 127 - 15 + 1
		for frac&0x0400 == 0 {
			frac <<= 1
			exp--
		}
		frac &= 0x03ff
		bits = (sign << 31) | (exp << 23) | (frac << 13)
	case exp == 0x1f:
		bits = (sign << 31) | 0x7f800000 | (frac << 13)
	default:
		bits = (sign << 31) | ((exp + (127 - 15)) << 23) | (frac << 13)
	}

	return math.Float32frombits(bits)
}

func float32ToHalfBits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 31) & 0x1)
	exp := int((bits >> 23) & 0xff)
	frac := bits & 0x7fffff

	var halfExp uint16
	var halfFrac uint16

	switch {
	case exp == 0:
		halfExp = 0
		halfFrac = 0
	case exp == 0xff:
		halfExp = 31
		if frac != 0 {
			halfFrac = 1
		}
	default:
		newExp := exp - 127 + 15
		switch {
		case newExp >= 31:
			halfExp = 31
			halfFrac = 0
		case newExp <= 0:
			halfExp = 0
			halfFrac = 0
		default:
			halfExp = uint16(newExp)
			halfFrac = uint16(frac >> 13)
		}
	}

	return (sign << 15) | (halfExp << 10) | halfFrac
}

func mustResolveKernelSelection() kernelSelection {
	selection, err := harness.ResolveKernelSelection(
		*kernelConfigFlag,
		*kernelNameFlag,
		parseKernelConfigCSV,
		parseKernelConfigFromSymbol,
		validateKernelConfig,
		func(config kernelConfig) string {
			return config.kernelSymbolFor(*mFlag, *nFlag)
		},
	)
	if err != nil {
		panic(err)
	}

	return selection
}

func parseKernelConfigCSV(raw string) (kernelConfig, error) {
	ints, _, err := harness.ParseIntFields(raw, 5, 5)
	if err != nil {
		return kernelConfig{}, err
	}

	return kernelConfig{
		blockWarpsM: ints[0],
		blockWarpsN: ints[1],
		unrollK:     ints[2],
		repeatM:     ints[3],
		repeatN:     ints[4],
	}, nil
}

func parseKernelConfigFromSymbol(symbol string) (kernelConfig, error) {
	matches := kernelConfigPattern.FindStringSubmatch(symbol)
	if matches == nil {
		return kernelConfig{}, fmt.Errorf(
			"failed to derive launch config from kernel symbol %q; pass -kernel-config explicitly",
			symbol,
		)
	}

	ints := make([]int, 5)
	for i := 0; i < 5; i++ {
		value, err := strconv.Atoi(matches[i+1])
		if err != nil {
			return kernelConfig{}, fmt.Errorf(
				"failed to parse kernel symbol %q field %d: %w",
				symbol,
				i,
				err,
			)
		}
		ints[i] = value
	}

	return kernelConfig{
		blockWarpsM: ints[0],
		blockWarpsN: ints[1],
		unrollK:     ints[2],
		repeatM:     ints[3],
		repeatN:     ints[4],
	}, nil
}

func validateKernelConfig(config kernelConfig) error {
	if config.blockWarpsM <= 0 || config.blockWarpsN <= 0 ||
		config.unrollK <= 0 || config.repeatM <= 0 || config.repeatN <= 0 {
		return fmt.Errorf("kernel config %s must use positive integer fields", config)
	}

	return nil
}

func boolToInt(value bool) int {
	if value {
		return 1
	}

	return 0
}

func validateMMFP16Launch(config kernelConfig, spec specialization) error {
	if config.threadsPerBlock() > 1024 {
		return fmt.Errorf("kernel config %s exceeds 1024 threads per block", config)
	}
	if *mFlag <= 0 || *nFlag < kWmmaN || *nFlag%kWmmaN != 0 || *kFlag < kWmmaK || *kFlag%kWmmaK != 0 {
		return fmt.Errorf(
			"mm_fp16 requires M>=1, N>=16 (multiple of 16), K>=16 (multiple of 16); got M=%d N=%d K=%d",
			*mFlag, *nFlag, *kFlag,
		)
	}
	if *wgEndFlag > 0 {
		if *wgFirstFlag >= *wgEndFlag || *wgEndFlag > uint64(spec.gridX) {
			return fmt.Errorf(
				"invalid work-group slice [%d,%d) for gridX=%d",
				*wgFirstFlag, *wgEndFlag, spec.gridX,
			)
		}
	}
	if *skipD2HFlag && (*hardwareOutputFlag != "" || *inputPatternFlag != "zero") {
		return fmt.Errorf("-skip-d2h is only valid for timing runs with -input-pattern=zero and no -hardware-output")
	}
	return nil
}

func main() {
	flag.Parse()
	selection := mustResolveKernelSelection()
	spec := selection.Config.specialization(*mFlag, *nFlag, *kFlag)
	if err := validateMMFP16Launch(selection.Config, spec); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}

	b := NewBenchmark(selection)
	var verifyFn func(*harness.SingleGPU) error
	if !*skipD2HFlag {
		verifyFn = b.verify
	}
	harness.RunExperiment(b.submit, verifyFn)
}
