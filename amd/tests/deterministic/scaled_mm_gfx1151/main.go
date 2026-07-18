package main

import (
	"encoding/binary"
	"flag"
	"fmt"
	"math"
	"os"
	"regexp"
	"strconv"
	"strings"

	"github.com/sarchlab/mgpusim/v5/amd/benchmarks"
	"github.com/sarchlab/mgpusim/v5/amd/driver"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/samples/runner"
	"github.com/sarchlab/mgpusim/v5/amd/tests/deterministic/internal/harness"
)

var fatbinObjectFlag = flag.String(
	"fatbin-object",
	harness.DefaultFeatherPath("kernel/hip/build/scaled_mm_hip_ext/hip_kernel.cuda.o"),
	"Path to the host object that contains the embedded gfx1151 HIP fatbin.",
)

var hsacoPathFlag = flag.String(
	"hsaco",
	"",
	"Optional path to an extracted HSACO file. If empty, extract from -fatbin-object.",
)

var kernelNameFlag = flag.String(
	"kernel",
	"_ZN12_GLOBAL__N_116scaled_mm_kernelILi1ELi1ELi2ELi1ELi2ELb0ELb0ELb0EEEv"+
		"PK6__halfPKhPKfPKtPtlllii",
	"Kernel symbol to launch.",
)

var kernelConfigFlag = flag.String(
	"kernel-config",
	"",
	"Optional kernel config as block_warps_m,block_warps_n,unroll_k,"+
		"repeat_m,repeat_n,enable_a_wsgr,use_fp8_e5m2[,output_fp16].",
)

var mFlag = flag.Int64("m", 16, "Matrix M dimension.")
var nFlag = flag.Int64("n", 32, "Matrix N dimension.")
var kFlag = flag.Int64("k", 32, "Matrix K dimension.")
var hasScaleFlag = flag.Bool("scale", false, "Enable scale multiplication.")
var hasBiasFlag = flag.Bool("bias", false, "Enable bias addition.")
var inputPatternFlag = flag.String(
	"input-pattern",
	"checker",
	"Input pattern: zero or checker.",
)

var hardwareOutputFlag = flag.String(
	"hardware-output",
	"",
	"Optional path to a raw output buffer captured on gfx1151 hardware.",
)

const (
	kernelArgSize  = 72
	kWaveSize      = 32
	kWmmaM         = 16
	kWmmaN         = 16
	kWmmaK         = 16
	halfByteSize   = 2
	outputByteSize = 2
	scaleByteSize  = 4
)

var kernelConfigPattern = regexp.MustCompile(
	`scaled_mm_kernelILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELb([01])ELb([01])ELb([01])E`,
)

type kernelConfig struct {
	blockWarpsM int
	blockWarpsN int
	unrollK     int
	repeatM     int
	repeatN     int
	enableAWSGR bool
	useFP8E5M2  bool
	outputFP16  bool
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

func (c kernelConfig) bDType() uint32 {
	if c.useFP8E5M2 {
		return 1
	}

	return 0
}

func (c kernelConfig) kernelSymbol() string {
	return fmt.Sprintf(
		"_ZN12_GLOBAL__N_116scaled_mm_kernelILi%dELi%dELi%dELi%dELi%d"+
			"ELb%dELb%dELb%dEEEvPK6__halfPKhPKfPKtPtlllii",
		c.blockWarpsM,
		c.blockWarpsN,
		c.unrollK,
		c.repeatM,
		c.repeatN,
		boolToInt(c.enableAWSGR),
		boolToInt(c.useFP8E5M2),
		boolToInt(c.outputFP16),
	)
}

func (c kernelConfig) String() string {
	return fmt.Sprintf(
		"%d,%d,%d,%d,%d,%t,%t,%t",
		c.blockWarpsM,
		c.blockWarpsN,
		c.unrollK,
		c.repeatM,
		c.repeatN,
		c.enableAWSGR,
		c.useFP8E5M2,
		c.outputFP16,
	)
}

func (c kernelConfig) outputTypeName() string {
	if c.outputFP16 {
		return "fp16"
	}

	return "bf16"
}

type kernelSelection = harness.KernelSelection[kernelConfig]

type Benchmark struct {
	harness.SingleGPU

	kernelName string
	config     kernelConfig

	hsaco *insts.KernelCodeObject

	aData       []byte
	bData       []byte
	scaleData   []byte
	biasData    []byte
	outData     []byte
	expectedOut []byte
}

var _ benchmarks.Benchmark = (*Benchmark)(nil)

func NewBenchmark(driver *driver.Driver, selection kernelSelection) *Benchmark {
	return &Benchmark{
		SingleGPU:  harness.NewSingleGPU(driver),
		kernelName: selection.Name,
		config:     selection.Config,
	}
}

func (b *Benchmark) Verify() {
	b.compareOutput(b.expectedOut, "expected output")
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

	for i := 0; i < len(b.outData); i += outputByteSize {
		got := binary.LittleEndian.Uint16(b.outData[i : i+outputByteSize])
		want := binary.LittleEndian.Uint16(wantBytes[i : i+outputByteSize])
		if got == want {
			continue
		}

		panic(fmt.Sprintf(
			"unexpected %s output at element %d against %s: "+
				"got %#04x (%g), want %#04x (%g)",
			b.config.outputTypeName(),
			i/outputByteSize,
			wantLabel,
			got,
			b.outputBitsToFloat32(got),
			want,
			b.outputBitsToFloat32(want),
		))
	}
}

func (b *Benchmark) Run() {
	b.Driver.SelectGPU(b.Context, b.GPU)
	b.loadProgram()
	b.initInputs()
	b.exec()
	b.compareWithHardwareOutput()
}

func (b *Benchmark) loadProgram() {
	b.hsaco = harness.LoadKernelCodeObject(
		*hsacoPathFlag,
		*fatbinObjectFlag,
		b.kernelName,
		kernelArgSize,
	)
}

func (b *Benchmark) initInputs() {
	aElems := int(*mFlag * *kFlag)
	bElems := int(*kFlag * *nFlag)
	biasElems := int(*nFlag)
	outElems := int(*mFlag * *nFlag)

	b.aData = make([]byte, aElems*halfByteSize)
	b.bData = make([]byte, bElems)
	b.scaleData = make([]byte, scaleByteSize)
	b.biasData = make([]byte, biasElems*outputByteSize)
	b.outData = make([]byte, outElems*outputByteSize)
	b.expectedOut = make([]byte, outElems*outputByteSize)

	switch *inputPatternFlag {
	case "zero":
		if *hasScaleFlag {
			setFloat32Value(b.scaleData, 0, 1.0)
		}
		return
	case "checker":
		b.initCheckerInputs(int(*mFlag), int(*nFlag), int(*kFlag))
		return
	default:
		panic(fmt.Sprintf("unsupported input pattern %q", *inputPatternFlag))
	}
}

type fp8Value struct {
	bits  byte
	value float32
}

var fp8E4M3Values = []fp8Value{
	{bits: 0x38, value: 1.0},
	{bits: 0xb8, value: -1.0},
	{bits: 0x30, value: 0.5},
	{bits: 0xb0, value: -0.5},
	{bits: 0x3c, value: 1.5},
	{bits: 0xbc, value: -1.5},
}

var fp8E5M2Values = []fp8Value{
	{bits: 0x3c, value: 1.0},
	{bits: 0xbc, value: -1.0},
	{bits: 0x38, value: 0.5},
	{bits: 0xb8, value: -0.5},
	{bits: 0x3e, value: 1.5},
	{bits: 0xbe, value: -1.5},
}

func (b *Benchmark) initCheckerInputs(m, n, k int) {
	aVals := make([]float32, m*k)
	bVals := make([]float32, k*n)
	bBits := make([]byte, k*n)
	biasVals := make([]float32, n)
	scaleVal := float32(1.0)
	if *hasScaleFlag {
		scaleVal = 0.5
		setFloat32Value(b.scaleData, 0, scaleVal)
	}

	aPattern := []float32{1.0, -0.5, 0.75, -1.25}
	for row := 0; row < m; row++ {
		for kk := 0; kk < k; kk++ {
			value := aPattern[(row+kk)%len(aPattern)]
			aVals[row*k+kk] = value
			setHalfValue(b.aData, row*k+kk, value)
		}
	}

	fp8Pattern := fp8E4M3Values
	if b.config.useFP8E5M2 {
		fp8Pattern = fp8E5M2Values
	}
	for kk := 0; kk < k; kk++ {
		for col := 0; col < n; col++ {
			entry := fp8Pattern[(kk*3+col)%len(fp8Pattern)]
			bVals[kk*n+col] = entry.value
			bBits[kk*n+col] = entry.bits
		}
	}
	b.packPrepackedB(bBits, n, k)

	if *hasBiasFlag {
		biasPattern := []float32{-0.25, 0.0, 0.25, 0.5}
		for col := 0; col < n; col++ {
			value := biasPattern[col%len(biasPattern)]
			biasVals[col] = value
			b.setOutputValue(b.biasData, col, value)
		}
	}

	for row := 0; row < m; row++ {
		for col := 0; col < n; col++ {
			acc := float32(0)
			for kk := 0; kk < k; kk++ {
				acc += aVals[row*k+kk] * bVals[kk*n+col]
			}

			value := b.roundOutput(acc * scaleVal)
			if *hasBiasFlag {
				value = b.roundOutput(value + biasVals[col])
			}

			b.setOutputValue(b.expectedOut, row*n+col, value)
		}
	}
}

func (b *Benchmark) packPrepackedB(bVals []byte, n, k int) {
	for kkBase := 0; kkBase < k; kkBase += kWmmaK {
		for col := 0; col < n; col++ {
			for kk1 := 0; kk1 < kWmmaK; kk1++ {
				dstElem := kkBase*n + col*kWmmaK + kk1
				srcElem := (kkBase+kk1)*n + col
				b.bData[dstElem] = bVals[srcElem]
			}
		}
	}
}

func (b *Benchmark) exec() {
	aPtr := b.AllocateAndCopy(b.aData)
	bPtr := b.AllocateAndCopy(b.bData)
	scalePtr := b.AllocateAndCopy(b.scaleData)
	biasPtr := b.AllocateAndCopy(b.biasData)
	outPtr := b.AllocateOutput(uint64(len(b.outData)))
	gridX := uint32(*nFlag / b.config.blockN())
	gridY := uint32(*mFlag / b.config.blockM())
	launch := harness.NewLaunchDims(gridX, gridY, 1, b.config.threadsPerBlock(), 1, 1)
	fmt.Printf(
		"scaled_mm_gfx1151: kernel=%s config=%s grid=(%d,%d,1) block=(%d,1,1) "+
			"b_dtype=%d output_dtype=%s scale=%t bias=%t "+
			"hsaco_vgpr=%d hsaco_sgpr=%d lds=%dB kernarg=%dB "+
			"a=%#x (%dB) b=%#x (%dB) out=%#x (%dB)\n",
		b.kernelName,
		b.config,
		gridX,
		gridY,
		b.config.threadsPerBlock(),
		b.config.bDType(),
		b.config.outputTypeName(),
		*hasScaleFlag,
		*hasBiasFlag,
		b.hsaco.WIVgprCount,
		b.hsaco.WFSgprCount,
		b.hsaco.GroupSegmentByteSize,
		b.hsaco.KernargSegmentByteSize,
		aPtr,
		len(b.aData),
		bPtr,
		len(b.bData),
		outPtr,
		len(b.outData),
	)

	args := makeKernelArgs(aPtr, bPtr, scalePtr, biasPtr, outPtr)

	b.Driver.LaunchKernel(
		b.Context,
		b.hsaco,
		launch.GlobalSize(),
		launch.WorkgroupSize(),
		args,
	)

	b.Driver.MemCopyD2H(b.Context, b.outData, outPtr)
}

func makeKernelArgs(aPtr, bPtr, scalePtr, biasPtr, outPtr driver.Ptr) []byte {
	args := make([]byte, kernelArgSize)
	binary.LittleEndian.PutUint64(args[0:8], uint64(aPtr))
	binary.LittleEndian.PutUint64(args[8:16], uint64(bPtr))
	binary.LittleEndian.PutUint64(args[16:24], uint64(scalePtr))
	binary.LittleEndian.PutUint64(args[24:32], uint64(biasPtr))
	binary.LittleEndian.PutUint64(args[32:40], uint64(outPtr))
	binary.LittleEndian.PutUint64(args[40:48], uint64(*mFlag))
	binary.LittleEndian.PutUint64(args[48:56], uint64(*nFlag))
	binary.LittleEndian.PutUint64(args[56:64], uint64(*kFlag))
	binary.LittleEndian.PutUint32(args[64:68], boolToInt(*hasScaleFlag))
	binary.LittleEndian.PutUint32(args[68:72], boolToInt(*hasBiasFlag))
	return args
}

func setFloat32Value(buf []byte, elem int, value float32) {
	offset := elem * scaleByteSize
	binary.LittleEndian.PutUint32(buf[offset:offset+scaleByteSize], math.Float32bits(value))
}

func (b *Benchmark) setOutputValue(buf []byte, elem int, value float32) {
	offset := elem * outputByteSize
	bits := float32ToBFloat16Bits(value)
	if b.config.outputFP16 {
		bits = float32ToHalfBits(value)
	}
	binary.LittleEndian.PutUint16(buf[offset:offset+outputByteSize], bits)
}

func (b *Benchmark) outputBitsToFloat32(bits uint16) float32 {
	if b.config.outputFP16 {
		return halfBitsToFloat32(bits)
	}

	return bfloat16BitsToFloat32(bits)
}

func (b *Benchmark) roundOutput(value float32) float32 {
	if b.config.outputFP16 {
		return halfBitsToFloat32(float32ToHalfBits(value))
	}

	return bfloat16BitsToFloat32(float32ToBFloat16Bits(value))
}

func setHalfValue(buf []byte, elem int, value float32) {
	offset := elem * halfByteSize
	binary.LittleEndian.PutUint16(buf[offset:offset+halfByteSize], float32ToHalfBits(value))
}

func bfloat16BitsToFloat32(bits uint16) float32 {
	return math.Float32frombits(uint32(bits) << 16)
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

func float32ToBFloat16Bits(value float32) uint16 {
	return uint16(math.Float32bits(value) >> 16)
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
		func(config kernelConfig) string { return config.kernelSymbol() },
	)
	if err != nil {
		panic(err)
	}

	return selection
}

func parseKernelConfigCSV(raw string) (kernelConfig, error) {
	parts := strings.Split(raw, ",")
	if len(parts) == 7 {
		raw += ",false"
	} else if len(parts) != 8 {
		return kernelConfig{}, fmt.Errorf(
			"invalid -kernel-config %q: want 7 or 8 comma-separated fields",
			raw,
		)
	}

	ints, fields, err := harness.ParseIntFields(raw, 5, 8)
	if err != nil {
		return kernelConfig{}, err
	}

	enableAWSGR, err := harness.ParseBool(fields[0])
	if err != nil {
		return kernelConfig{}, fmt.Errorf("invalid -kernel-config %q: %w", raw, err)
	}

	useFP8E5M2, err := harness.ParseBool(fields[1])
	if err != nil {
		return kernelConfig{}, fmt.Errorf("invalid -kernel-config %q: %w", raw, err)
	}

	outputFP16, err := harness.ParseBool(fields[2])
	if err != nil {
		return kernelConfig{}, fmt.Errorf("invalid -kernel-config %q: %w", raw, err)
	}

	return kernelConfig{
		blockWarpsM: ints[0],
		blockWarpsN: ints[1],
		unrollK:     ints[2],
		repeatM:     ints[3],
		repeatN:     ints[4],
		enableAWSGR: enableAWSGR,
		useFP8E5M2:  useFP8E5M2,
		outputFP16:  outputFP16,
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
		enableAWSGR: matches[6] == "1",
		useFP8E5M2:  matches[7] == "1",
		outputFP16:  matches[8] == "1",
	}, nil
}

func validateKernelConfig(config kernelConfig) error {
	if config.blockWarpsM <= 0 || config.blockWarpsN <= 0 ||
		config.unrollK <= 0 || config.repeatM <= 0 || config.repeatN <= 0 {
		return fmt.Errorf("kernel config %s must use positive integer fields", config)
	}

	return nil
}

func boolToInt(value bool) uint32 {
	if value {
		return 1
	}

	return 0
}

func main() {
	flag.Parse()
	selection := mustResolveKernelSelection()
	if err := harness.ValidateLaunchDimensions(
		selection.Config,
		selection.Config.threadsPerBlock(),
		selection.Config.blockM(),
		selection.Config.blockN(),
		selection.Config.chunkK(),
		*mFlag,
		*nFlag,
		*kFlag,
	); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}

	r := new(runner.Runner).Init()
	b := NewBenchmark(r.Driver(), selection)
	r.AddBenchmark(b)
	r.Run()
}
