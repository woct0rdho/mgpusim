package main

import (
	"debug/elf"
	"encoding/binary"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/sarchlab/mgpusim/v5/amd/benchmarks"
	"github.com/sarchlab/mgpusim/v5/amd/driver"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/samples/runner"
)

var fatbinObjectFlag = flag.String(
	"fatbin-object",
	defaultComfyUIPath("kernel/hip/build/mm_hip_fp16_ext/hip_kernel_fp16.cuda.o"),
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
	"Optional kernel config as block_warps_m,block_warps_n,unroll_k,repeat_m,repeat_n,enable_a_wsgr,enable_b_prefetch.",
)

var mFlag = flag.Int64("m", 16, "Matrix M dimension.")
var nFlag = flag.Int64("n", 32, "Matrix N dimension.")
var kFlag = flag.Int64("k", 32, "Matrix K dimension.")
var hasBiasFlag = flag.Bool("bias", false, "Enable bias addition.")
var inputPatternFlag = flag.String(
	"input-pattern",
	"zero",
	"Input pattern: zero or checker.",
)

const (
	kernelArgSize = 60
	kWaveSize     = 32
	kWmmaM        = 16
	kWmmaN        = 16
	kWmmaK        = 16
	halfByteSize  = 2
)

var kernelConfigPattern = regexp.MustCompile(
	`mm_fp16_kernelILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELb([01])ELb([01])E`,
)

type kernelConfig struct {
	blockWarpsM     int
	blockWarpsN     int
	unrollK         int
	repeatM         int
	repeatN         int
	enableAWSGR     bool
	enableBPrefetch bool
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

func (c kernelConfig) kernelSymbol() string {
	return fmt.Sprintf(
		"_ZN12_GLOBAL__N_114mm_fp16_kernelILi%dELi%dELi%dELi%dELi%dELb%dELb%dEEEvPK6__halfS3_S3_PS1_llli",
		c.blockWarpsM,
		c.blockWarpsN,
		c.unrollK,
		c.repeatM,
		c.repeatN,
		boolToInt(c.enableAWSGR),
		boolToInt(c.enableBPrefetch),
	)
}

func (c kernelConfig) String() string {
	return fmt.Sprintf(
		"%d,%d,%d,%d,%d,%t,%t",
		c.blockWarpsM,
		c.blockWarpsN,
		c.unrollK,
		c.repeatM,
		c.repeatN,
		c.enableAWSGR,
		c.enableBPrefetch,
	)
}

type kernelSelection struct {
	name   string
	config kernelConfig
}

// Benchmark launches one concrete FP16 gfx1151 kernel specialization.
type Benchmark struct {
	driver  *driver.Driver
	context *driver.Context
	gpu     int

	kernelName string
	config     kernelConfig

	hsaco *insts.KernelCodeObject

	aData       []byte
	bPrepacked  []byte
	biasData    []byte
	outData     []byte
	expectedOut []byte

	useUnifiedMemory bool
}

var _ benchmarks.Benchmark = (*Benchmark)(nil)

func NewBenchmark(driver *driver.Driver, selection kernelSelection) *Benchmark {
	return &Benchmark{
		driver:     driver,
		context:    driver.Init(),
		kernelName: selection.name,
		config:     selection.config,
	}
}

func (b *Benchmark) SelectGPU(gpus []int) {
	if len(gpus) != 1 {
		panic("mm_fp16_gfx1151 requires exactly one GPU")
	}

	b.gpu = gpus[0]
}

func (b *Benchmark) SetUnifiedMemory() {
	b.useUnifiedMemory = true
}

func (b *Benchmark) Verify() {
	for i := 0; i < len(b.outData); i += halfByteSize {
		got := binary.LittleEndian.Uint16(b.outData[i : i+halfByteSize])
		want := binary.LittleEndian.Uint16(b.expectedOut[i : i+halfByteSize])
		if got == want {
			continue
		}

		panic(fmt.Sprintf(
			"unexpected output at half %d: got %#04x (%g), want %#04x (%g)",
			i/halfByteSize,
			got,
			halfBitsToFloat32(got),
			want,
			halfBitsToFloat32(want),
		))
	}
}

func (b *Benchmark) Run() {
	b.driver.SelectGPU(b.context, b.gpu)
	b.loadProgram()
	b.initInputs()
	b.exec()
}

func (b *Benchmark) loadProgram() {
	if *hsacoPathFlag != "" {
		b.hsaco = insts.LoadKernelCodeObjectFromFS(*hsacoPathFlag, b.kernelName)
		return
	}

	elfBytes := extractEmbeddedELF(*fatbinObjectFlag)
	b.hsaco = insts.LoadKernelCodeObjectFromBytes(elfBytes, b.kernelName)
	if b.hsaco == nil {
		panic(fmt.Sprintf("failed to load kernel code object %q", b.kernelName))
	}
	if b.hsaco.KernargSegmentByteSize != kernelArgSize {
		panic(fmt.Sprintf(
			"unexpected kernarg size: got %d want %d",
			b.hsaco.KernargSegmentByteSize,
			kernelArgSize,
		))
	}
}

func (b *Benchmark) initInputs() {
	aElems := int(*mFlag * *kFlag)
	bElems := int(*kFlag * *nFlag)
	biasElems := int(*nFlag)
	outElems := int(*mFlag * *nFlag)

	b.aData = make([]byte, aElems*halfByteSize)
	b.bPrepacked = make([]byte, bElems*halfByteSize)
	b.biasData = make([]byte, biasElems*halfByteSize)
	b.outData = make([]byte, outElems*halfByteSize)
	b.expectedOut = make([]byte, outElems*halfByteSize)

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
	aPtr := b.allocateAndCopy(b.aData)
	bPtr := b.allocateAndCopy(b.bPrepacked)
	biasPtr := b.allocateAndCopy(b.biasData)
	outPtr := b.allocateOutput(uint64(len(b.outData)))
	gridX := uint32(*nFlag / b.config.blockN())
	gridY := uint32(*mFlag / b.config.blockM())
	globalSize := [3]uint32{
		gridX * uint32(b.config.threadsPerBlock()),
		gridY,
		1,
	}
	fmt.Printf(
		"mm_fp16_gfx1151: kernel=%s config=%s grid=(%d,%d,1) block=(%d,1,1) "+
			"a=%#x (%dB) b=%#x (%dB) bias=%#x (%dB) out=%#x (%dB)\n",
		b.kernelName,
		b.config,
		gridX,
		gridY,
		b.config.threadsPerBlock(),
		aPtr, len(b.aData),
		bPtr, len(b.bPrepacked),
		biasPtr, len(b.biasData),
		outPtr, len(b.outData),
	)

	args := makeKernelArgs(aPtr, bPtr, biasPtr, outPtr)

	b.driver.LaunchKernel(
		b.context,
		b.hsaco,
		globalSize,
		[3]uint16{b.config.threadsPerBlock(), 1, 1},
		args,
	)

	b.driver.MemCopyD2H(b.context, b.outData, outPtr)
}

func (b *Benchmark) allocateAndCopy(data []byte) driver.Ptr {
	ptr := b.allocateOutput(uint64(len(data)))
	b.driver.MemCopyH2D(b.context, ptr, data)
	return ptr
}

func (b *Benchmark) allocateOutput(size uint64) driver.Ptr {
	if b.useUnifiedMemory {
		return b.driver.AllocateUnifiedMemory(b.context, size)
	}

	return b.driver.AllocateMemory(b.context, size)
}

func makeKernelArgs(aPtr, bPtr, biasPtr, outPtr driver.Ptr) []byte {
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
	return args
}

func extractEmbeddedELF(filePath string) []byte {
	file, err := elf.Open(filePath)
	if err != nil {
		panic(err)
	}
	defer file.Close()

	section := file.Section(".hip_fatbin")
	if section == nil {
		panic(".hip_fatbin section not found")
	}

	data, err := section.Data()
	if err != nil {
		panic(err)
	}

	for i := 0; i+4 <= len(data); i++ {
		if data[i] == 0x7f && data[i+1] == 'E' && data[i+2] == 'L' && data[i+3] == 'F' {
			return data[i:]
		}
	}

	panic("embedded ELF not found in .hip_fatbin")
}

func defaultComfyUIPath(relativePath string) string {
	homeDir, err := os.UserHomeDir()
	if err != nil {
		panic(err)
	}

	return filepath.Join(homeDir, "ComfyUI-FeatherOps", relativePath)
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
	if *kernelConfigFlag != "" {
		config, err := parseKernelConfigCSV(*kernelConfigFlag)
		if err != nil {
			panic(err)
		}
		if err := validateKernelConfig(config); err != nil {
			panic(err)
		}

		return kernelSelection{
			name:   config.kernelSymbol(),
			config: config,
		}
	}

	config, err := parseKernelConfigFromSymbol(*kernelNameFlag)
	if err != nil {
		panic(err)
	}
	if err := validateKernelConfig(config); err != nil {
		panic(err)
	}

	return kernelSelection{
		name:   *kernelNameFlag,
		config: config,
	}
}

func parseKernelConfigCSV(raw string) (kernelConfig, error) {
	parts := strings.Split(raw, ",")
	if len(parts) != 7 {
		return kernelConfig{}, fmt.Errorf(
			"invalid -kernel-config %q: want 7 comma-separated fields",
			raw,
		)
	}

	ints := make([]int, 5)
	for i := range 5 {
		value, err := strconv.Atoi(strings.TrimSpace(parts[i]))
		if err != nil {
			return kernelConfig{}, fmt.Errorf(
				"invalid -kernel-config %q: field %d is not an integer: %w",
				raw,
				i,
				err,
			)
		}
		ints[i] = value
	}

	enableAWSGR, err := parseConfigBool(parts[5])
	if err != nil {
		return kernelConfig{}, fmt.Errorf("invalid -kernel-config %q: %w", raw, err)
	}

	enableBPrefetch, err := parseConfigBool(parts[6])
	if err != nil {
		return kernelConfig{}, fmt.Errorf("invalid -kernel-config %q: %w", raw, err)
	}

	return kernelConfig{
		blockWarpsM:     ints[0],
		blockWarpsN:     ints[1],
		unrollK:         ints[2],
		repeatM:         ints[3],
		repeatN:         ints[4],
		enableAWSGR:     enableAWSGR,
		enableBPrefetch: enableBPrefetch,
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
		blockWarpsM:     ints[0],
		blockWarpsN:     ints[1],
		unrollK:         ints[2],
		repeatM:         ints[3],
		repeatN:         ints[4],
		enableAWSGR:     matches[6] == "1",
		enableBPrefetch: matches[7] == "1",
	}, nil
}

func validateKernelConfig(config kernelConfig) error {
	if config.blockWarpsM <= 0 || config.blockWarpsN <= 0 ||
		config.unrollK <= 0 || config.repeatM <= 0 || config.repeatN <= 0 {
		return fmt.Errorf("kernel config %s must use positive integer fields", config)
	}

	return nil
}

func parseConfigBool(raw string) (bool, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "0", "false":
		return false, nil
	case "1", "true":
		return true, nil
	default:
		return false, fmt.Errorf("boolean field %q must be one of 0, 1, false, true", raw)
	}
}

func boolToInt(value bool) int {
	if value {
		return 1
	}

	return 0
}

func main() {
	flag.Parse()
	selection := mustResolveKernelSelection()
	blockM := selection.config.blockM()
	blockN := selection.config.blockN()
	chunkK := selection.config.chunkK()

	if selection.config.threadsPerBlock() > 1024 {
		fmt.Fprintf(os.Stderr, "kernel config %s exceeds 1024 threads per block\n", selection.config)
		os.Exit(2)
	}

	if *mFlag%blockM != 0 || *nFlag%blockN != 0 || *kFlag%chunkK != 0 {
		fmt.Fprintf(
			os.Stderr,
			"M must be a multiple of %d, N of %d, and K of %d for kernel config %s\n",
			blockM,
			blockN,
			chunkK,
			selection.config,
		)
		os.Exit(2)
	}

	r := new(runner.Runner).Init()
	b := NewBenchmark(r.Driver(), selection)
	r.AddBenchmark(b)
	r.Run()
}
