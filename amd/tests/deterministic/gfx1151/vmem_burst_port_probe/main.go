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
	"github.com/sarchlab/mgpusim/v5/amd/tests/deterministic/internal/harness"
)

const (
	uint32ByteSize = 4
	uint64ByteSize = 8
	waveSize       = 32
	maxWaves       = 16
	fillWord       = uint32(0x3f800000)
)

var hsacoPathFlag = flag.String("hsaco", "", "Optional extracted HSACO path.")
var fatbinObjectFlag = flag.String("fatbin-object", defaultFatbinObjectPath(), "Fatbin object path.")
var kernelNameFlag = flag.String("kernel", "vmem_burst_b128_n8_kernel", "Kernel symbol name.")
var repeatGroupsFlag = flag.Uint("repeat-groups", 64, "Repeat groups.")
var maskFlag = flag.String("mask", "0x01", "Active wave mask.")
var roleFlag = flag.String("role", "0x00", "Role mask.")
var param0Flag = flag.String("param0", "0", "Study parameter 0 (ring byte mask, 0=streaming).")
var param1Flag = flag.Uint("param1", 0, "Study parameter 1 (optional multiplier).")
var gridXFlag = flag.Uint("grid-x", 1, "Grid size X.")
var wgXFlag = flag.Uint("wg-x", 256, "Workgroup size X (multiple of 32, <=512).")

type kernelMeta struct {
	iterBytes   uint32
	isStore     bool
	isOverlap   bool
	overlapWMMA bool
}

var kernelTable = map[string]kernelMeta{
	"vmem_burst_b128_n1_kernel":           {iterBytes: 1 * 512},
	"vmem_burst_b128_n2_kernel":           {iterBytes: 2 * 512},
	"vmem_burst_b128_n4_kernel":           {iterBytes: 4 * 512},
	"vmem_burst_b128_n6_kernel":           {iterBytes: 6 * 512},
	"vmem_burst_b128_n8_kernel":           {iterBytes: 8 * 512},
	"vmem_burst_b128_n12_kernel":          {iterBytes: 12 * 512},
	"vmem_burst_b128_n16_kernel":          {iterBytes: 16 * 512},
	"vmem_burst_b128_n24_kernel":          {iterBytes: 24 * 512},
	"vmem_width_b32_contig_n8_kernel":     {iterBytes: 8 * 128},
	"vmem_width_b64_contig_n8_kernel":     {iterBytes: 8 * 256},
	"vmem_width_b128_same_n8_kernel":      {iterBytes: 8 * 128},
	"vmem_width_b32_stride128_n8_kernel":  {iterBytes: 4096},
	"vmem_width_st128_contig_n8_kernel":   {iterBytes: 8 * 512, isStore: true},
	"vmem_pipe_b128_k0_kernel":            {iterBytes: 16 * 512},
	"vmem_pipe_b128_k1_kernel":            {iterBytes: 16 * 512},
	"vmem_pipe_b128_k2_kernel":            {iterBytes: 16 * 512},
	"vmem_pipe_b128_k4_kernel":            {iterBytes: 16 * 512},
	"vmem_pipe_b128_k6_kernel":            {iterBytes: 16 * 512},
	"vmem_pipe_b128_k8_kernel":            {iterBytes: 16 * 512},
	"vmem_pipe_b128_k12_kernel":           {iterBytes: 16 * 512},
	"vmem_pipe_b128_k15_kernel":           {iterBytes: 16 * 512},
	"vmem_pipe_b128_k24_kernel":           {iterBytes: 16 * 512},
	"vmem_pipe_b128_nowait_kernel":        {iterBytes: 16 * 512},
	"vmem_pipe_b128_nowait_samedst_kernel": {iterBytes: 16 * 512},
	"vmem_pipe_b32_nowait_kernel":         {iterBytes: 32 * 128},
	"vmem_pipe_b64_nowait_kernel":         {iterBytes: 16 * 256},
	"vmem_pipe_b128_same_nowait_kernel":   {iterBytes: 16 * 128},
	"vmem_pipe_st128_nowait_kernel":       {iterBytes: 16 * 512, isStore: true},
	"vmem_clause_b128_n8_kernel":          {iterBytes: 8 * 512},
	"vmem_interlock_valu_gld_kernel":      {iterBytes: 8 * 512},
	"vmem_interlock_gld_valu_war_kernel":  {iterBytes: 512},
	"vmem_overlap_b128_n4_wmma_kernel":    {iterBytes: 4 * 512, isOverlap: true, overlapWMMA: true},
	"vmem_overlap_b128_pipe_k4_wmma_kernel": {iterBytes: 8 * 512, isOverlap: true, overlapWMMA: true},
	"vmem_overlap_b128_nowait_valu_kernel":  {iterBytes: 8 * 512, isOverlap: true},
}

type Benchmark struct {
	sg            *harness.SingleGPU
	hsaco         *insts.KernelCodeObject
	meta          kernelMeta
	inputData     []byte
	waveCycles    []byte
	waveChecksums []byte
	repeat        uint32
	mask          uint32
	role          uint32
	param0        uint32
	param1        uint32
	waveStride    uint32
	gridX         uint32
	wgX           uint32
	verification  bool
}

func sourceDir() string {
	_, file, _, ok := runtime.Caller(0)
	if !ok {
		panic("failed to resolve source path")
	}
	return filepath.Dir(file)
}

func defaultFatbinObjectPath() string {
	return filepath.Join(sourceDir(), "hip", "build", "vmem_burst_port_probe.cuda.o")
}

func parseU32(raw string) uint32 {
	value, err := strconv.ParseUint(strings.TrimSpace(raw), 0, 32)
	if err != nil {
		panic(fmt.Sprintf("invalid uint32 %q: %v", raw, err))
	}
	return uint32(value)
}

func computeWaveStride(iterBytes, repeat, param0, param1 uint32) uint32 {
	mult := param1
	if mult == 0 {
		mult = 1
	}
	need := iterBytes * repeat * mult
	if param0 != 0 {
		need = max(param0+1, iterBytes)
	}
	return (need + 4095) &^ 4095
}

func NewBenchmark() *Benchmark {
	meta, ok := kernelTable[*kernelNameFlag]
	if !ok {
		panic(fmt.Sprintf("unknown kernel %q", *kernelNameFlag))
	}
	mask := parseU32(*maskFlag)
	role := parseU32(*roleFlag)
	if mask >= 1<<maxWaves || role >= 1<<maxWaves {
		panic("mask/role must use only the low 16 bits")
	}
	param0 := parseU32(*param0Flag)
	param1 := uint32(*param1Flag)
	strideParam1 := uint32(0)
	if meta.isOverlap {
		strideParam1 = param1
	}
	return &Benchmark{
		meta:       meta,
		repeat:     uint32(*repeatGroupsFlag),
		mask:       mask,
		role:       role,
		param0:     param0,
		param1:     param1,
		waveStride: computeWaveStride(meta.iterBytes, uint32(*repeatGroupsFlag), param0, strideParam1),
		gridX:      uint32(*gridXFlag),
		wgX:        uint32(*wgXFlag),
	}
}

func (b *Benchmark) EnableVerification() { b.verification = true }

func (b *Benchmark) expectedChecksum(isLoader bool) uint32 {
	if b.meta.isStore {
		return fillWord
	}
	if b.meta.isOverlap && !isLoader {
		if b.meta.overlapWMMA {
			return math.Float32bits(float32(b.repeat) * 64.0)
		}
		return math.Float32bits(float32(b.repeat) * 4.0)
	}
	return fillWord + fillWord
}

func (b *Benchmark) submit(sg *harness.SingleGPU) error {
	b.sg = sg
	b.hsaco = harness.LoadKernelCodeObject(*hsacoPathFlag, *fatbinObjectFlag, *kernelNameFlag, 0)

	loaderMask := b.mask
	if b.meta.isOverlap {
		loaderMask = b.mask & b.role
	}
	numSlots := 1
	if loaderMask != 0 {
		numSlots = bits.Len32(loaderMask)
	}
	bufBytes := max(uint64(4096), uint64(numSlots)*uint64(b.waveStride))

	b.inputData = make([]byte, bufBytes)
	for i := 0; i < len(b.inputData); i += uint32ByteSize {
		binary.LittleEndian.PutUint32(b.inputData[i:i+uint32ByteSize], fillWord)
	}
	b.waveCycles = make([]byte, maxWaves*uint64ByteSize)
	b.waveChecksums = make([]byte, maxWaves*uint32ByteSize)

	inPtr := sg.AllocateAndCopy(b.inputData)
	outPtr := sg.AllocateOutput(bufBytes)
	cycPtr := sg.AllocateOutput(uint64(len(b.waveCycles)))
	chkPtr := sg.AllocateOutput(uint64(len(b.waveChecksums)))

	args := make([]byte, b.hsaco.KernargSegmentByteSize)
	binary.LittleEndian.PutUint64(args[0:8], uint64(cycPtr))
	binary.LittleEndian.PutUint64(args[8:16], uint64(chkPtr))
	binary.LittleEndian.PutUint64(args[16:24], uint64(inPtr))
	binary.LittleEndian.PutUint64(args[24:32], uint64(outPtr))
	binary.LittleEndian.PutUint32(args[32:36], b.repeat)
	binary.LittleEndian.PutUint32(args[36:40], b.mask)
	binary.LittleEndian.PutUint32(args[40:44], b.role)
	binary.LittleEndian.PutUint32(args[44:48], b.param0)
	binary.LittleEndian.PutUint32(args[48:52], b.param1)
	binary.LittleEndian.PutUint32(args[52:56], b.waveStride)

	launch := harness.NewLaunchDims(b.gridX, 1, 1, uint16(b.wgX), 1, 1)
	fmt.Printf(
		"vmem_burst_port_probe: kernel=%s grid=(%d,1,1) block=(%d,1,1) "+
			"repeat=%d mask=%#x role=%#x param0=%#x param1=%d stride=%d buf=%dB "+
			"hsaco_vgpr=%d hsaco_sgpr=%d kernarg=%dB\n",
		*kernelNameFlag, b.gridX, b.wgX, b.repeat, b.mask, b.role,
		b.param0, b.param1, b.waveStride, bufBytes,
		b.hsaco.WIVgprCount, b.hsaco.WFSgprCount, b.hsaco.KernargSegmentByteSize,
	)

	sg.LaunchKernel(b.hsaco, launch.GlobalSize(), launch.WorkgroupSize(), args)
	sg.EnqueueCopyD2H(b.waveCycles, cycPtr)
	sg.EnqueueCopyD2H(b.waveChecksums, chkPtr)
	return nil
}

func (b *Benchmark) verify(sg *harness.SingleGPU) error {
	_ = sg
	waves := int(b.wgX / waveSize)
	for w := 0; w < waves; w++ {
		if (b.mask & (1 << w)) == 0 {
			continue
		}
		cyc := binary.LittleEndian.Uint64(b.waveCycles[w*8 : (w+1)*8])
		chk := binary.LittleEndian.Uint32(b.waveChecksums[w*4 : (w+1)*4])
		fmt.Printf("model_wave%d: timer_cycles=%d checksum=%#x\n", w, cyc, chk)
		if !b.verification {
			continue
		}
		isLoader := ((b.role >> w) & 1) != 0
		want := b.expectedChecksum(isLoader)
		if chk != want {
			return fmt.Errorf("wave %d checksum mismatch for %s: got %#x want %#x",
				w, *kernelNameFlag, chk, want)
		}
	}
	return nil
}

func main() {
	flag.Parse()
	if *gridXFlag == 0 || *repeatGroupsFlag == 0 || *wgXFlag == 0 ||
		(*wgXFlag%waveSize) != 0 || *wgXFlag > maxWaves*waveSize {
		panic("invalid grid-x, repeat-groups, or wg-x")
	}
	b := NewBenchmark()
	b.EnableVerification()
	harness.RunExperiment(b.submit, b.verify)
}
