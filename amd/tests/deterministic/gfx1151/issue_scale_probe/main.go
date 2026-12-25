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
	"github.com/sarchlab/mgpusim/v5/amd/tests/deterministic/internal/harness"
)

const (
	uint32ByteSize = 4
	uint64ByteSize = 8
	waveSize       = 32
	defaultWGX     = 256
	wavesPerWG     = defaultWGX / waveSize
	kernargSize    = 76
	hiddenArgOff   = 76
)

var hsacoPathFlag = flag.String("hsaco", "", "Optional extracted HSACO path.")
var fatbinObjectFlag = flag.String("fatbin-object", defaultFatbinObjectPath(), "Fatbin object path.")
var kernelNameFlag = flag.String("kernel", "issue_scale_probe_salu_indep_kernel", "Kernel symbol name.")
var repeatGroupsFlag = flag.Uint("repeat-groups", 256, "Repeat groups.")
var maskFlag = flag.String("mask", "0x01", "Active wave mask.")
var roleFlag = flag.Uint("role", 0, "Role mask.")
var param0Flag = flag.Uint("param0", 1, "Study-specific parameter.")
var param1Flag = flag.Uint("param1", 0, "Study-specific parameter.")
var param2Flag = flag.Uint("param2", 0, "Study-specific parameter.")
var warmupDispatchesFlag = flag.Uint("warmup-dispatches", 0, "Warmup kernel dispatches before the measured launch.")

type Benchmark struct {
	sg *harness.SingleGPU

	hsaco            *insts.KernelCodeObject
	inputData        []byte
	waveCycles       []byte
	checksums        []byte
	sinks            []byte
	repeat           uint32
	mask             uint32
	role             uint32
	param0           uint32
	param1           uint32
	param2           uint32
	warmupDispatches uint
	verification     bool
}

func sourceDir() string {
	_, file, _, ok := runtime.Caller(0)
	if !ok {
		panic("failed to resolve source path")
	}
	return filepath.Dir(file)
}

func defaultFatbinObjectPath() string {
	return filepath.Join(sourceDir(), "hip", "build", "issue_scale_probe.cuda.o")
}

func parseMask(raw string) uint32 {
	value, err := strconv.ParseUint(raw, 0, 32)
	if err != nil {
		panic(fmt.Sprintf("invalid mask %q: %v", raw, err))
	}
	if value >= 1<<wavesPerWG {
		panic("mask must use only the low 8 bits")
	}
	return uint32(value)
}

func NewBenchmark() *Benchmark {
	return &Benchmark{
		repeat:           uint32(*repeatGroupsFlag),
		mask:             parseMask(*maskFlag),
		role:             uint32(*roleFlag),
		param0:           uint32(*param0Flag),
		param1:           uint32(*param1Flag),
		param2:           uint32(*param2Flag),
		warmupDispatches: *warmupDispatchesFlag,
	}
}

func (b *Benchmark) EnableVerification() { b.verification = true }

func expectedChecksum(kernel string, repeat, wave, param0 uint32) uint32 {
	s := kernel
	switch {
	case strings.Contains(s, "salu_indep"):
		return 32*repeat + wave
	case strings.Contains(s, "salu_dep"):
		return 32*repeat + wave
	case strings.Contains(s, "cmp_branch"), strings.Contains(s, "branch_nottaken"):
		return repeat + wave
	case strings.Contains(s, "getreg"):
		return repeat + wave
	case strings.Contains(s, "valu_a"):
		return 32*repeat + wave
	case strings.Contains(s, "valu_only"), strings.Contains(s, "valu_delay8"):
		return 16*repeat + wave
	case strings.Contains(s, "smem"):
		lastOffset := ((repeat - 1) * 256) % 8192
		idx := (lastOffset + 240) / 4
		return 4*idx + 6 + wave
	case strings.Contains(s, "clause"):
		return 32*repeat + wave
	case strings.Contains(s, "prio_valu"), strings.Contains(s, "prio_salu"):
		return 32*repeat + wave
	case strings.Contains(s, "sleep"):
		return repeat + wave
	case strings.Contains(s, "wakeup"):
		if wave == 0 {
			return 32*param0 + wave
		}
		return 1 + wave
	case strings.Contains(s, "depctr"):
		return repeat + wave
	case strings.Contains(s, "icache"):
		start := strings.Index(s, "_fp")
		end := strings.Index(s[start+3:], "_pf")
		bytesVal, err := strconv.Atoi(s[start+3 : start+3+end])
		if err != nil {
			panic(err)
		}
		return uint32(bytesVal/4-3)*repeat + wave
	default:
		panic("no expected checksum rule for kernel " + kernel)
	}
}

func (b *Benchmark) Verify() {
	if !b.verification {
		return
	}
	for wave := 0; wave < wavesPerWG; wave++ {
		off := wave * uint32ByteSize
		got := binary.LittleEndian.Uint32(b.checksums[off : off+uint32ByteSize])
		if b.mask&(1<<wave) == 0 {
			if got != 0 {
				panic(fmt.Sprintf("inactive wave %d checksum %d != 0", wave, got))
			}
			continue
		}
		want := expectedChecksum(*kernelNameFlag, b.repeat, uint32(wave), b.param0)
		if got != want {
			panic(fmt.Sprintf("wave %d checksum %d want %d", wave, got, want))
		}
	}
}

func (b *Benchmark) submit(sg *harness.SingleGPU) error {
	b.sg = sg
	b.hsaco = harness.LoadKernelCodeObject(*hsacoPathFlag, *fatbinObjectFlag, *kernelNameFlag, 0)
	b.inputData = make([]byte, 2048*uint32ByteSize)
	for i := 0; i < 2048; i++ {
		binary.LittleEndian.PutUint32(b.inputData[i*uint32ByteSize:(i+1)*uint32ByteSize], uint32(i))
	}
	b.waveCycles = make([]byte, wavesPerWG*uint64ByteSize)
	b.checksums = make([]byte, wavesPerWG*uint32ByteSize)
	b.sinks = make([]byte, wavesPerWG*uint32ByteSize)
	b.exec()
	return nil
}

func (b *Benchmark) verify(sg *harness.SingleGPU) error {
	b.Verify()
	for wave := 0; wave < wavesPerWG; wave++ {
		if b.mask&(1<<wave) == 0 {
			continue
		}
		off := wave * uint64ByteSize
		cycles := binary.LittleEndian.Uint64(b.waveCycles[off : off+uint64ByteSize])
		fmt.Printf("model_wave%d: timer_cycles=%d\n", wave, cycles)
	}
	return nil
}

func (b *Benchmark) exec() {
	inPtr := b.sg.AllocateAndCopy(b.inputData)
	cyclesPtr := b.sg.AllocateOutput(uint64(len(b.waveCycles)))
	checksumsPtr := b.sg.AllocateOutput(uint64(len(b.checksums)))
	sinksPtr := b.sg.AllocateOutput(uint64(len(b.sinks)))
	launch := harness.NewLaunchDims(1, 1, 1, defaultWGX, 1, 1)

	fmt.Printf(
		"issue_scale_probe: kernel=%s grid=(1,1,1) block=(%d,1,1) "+
			"repeat=%d mask=%#x role=%#x param0=%d kernarg=%dB vgpr=%d sgpr=%d\n",
		*kernelNameFlag, defaultWGX, b.repeat, b.mask, b.role, b.param0,
		b.hsaco.KernargSegmentByteSize, b.hsaco.WIVgprCount, b.hsaco.WFSgprCount,
	)

	args := make([]byte, maxUint64(uint64(kernargSize), b.hsaco.KernargSegmentByteSize))
	binary.LittleEndian.PutUint64(args[0:8], uint64(cyclesPtr))
	binary.LittleEndian.PutUint64(args[8:16], uint64(checksumsPtr))
	binary.LittleEndian.PutUint64(args[16:24], uint64(sinksPtr))
	binary.LittleEndian.PutUint64(args[24:32], uint64(inPtr))
	binary.LittleEndian.PutUint64(args[32:40], 0)
	binary.LittleEndian.PutUint64(args[40:48], 0)
	binary.LittleEndian.PutUint32(args[48:52], b.repeat)
	binary.LittleEndian.PutUint32(args[52:56], b.mask)
	binary.LittleEndian.PutUint32(args[56:60], b.role)
	binary.LittleEndian.PutUint32(args[60:64], b.param0)
	binary.LittleEndian.PutUint32(args[64:68], b.param1)
	binary.LittleEndian.PutUint32(args[68:72], b.param2)
	binary.LittleEndian.PutUint32(args[72:76], 0)
	if hiddenArgOff+64+2 <= len(args) {
		harness.WriteDispatchHiddenArgs(args, hiddenArgOff, launch)
	}

	for i := uint(0); i <= b.warmupDispatches; i++ {
		b.sg.LaunchKernel(b.hsaco, launch.GlobalSize(), launch.WorkgroupSize(), args)
	}
	b.sg.EnqueueCopyD2H(b.waveCycles, cyclesPtr)
	b.sg.EnqueueCopyD2H(b.checksums, checksumsPtr)
	b.sg.EnqueueCopyD2H(b.sinks, sinksPtr)
}

func maxUint64(a, b uint64) uint64 {
	if a > b {
		return a
	}
	return b
}

func main() {
	flag.Parse()
	if *repeatGroupsFlag == 0 {
		panic("-repeat-groups must be positive")
	}
	if *maskFlag == "" {
		panic("-mask is required")
	}
	b := NewBenchmark()
	b.EnableVerification()
	harness.RunExperiment(b.submit, b.verify)
}
