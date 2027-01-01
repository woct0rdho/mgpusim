package main

import (
	"encoding/binary"
	"flag"
	"fmt"
	"math"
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
	inputVecs      = 131072
	peerWord       = uint32(0x3f800000)
)

var hsacoPathFlag = flag.String("hsaco", "", "Optional extracted HSACO path.")
var fatbinObjectFlag = flag.String("fatbin-object", defaultFatbinObjectPath(), "Fatbin object path.")
var kernelNameFlag = flag.String("kernel", "wmma_hz_creuse_b2_nodly_kernel", "Kernel symbol name.")
var repeatGroupsFlag = flag.Uint("repeat-groups", 256, "Repeat groups.")
var maskFlag = flag.String("mask", "0x01", "Active wave mask.")
var roleFlag = flag.String("role", "0x00", "Role mask.")
var param0Flag = flag.Uint("param0", 0, "Study parameter 0.")
var param1Flag = flag.Uint("param1", 0, "Study parameter 1.")
var gridXFlag = flag.Uint("grid-x", 1, "Grid size X.")
var wgXFlag = flag.Uint("wg-x", 256, "Workgroup size X (multiple of 32, <=512).")

type Benchmark struct {
	sg            *harness.SingleGPU
	hsaco         *insts.KernelCodeObject
	inputData     []byte
	waveCycles    []byte
	waveChecksums []byte
	repeat        uint32
	mask          uint32
	role          uint32
	param0        uint32
	param1        uint32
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
	return filepath.Join(sourceDir(), "hip", "build", "wmma_hazard_and_vgpr_probe.cuda.o")
}

func parseMask(raw string) uint32 {
	value, err := strconv.ParseUint(raw, 0, 32)
	if err != nil {
		panic(fmt.Sprintf("invalid mask %q: %v", raw, err))
	}
	if value >= 1<<maxWaves {
		panic("mask must use only the low 16 bits")
	}
	return uint32(value)
}

func NewBenchmark() *Benchmark {
	return &Benchmark{
		repeat: uint32(*repeatGroupsFlag),
		mask:   parseMask(*maskFlag),
		role:   parseMask(*roleFlag),
		param0: uint32(*param0Flag),
		param1: uint32(*param1Flag),
		gridX:  uint32(*gridXFlag),
		wgX:    uint32(*wgXFlag),
	}
}

func (b *Benchmark) EnableVerification() { b.verification = true }

func expectedChecksum(kernel string, repeat uint32, isPeer bool) (uint32, bool) {
	wmmaBits := func(wmmAs uint32) uint32 {
		return math.Float32bits(float32(repeat) * float32(wmmAs) * 16.0)
	}
	switch {
	case strings.HasPrefix(kernel, "wmma_hz_creuse_b1_"):
		return wmmaBits(1), true
	case strings.HasPrefix(kernel, "wmma_hz_creuse_b2_"):
		return wmmaBits(2), true
	case strings.HasPrefix(kernel, "wmma_hz_creuse_b4_"):
		return wmmaBits(4), true
	case strings.HasPrefix(kernel, "wmma_hz_creuse_b6_"):
		return wmmaBits(6), true
	case strings.HasPrefix(kernel, "wmma_hz_cons_indep_wmma_"):
		return wmmaBits(2), true
	case strings.HasPrefix(kernel, "wmma_hz_cons_indep_valu_"):
		return math.Float32bits(float32(repeat) * 17.0), true
	case strings.HasPrefix(kernel, "wmma_hz_cons_dep_valu_"):
		return math.Float32bits(float32(repeat) * 17.0), true
	case kernel == "wmma_hz_salu_w0_kernel":
		return 0, true
	case kernel == "wmma_hz_salu_w1_kernel",
		kernel == "wmma_hz_salu_w1_dlysalu_kernel",
		kernel == "wmma_hz_salu_w1_vmov7_kernel":
		return wmmaBits(1), true
	case kernel == "wmma_hz_salu_w1_4salu_kernel":
		return wmmaBits(1) ^ (repeat * 3), true
	case kernel == "wmma_hz_salu_w2_vmov7_kernel":
		return wmmaBits(2), true
	case strings.HasPrefix(kernel, "wmma_hz_peer_"):
		if !isPeer {
			return wmmaBits(4), true
		}
		return peerWord * 4, true
	case strings.HasPrefix(kernel, "wmma_hz_phase_"):
		if !isPeer {
			return wmmaBits(2), true
		}
		return peerWord, true
	default:
		return 0, false
	}
}

func (b *Benchmark) submit(sg *harness.SingleGPU) error {
	b.sg = sg
	b.hsaco = harness.LoadKernelCodeObject(*hsacoPathFlag, *fatbinObjectFlag, *kernelNameFlag, 0)
	b.inputData = make([]byte, inputVecs*4*uint32ByteSize)
	for i := 0; i < len(b.inputData); i += uint32ByteSize {
		binary.LittleEndian.PutUint32(b.inputData[i:i+uint32ByteSize], peerWord)
	}
	b.waveCycles = make([]byte, maxWaves*uint64ByteSize)
	b.waveChecksums = make([]byte, maxWaves*uint32ByteSize)

	inPtr := sg.AllocateAndCopy(b.inputData)
	cycPtr := sg.AllocateOutput(uint64(len(b.waveCycles)))
	chkPtr := sg.AllocateOutput(uint64(len(b.waveChecksums)))

	args := make([]byte, b.hsaco.KernargSegmentByteSize)
	binary.LittleEndian.PutUint64(args[0:8], uint64(cycPtr))
	binary.LittleEndian.PutUint64(args[8:16], uint64(chkPtr))
	binary.LittleEndian.PutUint64(args[16:24], uint64(inPtr))
	binary.LittleEndian.PutUint32(args[24:28], b.repeat)
	binary.LittleEndian.PutUint32(args[28:32], b.mask)
	binary.LittleEndian.PutUint32(args[32:36], b.role)
	binary.LittleEndian.PutUint32(args[36:40], b.param0)
	binary.LittleEndian.PutUint32(args[40:44], b.param1)

	launch := harness.NewLaunchDims(b.gridX, 1, 1, uint16(b.wgX), 1, 1)
	fmt.Printf(
		"wmma_hazard_and_vgpr_probe: kernel=%s grid=(%d,1,1) block=(%d,1,1) "+
			"repeat=%d mask=%#x role=%#x param0=%d param1=%d "+
			"hsaco_vgpr=%d hsaco_sgpr=%d lds=%dB kernarg=%dB\n",
		*kernelNameFlag, b.gridX, b.wgX, b.repeat, b.mask, b.role, b.param0, b.param1,
		b.hsaco.WIVgprCount, b.hsaco.WFSgprCount, b.hsaco.GroupSegmentByteSize,
		b.hsaco.KernargSegmentByteSize,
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
		isPeer := ((b.role >> w) & 1) != 0
		if want, ok := expectedChecksum(*kernelNameFlag, b.repeat, isPeer); ok && chk != want {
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
