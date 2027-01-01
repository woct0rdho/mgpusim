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
	uint32ByteSize  = 4
	uint64ByteSize  = 8
	waveSize        = 32
	maxWaves        = 16
	kernargSize     = 336
	hiddenArgOffset = 80
	inputWords      = 2048
	initSeed        = 0x9e3779b1
	initXor         = 0x5a5a5a5a
	storeWord       = 0x12345678
	fragmentHalfOne = 0x3c003c00
)

var hsacoPathFlag = flag.String("hsaco", "", "Optional extracted HSACO path.")
var fatbinObjectFlag = flag.String("fatbin-object", defaultFatbinObjectPath(), "Fatbin object path.")
var kernelNameFlag = flag.String("kernel", "lds_probe_w128_ld_f0_n1_k0_kernel", "Kernel symbol name.")
var repeatGroupsFlag = flag.Uint("repeat-groups", 256, "Repeat groups.")
var maskFlag = flag.String("mask", "0x01", "Active wave mask.")
var roleFlag = flag.Uint("role", 0, "Role mask.")
var param0Flag = flag.Uint("param0", 16, "Study parameter 0.")
var param1Flag = flag.Uint("param1", 0, "Study parameter 1.")
var param2Flag = flag.Uint("param2", 0, "Study parameter 2.")
var param3Flag = flag.Uint("param3", 0, "Study parameter 3.")
var gridXFlag = flag.Uint("grid-x", 1, "Grid size X.")
var wgXFlag = flag.Uint("wg-x", 32, "Workgroup size X (multiple of 32, <=512).")
var warmupDispatchesFlag = flag.Uint("warmup-dispatches", 0, "Warmup dispatches.")

type Benchmark struct {
	sg               *harness.SingleGPU
	hsaco            *insts.KernelCodeObject
	inputData        []byte
	waveCycles       []byte
	waveChecksums    []byte
	waveSinks        []byte
	repeat           uint32
	mask             uint32
	role             uint32
	param0           uint32
	param1           uint32
	param2           uint32
	param3           uint32
	gridX            uint32
	wgX              uint32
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
	return filepath.Join(sourceDir(), "hip", "build", "lds_fragment_probe.cuda.o")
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
		repeat:           uint32(*repeatGroupsFlag),
		mask:             parseMask(*maskFlag),
		role:             uint32(*roleFlag),
		param0:           uint32(*param0Flag),
		param1:           uint32(*param1Flag),
		param2:           uint32(*param2Flag),
		param3:           uint32(*param3Flag),
		gridX:            uint32(*gridXFlag),
		wgX:              uint32(*wgXFlag),
		warmupDispatches: *warmupDispatchesFlag,
	}
}

func (b *Benchmark) EnableVerification() { b.verification = true }

func initWord(word uint32) uint32 {
	return word*initSeed ^ initXor
}

func patternAddress(lane, stride, pattern, offset uint32) uint32 {
	switch pattern {
	case 1:
		return 0
	case 2:
		return (lane & 15) * stride
	case 3:
		return lane*stride + 4
	case 4:
		return lane*stride + 8
	case 5:
		return (lane&15)*stride + offset
	default:
		return lane*stride + offset
	}
}

func initFoldAt(byteAddr uint32) uint32 {
	word := byteAddr / 4
	shift := (byteAddr % 4) * 8
	combined := uint64(initWord(word)) | uint64(initWord(word+1))<<32
	return uint32(combined >> shift)
}

func readFold(lane, width, stride, pattern, offset uint32, store bool) uint32 {
	addr := patternAddress(lane, stride, pattern, offset)
	var sum uint32
	if store {
		for w := uint32(0); w < width/32; w++ {
			sum += storeWord + w
		}
		return sum
	}
	for w := uint32(0); w < width/32; w++ {
		sum += initFoldAt(addr + 4*w)
	}
	return sum
}

func parseWidth(kernel string) uint32 {
	switch {
	case strings.Contains(kernel, "_w64_"):
		return 64
	case strings.Contains(kernel, "_w128_"):
		return 128
	default:
		return 32
	}
}

//nolint:gocognit,gocyclo,funlen // Probe checksum formula covers each microkernel variant.
func expectedChecksum(
	kernel string, repeat, wave, stride, pattern, offset, role, skewStep, param2, param3 uint32,
) uint32 {
	isStore := strings.Contains(kernel, "_st_")
	isFragment := strings.Contains(kernel, "fragment_")
	if strings.Contains(kernel, "barrier_pc") {
		return 2304 + 32*repeat
	}
	if strings.Contains(kernel, "empty_") {
		return 496 + 32*wave + repeat
	}
	if strings.Contains(kernel, "filler_") {
		pos := strings.Index(kernel, "filler_f") + 8
		end := strings.IndexByte(kernel[pos:], '_')
		f, _ := strconv.Atoi(kernel[pos : pos+end])
		base := 496 + 32*(wave+1) + 2544 + 32*(wave^0xaa)
		return base + 32*uint32(f)*repeat + 32*repeat
	}
	if strings.Contains(kernel, "barrier_") {
		var skew uint32
		if wave&1 != 0 {
			skew = skewStep
		}
		return 496 + 32*wave + 32*skew*repeat + repeat
	}
	if isFragment {
		if kernel == "lds_probe_fragment_wmma1_kernel" || kernel == "lds_probe_fragment_wmma2_kernel" {
			count := uint32(1)
			if kernel == "lds_probe_fragment_wmma2_kernel" {
				count = 2
			}
			v := float32(16 * count * repeat)
			return math.Float32bits(v)
		}
		fold := uint32(fragmentHalfOne)
		fold *= 8
		return 32 * (fold + repeat)
	}
	width := parseWidth(kernel)
	n := uint32(1)
	if pos := strings.Index(kernel, "_n"); pos >= 0 {
		end := strings.IndexByte(kernel[pos+2:], '_')
		if end >= 0 {
			if val, err := strconv.Atoi(kernel[pos+2 : pos+2+end]); err == nil {
				n = uint32(val)
			}
		}
	}
	isRW2 := strings.Contains(kernel, "_rw2_")
	if strings.Contains(kernel, "_rw_") || isRW2 {
		writer := role&(1<<wave) != 0
		readDelta := uint32(2048)
		activeLanes := uint32(32)
		if isRW2 {
			if param2 != 0 {
				readDelta = param2
			}
			if param3 != 0 {
				activeLanes = param3
			}
		} else if param3 != 0 {
			readDelta = param3
		}
		var sum uint32
		for lane := uint32(0); lane < 32; lane++ {
			if lane >= activeLanes {
				continue
			}
			var got uint32
			addr := patternAddress(lane, stride, pattern, offset)
			if isRW2 {
				addr = lane * stride
			}
			if writer && !isRW2 {
				got = readFold(lane, width, stride, pattern, offset, true)
			} else {
				if !writer {
					addr += readDelta
				}
				for w := uint32(0); w < width/32; w++ {
					got += initFoldAt(addr + 4*w)
				}
			}
			sum += got + repeat
		}
		return sum
	}
	filler := uint32(0)
	if pos := strings.Index(kernel, "_f"); pos >= 0 {
		end := strings.IndexByte(kernel[pos+2:], '_')
		if end >= 0 {
			if val, err := strconv.Atoi(kernel[pos+2 : pos+2+end]); err == nil {
				filler = uint32(val)
			}
		}
	}
	var sum uint32
	copies := n
	if isStore {
		copies = 1
	}
	for lane := uint32(0); lane < 32; lane++ {
		got := readFold(lane, width, stride, pattern, offset, isStore)
		base := lane + (wave + 1) + (lane ^ 0x55) + (wave ^ 0xaa)
		sum += base + copies*got + repeat
	}
	sum += 32 * filler * repeat
	return sum
}

func (b *Benchmark) Verify() {
	if !b.verification {
		return
	}
	waves := b.wgX / waveSize
	for wave := uint32(0); wave < waves; wave++ {
		off := wave * uint32ByteSize
		got := binary.LittleEndian.Uint32(b.waveChecksums[off : off+uint32ByteSize])
		if b.mask&(1<<wave) == 0 {
			if got != 0 {
				panic(fmt.Sprintf("inactive wave %d checksum %d != 0", wave, got))
			}
			continue
		}
		want := expectedChecksum(*kernelNameFlag, b.repeat, wave, b.param0,
			b.param1, b.param2, b.role, b.param0, b.param2, b.param3)
		if got != want {
			panic(fmt.Sprintf("wave %d checksum %d want %d", wave, got, want))
		}
	}
}

func (b *Benchmark) submit(sg *harness.SingleGPU) error {
	b.sg = sg
	b.hsaco = harness.LoadKernelCodeObject(*hsacoPathFlag, *fatbinObjectFlag, *kernelNameFlag, 0)
	b.inputData = make([]byte, inputWords*uint32ByteSize)
	for i := range inputWords {
		binary.LittleEndian.PutUint32(b.inputData[i*uint32ByteSize:], uint32(i))
	}
	b.waveCycles = make([]byte, maxWaves*uint64ByteSize)
	b.waveChecksums = make([]byte, maxWaves*uint32ByteSize)
	b.waveSinks = make([]byte, maxWaves*uint32ByteSize)
	b.exec()
	return nil
}

func (b *Benchmark) verify(sg *harness.SingleGPU) error {
	b.Verify()
	waves := b.wgX / waveSize
	for wave := uint32(0); wave < waves; wave++ {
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
	if b.wgX == 0 || b.wgX%waveSize != 0 || b.wgX > maxWaves*waveSize {
		panic("-wg-x must be a multiple of 32 and at most 512")
	}
	inPtr := b.sg.AllocateAndCopy(b.inputData)
	cyclesPtr := b.sg.AllocateOutput(uint64(len(b.waveCycles)))
	checksumsPtr := b.sg.AllocateOutput(uint64(len(b.waveChecksums)))
	sinksPtr := b.sg.AllocateOutput(uint64(len(b.waveSinks)))
	launch := harness.NewLaunchDims(b.gridX, 1, 1, uint16(b.wgX), 1, 1)
	fmt.Printf(
		"lds_fragment_probe: kernel=%s grid=(%d,1,1) block=(%d,1,1) "+
			"repeat=%d mask=%#x role=%#x p0=%d p1=%d p2=%d p3=%d vgpr=%d sgpr=%d lds=%dB kernarg=%dB\n",
		*kernelNameFlag, b.gridX, b.wgX, b.repeat, b.mask, b.role,
		b.param0, b.param1, b.param2, b.param3,
		b.hsaco.WIVgprCount, b.hsaco.WFSgprCount, b.hsaco.GroupSegmentByteSize,
		b.hsaco.KernargSegmentByteSize,
	)
	args := make([]byte, kernargSize)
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
	binary.LittleEndian.PutUint32(args[72:76], b.param3)
	harness.WriteDispatchHiddenArgs(args, hiddenArgOffset, launch)
	for i := uint32(0); i <= uint32(b.warmupDispatches); i++ {
		b.sg.LaunchKernel(b.hsaco, launch.GlobalSize(), launch.WorkgroupSize(), args)
	}
	b.sg.EnqueueCopyD2H(b.waveCycles, cyclesPtr)
	b.sg.EnqueueCopyD2H(b.waveChecksums, checksumsPtr)
	b.sg.EnqueueCopyD2H(b.waveSinks, sinksPtr)
}

func main() {
	flag.Parse()
	b := NewBenchmark()
	b.EnableVerification()
	harness.RunExperiment(b.submit, b.verify)
}
