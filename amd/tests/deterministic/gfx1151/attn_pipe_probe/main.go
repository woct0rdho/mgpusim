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
	gpuruntime "github.com/sarchlab/mgpusim/v5/amd/runtime"
	"github.com/sarchlab/mgpusim/v5/amd/tests/deterministic/internal/harness"
)

const (
	uint32ByteSize  = 4
	waveSize        = 32
	maxWaves        = 16
	storeWaveBytes  = 65536
	verifyHalfCount = 128
)

var validKernels = map[string]bool{
	"attn_trans_wmma_kernel":   true,
	"attn_softmax_valu_kernel": true,
	"attn_lds_frag_kernel":     true,
	"attn_d16_hi_store_kernel": true,
}

var (
	hsacoPathFlag    = flag.String("hsaco", "", "Optional extracted HSACO path.")
	fatbinObjectFlag = flag.String("fatbin-object", defaultFatbinObjectPath(), "Fatbin object path.")
	kernelNameFlag   = flag.String("kernel", "attn_trans_wmma_kernel", "Kernel symbol name.")
	gridXFlag        = flag.Uint("grid-x", 1, "Grid size X.")
	wgXFlag          = flag.Uint("wg-x", 256, "Workgroup size X (multiple of 32, <=512).")
	repeatFlag       = flag.Uint("repeat", 64, "Repeat count.")
	maskFlag         = flag.String("mask", "0x01", "Active wave mask (low 16 bits).")
	modeFlag         = flag.Uint("mode", 0, "Study mode selector.")
	launchesFlag     = flag.Uint("launches", 1, "Number of sequential launches.")
	dumpWavesFlag    = flag.Bool("dump-waves", false, "Print per-wave cycle and HW_ID1 records.")
)

func sourceDir() string {
	_, file, _, ok := runtime.Caller(0)
	if !ok {
		panic("failed to resolve source path")
	}
	return filepath.Dir(file)
}

func defaultFatbinObjectPath() string {
	return filepath.Join(sourceDir(), "hip", "build", "attn_pipe_probe.cuda.o")
}

func parseU32(raw string) uint32 {
	value, err := strconv.ParseUint(strings.TrimSpace(raw), 0, 32)
	if err != nil {
		panic(fmt.Sprintf("invalid uint32 %q: %v", raw, err))
	}
	return uint32(value)
}

type Benchmark struct {
	hsaco     *insts.KernelCodeObject
	kernel    string
	gridX     uint32
	wgX       uint32
	repeat    uint32
	mask      uint32
	mode      uint32
	launches  uint32
	dumpWaves bool
	outBuf    []byte
	dstHead   []byte
}

func NewBenchmark() *Benchmark {
	if !validKernels[*kernelNameFlag] {
		panic(fmt.Sprintf("unknown kernel %q", *kernelNameFlag))
	}
	mask := parseU32(*maskFlag)
	if mask >= 1<<maxWaves {
		panic("mask must use only low 16 bits")
	}
	return &Benchmark{
		kernel:    *kernelNameFlag,
		gridX:     uint32(*gridXFlag),
		wgX:       uint32(*wgXFlag),
		repeat:    uint32(*repeatFlag),
		mask:      mask,
		mode:      uint32(*modeFlag),
		launches:  uint32(*launchesFlag),
		dumpWaves: *dumpWavesFlag,
	}
}

func (b *Benchmark) isStoreKernel() bool {
	return b.kernel == "attn_d16_hi_store_kernel"
}

func (b *Benchmark) packKernelArgs(
	dstPtr, outPtr uint64, launch harness.LaunchDims,
) []byte {
	args := make([]byte, max(uint64(272), b.hsaco.KernargSegmentByteSize))
	if b.isStoreKernel() {
		binary.LittleEndian.PutUint64(args[0:8], dstPtr)
		binary.LittleEndian.PutUint64(args[8:16], outPtr)
		binary.LittleEndian.PutUint32(args[16:20], b.repeat)
		binary.LittleEndian.PutUint32(args[20:24], b.mask)
		binary.LittleEndian.PutUint32(args[24:28], b.mode)
		harness.TryWriteDispatchHiddenArgs(args, 32, launch)
		return args
	}
	binary.LittleEndian.PutUint64(args[0:8], outPtr)
	binary.LittleEndian.PutUint32(args[8:12], b.repeat)
	binary.LittleEndian.PutUint32(args[12:16], b.mask)
	binary.LittleEndian.PutUint32(args[16:20], b.mode)
	harness.TryWriteDispatchHiddenArgs(args, 24, launch)
	return args
}

func (b *Benchmark) submit(sg *harness.SingleGPU) error {
	b.hsaco = harness.LoadKernelCodeObject(*hsacoPathFlag, *fatbinObjectFlag, b.kernel, 0)

	totalWaves := b.gridX * (b.wgX / waveSize)
	outU32 := max(uint64(totalWaves)*4, 4096)
	b.outBuf = make([]byte, outU32*uint32ByteSize)
	outPtr := uint64(sg.AllocateAndCopy(b.outBuf))

	var dstPtr uint64
	if b.isStoreKernel() {
		dstBytes := uint64(totalWaves) * storeWaveBytes
		dstPtr = uint64(sg.AllocateOutput(dstBytes))
		b.dstHead = make([]byte, verifyHalfCount*2)
	}

	launch := harness.NewLaunchDims(b.gridX, 1, 1, uint16(b.wgX), 1, 1)
	args := b.packKernelArgs(dstPtr, outPtr, launch)

	fmt.Printf(
		"attn_pipe_probe: kernel=%s grid=(%d,1,1) block=(%d,1,1) "+
			"repeat=%d mask=%#x mode=%d launches=%d "+
			"hsaco_vgpr=%d hsaco_sgpr=%d lds=%dB private=%dB\n",
		b.kernel, b.gridX, b.wgX, b.repeat, b.mask, b.mode, b.launches,
		b.hsaco.WIVgprCount, b.hsaco.WFSgprCount,
		b.hsaco.GroupSegmentByteSize, b.hsaco.PrivateSegmentByteSize,
	)

	for i := uint32(0); i < b.launches; i++ {
		sg.LaunchKernel(b.hsaco, launch.GlobalSize(), launch.WorkgroupSize(), args)
	}
	sg.EnqueueCopyD2H(b.outBuf, gpuruntime.Ptr(outPtr))
	if b.isStoreKernel() {
		sg.EnqueueCopyD2H(b.dstHead, gpuruntime.Ptr(dstPtr))
	}
	return nil
}

func (b *Benchmark) verify(_ *harness.SingleGPU) error {
	wgWaves := b.wgX / waveSize
	totalWaves := b.gridX * wgWaves
	var sumCy uint64
	var active, maxCy, chkXor uint32
	minCy := uint32(math.MaxUint32)

	for w := uint32(0); w < totalWaves; w++ {
		base := w * 4 * uint32ByteSize
		cy := binary.LittleEndian.Uint32(b.outBuf[base : base+4])
		chk := binary.LittleEndian.Uint32(b.outBuf[base+4 : base+8])
		hwid := binary.LittleEndian.Uint32(b.outBuf[base+8 : base+12])
		if cy == 0 && chk == 0 && hwid == 0 {
			continue
		}
		if b.dumpWaves {
			fmt.Printf("wave=%d cy=%d chk=%#08x hwid=%#08x\n", w, cy, chk, hwid)
		}
		sumCy += uint64(cy)
		minCy = min(minCy, cy)
		maxCy = max(maxCy, cy)
		chkXor ^= chk
		active++
	}
	if active == 0 {
		minCy = 0
	}

	var memChk uint32
	if b.isStoreKernel() && len(b.dstHead) >= verifyHalfCount*2 {
		for i := 0; i < verifyHalfCount; i++ {
			v := binary.LittleEndian.Uint16(b.dstHead[i*2 : i*2+2])
			memChk = (memChk * 131) ^ uint32(v)
		}
	}

	mean := 0.0
	if active > 0 {
		mean = float64(sumCy) / float64(active)
	}
	fmt.Printf(
		"SUMMARY kernel=%s grid=%d wg=%d repeat=%d mask=%#x mode=%d active=%d "+
			"mean=%.2f min=%d max=%d chk=%#08x mem_chk=%#08x\n",
		b.kernel, b.gridX, b.wgX, b.repeat, b.mask, b.mode, active,
		mean, minCy, maxCy, chkXor, memChk,
	)
	return nil
}

func main() {
	flag.Parse()
	if *gridXFlag == 0 || *wgXFlag == 0 || (*wgXFlag%waveSize) != 0 ||
		*wgXFlag > maxWaves*waveSize || *launchesFlag == 0 {
		panic("invalid grid-x, wg-x, or launches")
	}
	b := NewBenchmark()
	harness.RunExperiment(b.submit, b.verify)
}
