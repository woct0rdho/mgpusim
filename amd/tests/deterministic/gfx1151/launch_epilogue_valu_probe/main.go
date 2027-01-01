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
	uint32ByteSize = 4
	waveSize       = 32
	maxWaves       = 16
)

type kernelKind int

const (
	kindEmpty kernelKind = iota
	kindSkew
	kindMWG
	kindDealloc
	kindStudy34
)

var kernelTable = map[string]kernelKind{
	"lev_empty_kernel":              kindEmpty,
	"lev_wave_launch_skew_kernel":   kindSkew,
	"lev_mwg_lds16_kernel":          kindMWG,
	"lev_mwg_lds32_kernel":          kindMWG,
	"lev_mwg_lds48_kernel":          kindMWG,
	"lev_mwg_lds64_kernel":          kindMWG,
	"lev_dealloc_off_kernel":        kindDealloc,
	"lev_dealloc_on_kernel":         kindDealloc,
	"lev_dealloc_v192_off_kernel":   kindDealloc,
	"lev_dealloc_lds32_off_kernel":  kindDealloc,
	"lev_dealloc_lds32_on_kernel":   kindDealloc,
	"lev_ds_store_b16_lat_kernel":   kindStudy34,
	"lev_ds_store_b16_hi_lat_kernel": kindStudy34,
	"lev_ds_store_b16_burst_kernel": kindStudy34,
	"lev_ds_store_b16_hi_burst_kernel": kindStudy34,
	"lev_cshuffle_lds_kernel":       kindStudy34,
	"lev_valu_rate_kernel":          kindStudy34,
	"lev_wmma_bank_kernel":          kindStudy34,
	"lev_smem_clause_kernel":        kindStudy34,
	"lev_bar_gl0inv_kernel":         kindStudy34,
}

var (
	hsacoPathFlag    = flag.String("hsaco", "", "Optional extracted HSACO path.")
	fatbinObjectFlag = flag.String("fatbin-object", defaultFatbinObjectPath(), "Fatbin object path.")
	kernelNameFlag   = flag.String("kernel", "lev_empty_kernel", "Kernel symbol name.")
	gridXFlag        = flag.Uint("grid-x", 1, "Grid size X.")
	wgXFlag          = flag.Uint("wg-x", 32, "Workgroup size X (multiple of 32, <=512).")
	repeatFlag       = flag.Uint("repeat", 64, "Repeat count (or n_stores for dealloc kernels).")
	maskFlag         = flag.String("mask", "0x01", "Active wave mask for Study 3/4 kernels.")
	param0Flag       = flag.String("param0", "0", "Study parameter 0 (spin/addr_mode/op_mode/bank_mode).")
	param1Flag       = flag.String("param1", "0", "Study parameter 1 (stride_u32 for dealloc kernels).")
	launchesFlag     = flag.Uint("launches", 1, "Number of sequential launches.")
	dumpWavesFlag    = flag.Bool("dump-waves", false, "Print per-wave timestamp and HW_ID1 records.")
)

func sourceDir() string {
	_, file, _, ok := runtime.Caller(0)
	if !ok {
		panic("failed to resolve source path")
	}
	return filepath.Dir(file)
}

func defaultFatbinObjectPath() string {
	return filepath.Join(sourceDir(), "hip", "build", "launch_epilogue_valu_probe.cuda.o")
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
	kind      kernelKind
	gridX     uint32
	wgX       uint32
	repeat    uint32
	mask      uint32
	param0    uint32
	param1    uint32
	launches  uint32
	dumpWaves bool
	outBuf    []byte
}

func NewBenchmark() *Benchmark {
	kind, ok := kernelTable[*kernelNameFlag]
	if !ok {
		panic(fmt.Sprintf("unknown kernel %q", *kernelNameFlag))
	}
	mask := parseU32(*maskFlag)
	if mask >= 1<<maxWaves {
		panic("mask must use only low 16 bits")
	}
	return &Benchmark{
		kind:      kind,
		gridX:     uint32(*gridXFlag),
		wgX:       uint32(*wgXFlag),
		repeat:    uint32(*repeatFlag),
		mask:      mask,
		param0:    parseU32(*param0Flag),
		param1:    parseU32(*param1Flag),
		launches:  uint32(*launchesFlag),
		dumpWaves: *dumpWavesFlag,
	}
}

func (b *Benchmark) packKernelArgs(
	outPtr, dstPtr uint64, strideU32 uint32, launch harness.LaunchDims,
) []byte {
	if b.kind == kindEmpty {
		return nil
	}
	args := make([]byte, max(uint64(272), b.hsaco.KernargSegmentByteSize))
	switch b.kind {
	case kindSkew:
		binary.LittleEndian.PutUint64(args[0:8], outPtr)
		binary.LittleEndian.PutUint32(args[8:12], b.param0)
		harness.TryWriteDispatchHiddenArgs(args, 16, launch)
	case kindMWG:
		binary.LittleEndian.PutUint64(args[0:8], outPtr)
		binary.LittleEndian.PutUint32(args[8:12], b.repeat)
		harness.TryWriteDispatchHiddenArgs(args, 16, launch)
	case kindDealloc:
		binary.LittleEndian.PutUint64(args[0:8], dstPtr)
		binary.LittleEndian.PutUint64(args[8:16], outPtr)
		binary.LittleEndian.PutUint32(args[16:20], b.repeat)
		binary.LittleEndian.PutUint32(args[20:24], strideU32)
		harness.TryWriteDispatchHiddenArgs(args, 24, launch)
	case kindStudy34:
		binary.LittleEndian.PutUint64(args[0:8], outPtr)
		binary.LittleEndian.PutUint32(args[8:12], b.repeat)
		binary.LittleEndian.PutUint32(args[12:16], b.mask)
		binary.LittleEndian.PutUint32(args[16:20], b.param0)
		harness.TryWriteDispatchHiddenArgs(args, 24, launch)
	}
	return args
}

func (b *Benchmark) submit(sg *harness.SingleGPU) error {
	b.hsaco = harness.LoadKernelCodeObject(*hsacoPathFlag, *fatbinObjectFlag, *kernelNameFlag, 0)

	totalWaves := b.gridX * (b.wgX / waveSize)
	outU32 := max(uint64(totalWaves)*4, 4096)
	b.outBuf = make([]byte, outU32*uint32ByteSize)

	var outPtr, dstPtr uint64
	if b.kind != kindEmpty {
		outPtr = uint64(sg.AllocateAndCopy(b.outBuf))
	}
	strideU32 := b.param1
	if strideU32 == 0 {
		strideU32 = 8192
	}
	if b.kind == kindDealloc {
		dstBytes := uint64(totalWaves) * uint64(strideU32) * uint32ByteSize
		dstPtr = uint64(sg.AllocateOutput(dstBytes))
	}

	launch := harness.NewLaunchDims(b.gridX, 1, 1, uint16(b.wgX), 1, 1)
	args := b.packKernelArgs(outPtr, dstPtr, strideU32, launch)

	fmt.Printf(
		"launch_epilogue_valu_probe: kernel=%s grid=(%d,1,1) block=(%d,1,1) "+
			"repeat=%d mask=%#x param0=%d param1=%d launches=%d "+
			"hsaco_vgpr=%d hsaco_sgpr=%d lds=%dB private=%dB\n",
		*kernelNameFlag, b.gridX, b.wgX, b.repeat, b.mask,
		b.param0, b.param1, b.launches,
		b.hsaco.WIVgprCount, b.hsaco.WFSgprCount,
		b.hsaco.GroupSegmentByteSize, b.hsaco.PrivateSegmentByteSize,
	)

	for i := uint32(0); i < b.launches; i++ {
		if b.kind == kindEmpty {
			sg.Runtime.EnqueueLaunchKernel(
				sg.Queue, b.hsaco, launch.GlobalSize(), launch.WorkgroupSize(), nil,
			)
		} else {
			sg.LaunchKernel(b.hsaco, launch.GlobalSize(), launch.WorkgroupSize(), args)
		}
	}
	if b.kind != kindEmpty {
		sg.EnqueueCopyD2H(b.outBuf, gpuruntime.Ptr(outPtr))
	}
	return nil
}

func (b *Benchmark) decodeWaveRecord(
	w, wgWaves uint32,
) (dur, chk uint32, ok bool) {
	base := w * 4 * uint32ByteSize
	a := binary.LittleEndian.Uint32(b.outBuf[base : base+4])
	bv := binary.LittleEndian.Uint32(b.outBuf[base+4 : base+8])
	c := binary.LittleEndian.Uint32(b.outBuf[base+8 : base+12])
	d := binary.LittleEndian.Uint32(b.outBuf[base+12 : base+16])
	if b.kind == kindSkew || b.kind == kindMWG || b.kind == kindDealloc {
		dur = bv - a
		if b.dumpWaves {
			fmt.Printf("wave=%d wg=%d w=%d t0=%d t1=%d dur=%d se=%d sa=%d wgp=%d simd=%d slot=%d chk=%#08x\n",
				w, w/wgWaves, w%wgWaves, a, bv, dur,
				(c>>18)&0x7, (c>>16)&0x1, (c>>10)&0xf, (c>>8)&0x3, c&0x1f, d)
		}
		return dur, d, true
	}
	if a == 0 && bv == 0 && c == 0 {
		return 0, 0, false
	}
	if b.dumpWaves {
		fmt.Printf("wave=%d cy=%d chk=%#08x hwid=%#08x\n", w, a, bv, c)
	}
	return a, bv, true
}

func (b *Benchmark) verify(_ *harness.SingleGPU) error {
	if b.kind == kindEmpty {
		fmt.Printf("SUMMARY kernel=%s grid=%d wg=%d launches=%d\n",
			*kernelNameFlag, b.gridX, b.wgX, b.launches)
		return nil
	}

	wgWaves := b.wgX / waveSize
	totalWaves := b.gridX * wgWaves
	var sumCy uint64
	var active, maxCy, chkXor uint32
	minCy := uint32(math.MaxUint32)

	for w := uint32(0); w < totalWaves; w++ {
		dur, chk, ok := b.decodeWaveRecord(w, wgWaves)
		if !ok {
			continue
		}
		sumCy += uint64(dur)
		minCy = min(minCy, dur)
		maxCy = max(maxCy, dur)
		chkXor ^= chk
		active++
	}

	mean := 0.0
	if active > 0 {
		mean = float64(sumCy) / float64(active)
	} else {
		minCy = 0
	}
	fmt.Printf("SUMMARY kernel=%s grid=%d wg=%d repeat=%d param0=%d active=%d mean=%.2f min=%d max=%d chk=%#08x\n",
		*kernelNameFlag, b.gridX, b.wgX, b.repeat, b.param0, active, mean, minCy, maxCy, chkXor)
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
