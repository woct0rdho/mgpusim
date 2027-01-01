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
	fillWord       = uint32(0x3f800000)
)

type kernelKind int

const (
	kindPChase kernelKind = iota
	kindStreamRead
	kindSliceStride
	kindStoreB128
	kindStoreB64
	kindStoreB32
	kindLDSStore
	kindCopyB128
	kindScratch
	kindCoalesce
	kindCoalesceU16
	kindGL0Inv
	kindStoreStrided
	kindTileReuse2D
)

type kernelMeta struct {
	kind        kernelKind
	opsPerGroup uint32
}

var kernelTable = map[string]kernelMeta{
	"ch_pchase_default_kernel":        {kind: kindPChase, opsPerGroup: 8},
	"ch_pchase_glc_kernel":            {kind: kindPChase, opsPerGroup: 8},
	"ch_pchase_slc_kernel":            {kind: kindPChase, opsPerGroup: 8},
	"ch_pchase_dlc_kernel":            {kind: kindPChase, opsPerGroup: 8},
	"ch_pchase_glc_slc_kernel":        {kind: kindPChase, opsPerGroup: 8},
	"ch_pchase_glc_slc_dlc_kernel":    {kind: kindPChase, opsPerGroup: 8},
	"ch_spchase_kernel":               {kind: kindPChase, opsPerGroup: 8},
	"ch_gl0_inv_standalone_kernel":    {kind: kindGL0Inv, opsPerGroup: 16},
	"ch_pchase_gl0_inv_kernel":        {kind: kindPChase, opsPerGroup: 8},
	"ch_stream_read_b128_kernel":      {kind: kindStreamRead, opsPerGroup: 16},
	"ch_stream_read_b128_glc_kernel":  {kind: kindStreamRead, opsPerGroup: 16},
	"ch_slice_stride_glc_kernel":      {kind: kindSliceStride, opsPerGroup: 16},
	"ch_slice_stride_default_kernel":  {kind: kindSliceStride, opsPerGroup: 16},
	"ch_store_b128_vscnt0_kernel":     {kind: kindStoreB128, opsPerGroup: 16},
	"ch_store_b128_vscnt2_kernel":     {kind: kindStoreB128, opsPerGroup: 16},
	"ch_store_b128_vscnt4_kernel":     {kind: kindStoreB128, opsPerGroup: 16},
	"ch_store_b128_vscnt8_kernel":     {kind: kindStoreB128, opsPerGroup: 16},
	"ch_store_b128_nowait_kernel":     {kind: kindStoreB128, opsPerGroup: 16},
	"ch_store_b64_nowait_kernel":      {kind: kindStoreB64, opsPerGroup: 16},
	"ch_store_b32_nowait_kernel":      {kind: kindStoreB32, opsPerGroup: 16},
	"ch_lds_store_b128_nowait_kernel": {kind: kindLDSStore, opsPerGroup: 16},
	"ch_copy_b128_kernel":             {kind: kindCopyB128, opsPerGroup: 8},
	"ch_scratch_bw_b128_kernel":       {kind: kindScratch, opsPerGroup: 16},
	"ch_scratch_load_l0v_b128_kernel": {kind: kindScratch, opsPerGroup: 8},
	"ch_scratch_load_gl1_b128_kernel": {kind: kindScratch, opsPerGroup: 16},
	"ch_scratch_lat_load_b32_kernel":  {kind: kindScratch, opsPerGroup: 8},
	"ch_scratch_lat_store_b32_kernel": {kind: kindGL0Inv, opsPerGroup: 8},
	"ch_coalesce_b128_kernel":         {kind: kindCoalesce, opsPerGroup: 8},
	"ch_coalesce_b64_kernel":          {kind: kindCoalesce, opsPerGroup: 8},
	"ch_coalesce_b32_kernel":          {kind: kindCoalesce, opsPerGroup: 8},
	"ch_coalesce_u16_kernel":              {kind: kindCoalesceU16, opsPerGroup: 8},
	"ch_coalesce_sload_b128_kernel":       {kind: kindCoalesce, opsPerGroup: 8},
	"ch_store_b128_strided_kernel":        {kind: kindStoreStrided, opsPerGroup: 8},
	"ch_store_b128_strided_vscnt0_kernel": {kind: kindStoreStrided, opsPerGroup: 4},
	"ch_tile_reuse_2d_kernel":             {kind: kindTileReuse2D, opsPerGroup: 8},
}

var hsacoPathFlag = flag.String("hsaco", "", "Optional extracted HSACO path.")
var fatbinObjectFlag = flag.String("fatbin-object", defaultFatbinObjectPath(), "Fatbin object path.")
var kernelNameFlag = flag.String("kernel", "ch_pchase_default_kernel", "Kernel symbol name.")
var gridXFlag = flag.Uint("grid-x", 1, "Grid size X.")
var wgXFlag = flag.Uint("wg-x", 32, "Workgroup size X (multiple of 32, <=512).")
var repeatGroupsFlag = flag.Uint("repeat-groups", 128, "Timed repeat groups.")
var warmupGroupsFlag = flag.Uint("warmup-groups", 0, "In-dispatch warmup groups.")
var maskFlag = flag.String("mask", "0x01", "Active wave mask.")
var param0Flag = flag.String("param0", "8192", "Study parameter 0.")
var param1Flag = flag.String("param1", "128", "Study parameter 1.")
var waveStrideFlag = flag.String("wave-stride", "0", "Optional wave-stride / ring-mask parameter.")
var cyclicFlag = flag.Bool("cyclic", false, "Use deterministic cyclic order instead of shuffled pointer chase.")

func sourceDir() string {
	_, file, _, ok := runtime.Caller(0)
	if !ok {
		panic("failed to resolve source path")
	}
	return filepath.Dir(file)
}

func defaultFatbinObjectPath() string {
	return filepath.Join(sourceDir(), "hip", "build", "cache_hierarchy_bw_probe.cuda.o")
}

func parseU32(raw string) uint32 {
	value, err := strconv.ParseUint(strings.TrimSpace(raw), 0, 32)
	if err != nil {
		panic(fmt.Sprintf("invalid uint32 %q: %v", raw, err))
	}
	return uint32(value)
}

func buildPChaseTable(wsBytes, strideBytes uint32, cyclic bool, totalHops uint64) ([]byte, uint32) {
	if strideBytes < 4 {
		strideBytes = 128
	}
	nodes := wsBytes / strideBytes
	if nodes < 2 {
		nodes = 2
	}
	totalBytes := uint64(nodes) * uint64(strideBytes)
	buf := make([]byte, totalBytes)
	order := make([]uint32, nodes)
	for i := uint32(0); i < nodes; i++ {
		order[i] = i
	}
	if !cyclic {
		rng := uint64(0x123456789ABCDEF0)
		for i := nodes - 1; i > 1; i-- {
			rng = rng*6364136223846793005 + 1442695040888963407
			j := uint32(1) + uint32((rng>>32)%uint64(i))
			order[i], order[j] = order[j], order[i]
		}
	}
	for i := uint32(0); i < nodes; i++ {
		cur := order[i]
		nxt := order[(i+1)%nodes]
		off := uint64(cur) * uint64(strideBytes)
		binary.LittleEndian.PutUint32(buf[off:off+4], nxt*strideBytes)
	}
	curOff := uint32(0)
	for h := uint64(0); h < totalHops; h++ {
		curOff = binary.LittleEndian.Uint32(buf[curOff : curOff+4])
	}
	return buf, curOff
}

type Benchmark struct {
	sg           *harness.SingleGPU
	hsaco        *insts.KernelCodeObject
	meta         kernelMeta
	gridX        uint32
	wgX          uint32
	repeat       uint32
	warmup       uint32
	mask         uint32
	param0       uint32
	param1       uint32
	waveStride   uint32
	cyclic       bool
	wantChk      uint32
	blockCycles  []byte
	blockChks    []byte
	blockHWIDs   []byte
	verification bool
}

func NewBenchmark() *Benchmark {
	meta, ok := kernelTable[*kernelNameFlag]
	if !ok {
		panic(fmt.Sprintf("unknown kernel %q", *kernelNameFlag))
	}
	mask := parseU32(*maskFlag)
	if mask >= 1<<maxWaves {
		panic("mask must use only low 16 bits")
	}
	return &Benchmark{
		meta:       meta,
		gridX:      uint32(*gridXFlag),
		wgX:        uint32(*wgXFlag),
		repeat:     uint32(*repeatGroupsFlag),
		warmup:     uint32(*warmupGroupsFlag),
		mask:       mask,
		param0:     parseU32(*param0Flag),
		param1:     parseU32(*param1Flag),
		waveStride: parseU32(*waveStrideFlag),
		cyclic:     *cyclicFlag,
	}
}

func (b *Benchmark) EnableVerification() { b.verification = true }

func (b *Benchmark) streamRegionBytes(iterB uint64, waves uint32) uint64 {
	need := max(iterB, uint64(b.param0)+1)
	if b.param0 == 0 {
		need = iterB * max(uint64(1), uint64(b.warmup)+uint64(b.repeat))
	}
	b.waveStride = uint32((need + 4095) &^ 4095)
	return uint64(b.gridX) * uint64(waves) * uint64(b.waveStride)
}

func (b *Benchmark) prepareBuffers(waves uint32) (inBytes, outBytes uint64, inData []byte) {
	inBytes, outBytes = 4096, 4096
	b.wantChk = fillWord + fillWord

	switch b.meta.kind {
	case kindPChase:
		stride := max(uint32(128), b.param1)
		ws := max(b.param0, 2*stride)
		totalHops := uint64(8) * (uint64(b.warmup) + uint64(b.repeat))
		inData, b.wantChk = buildPChaseTable(ws, stride, b.cyclic, totalHops)
		inBytes = uint64(len(inData))
	case kindStreamRead:
		inBytes = b.prepareStreamReadSize(waves)
	case kindSliceStride:
		stride := max(uint32(128), b.param0)
		nlines := max(uint32(16), b.param1)
		inBytes = max(uint64(4096), uint64(nlines)*uint64(stride))
	case kindStoreB128, kindStoreB64, kindStoreB32:
		outBytes = b.prepareStoreSize(waves)
		b.wantChk = fillWord
	case kindCopyB128:
		if b.param1 == 1 {
			inBytes = max(uint64(4096), uint64(b.param0)+1)
		} else {
			inBytes = b.streamRegionBytes(4096, waves)
		}
		outBytes = inBytes
	case kindCoalesce, kindCoalesceU16:
		inBytes = b.prepareCoalesceSize(waves)
	case kindScratch:
		b.wantChk = fillWord + fillWord
	case kindLDSStore, kindGL0Inv:
		b.wantChk = fillWord
	case kindStoreStrided:
		outBytes = b.prepareStoreStridedSize()
		b.wantChk = fillWord
	case kindTileReuse2D:
		inBytes = b.prepareTileReuseSize()
		b.wantChk = fillWord + fillWord
	}
	return inBytes, outBytes, inData
}

func (b *Benchmark) prepareStreamReadSize(waves uint32) uint64 {
	switch b.param1 {
	case 1:
		return max(uint64(8192), uint64(b.param0)+1)
	case 2:
		return 4 * max(uint64(8192), uint64(b.param0)+1)
	default:
		return b.streamRegionBytes(8192, waves)
	}
}

func (b *Benchmark) prepareStoreSize(waves uint32) uint64 {
	iterB := map[kernelKind]uint64{
		kindStoreB128: 8192,
		kindStoreB64:  4096,
		kindStoreB32:  2048,
	}[b.meta.kind]
	if b.param1 == 1 {
		return max(iterB, uint64(b.param0)+1)
	}
	return b.streamRegionBytes(iterB, waves)
}

func (b *Benchmark) prepareStoreStridedSize() uint64 {
	pat := (b.param1 >> 24) & 0x3
	rs := b.param1 & 0x00FFFFFF
	opStep := uint64(4096)
	if pat == 0 {
		opStep = 8 * uint64(rs)
	} else if pat == 1 {
		opStep = 16 * uint64(rs)
	}
	ringB := uint64(1 << 20)
	if b.param0 != 0 {
		ringB = uint64(b.param0) + 1
	}
	return ringB + max(uint64(4096), opStep)
}

func (b *Benchmark) prepareTileReuseSize() uint64 {
	nm := uint64(b.param0 >> 16)
	nn := uint64(b.param0 & 0xFFFF)
	kit := uint64(b.waveStride)
	if kit == 0 {
		kit = 8
	}
	return (nm + nn) * kit * 16384
}

func (b *Benchmark) prepareCoalesceSize(waves uint32) uint64 {
	span := uint32(16)
	if b.param0 != 0 {
		span = 31*b.param0 + 16
	}
	lstep := uint32(128)
	for lstep < span+b.param1 && lstep < (1<<20) {
		lstep <<= 1
	}
	minRing := lstep * 8 * waves
	if b.waveStride == 0 {
		p := uint32(4096)
		for p < minRing {
			p <<= 1
		}
		b.waveStride = p - 1
	}
	if b.meta.kind == kindCoalesceU16 {
		half := fillWord & 0xFFFF
		if (b.param1 & 2) != 0 {
			half = fillWord >> 16
		}
		b.wantChk = half + half
	}
	return uint64(b.waveStride) + 1 + uint64(lstep) + uint64(b.param1) + 64
}

func (b *Benchmark) submit(sg *harness.SingleGPU) error {
	b.sg = sg
	b.hsaco = harness.LoadKernelCodeObject(*hsacoPathFlag, *fatbinObjectFlag, *kernelNameFlag, 0)

	inBytes, outBytes, inData := b.prepareBuffers(b.wgX / waveSize)

	if inData == nil {
		inData = make([]byte, inBytes)
		for i := 0; i+4 <= len(inData); i += 4 {
			binary.LittleEndian.PutUint32(inData[i:i+4], fillWord)
		}
	}

	b.blockCycles = make([]byte, uint64(b.gridX)*maxWaves*uint64ByteSize)
	b.blockChks = make([]byte, uint64(b.gridX)*maxWaves*uint32ByteSize)
	b.blockHWIDs = make([]byte, uint64(b.gridX)*uint32ByteSize)

	inPtr := sg.AllocateAndCopy(inData)
	outPtr := sg.AllocateOutput(outBytes)
	cycPtr := sg.AllocateOutput(uint64(len(b.blockCycles)))
	chkPtr := sg.AllocateOutput(uint64(len(b.blockChks)))
	hwidPtr := sg.AllocateOutput(uint64(len(b.blockHWIDs)))

	args := make([]byte, max(uint64(256), b.hsaco.KernargSegmentByteSize))
	binary.LittleEndian.PutUint64(args[0:8], uint64(cycPtr))
	binary.LittleEndian.PutUint64(args[8:16], uint64(chkPtr))
	binary.LittleEndian.PutUint64(args[16:24], uint64(hwidPtr))
	binary.LittleEndian.PutUint64(args[24:32], uint64(inPtr))
	binary.LittleEndian.PutUint64(args[32:40], uint64(outPtr))
	binary.LittleEndian.PutUint32(args[40:44], b.repeat)
	binary.LittleEndian.PutUint32(args[44:48], b.warmup)
	binary.LittleEndian.PutUint32(args[48:52], b.mask)
	binary.LittleEndian.PutUint32(args[52:56], b.param0)
	binary.LittleEndian.PutUint32(args[56:60], b.param1)
	binary.LittleEndian.PutUint32(args[60:64], b.waveStride)

	launch := harness.NewLaunchDims(b.gridX, 1, 1, uint16(b.wgX), 1, 1)
	harness.TryWriteDispatchHiddenArgs(args, 64, launch)
	fmt.Printf(
		"cache_hierarchy_bw_probe: kernel=%s grid=(%d,1,1) block=(%d,1,1) "+
			"repeat=%d warmup=%d mask=%#x param0=%#x param1=%d wave_stride=%d "+
			"in=%dB out=%dB hsaco_vgpr=%d hsaco_sgpr=%d private=%dB\n",
		*kernelNameFlag, b.gridX, b.wgX, b.repeat, b.warmup, b.mask,
		b.param0, b.param1, b.waveStride, inBytes, outBytes,
		b.hsaco.WIVgprCount, b.hsaco.WFSgprCount, b.hsaco.PrivateSegmentByteSize,
	)

	sg.LaunchKernel(b.hsaco, launch.GlobalSize(), launch.WorkgroupSize(), args)
	sg.EnqueueCopyD2H(b.blockCycles, cycPtr)
	sg.EnqueueCopyD2H(b.blockChks, chkPtr)
	sg.EnqueueCopyD2H(b.blockHWIDs, hwidPtr)
	return nil
}

func (b *Benchmark) verify(sg *harness.SingleGPU) error {
	_ = sg
	waves := int(b.wgX / waveSize)
	var sum float64
	minCyc := uint64(math.MaxUint64)
	var maxCyc uint64
	var cnt int
	for blk := uint32(0); blk < b.gridX; blk++ {
		id := binary.LittleEndian.Uint32(b.blockHWIDs[blk*4 : (blk+1)*4])
		wgp := (id >> 10) & 0xf
		sa := (id >> 16) & 0x1
		se := (id >> 18) & 0x3
		w0 := binary.LittleEndian.Uint64(b.blockCycles[blk*maxWaves*8 : blk*maxWaves*8+8])
		fmt.Printf("model_block%d: hwid1=%#x se=%d sa=%d wgp=%d wave0_cycles=%d\n",
			blk, id, se, sa, wgp, w0)
		for w := 0; w < waves; w++ {
			if (b.mask & (1 << w)) == 0 {
				continue
			}
			idx := int(blk)*maxWaves + w
			cyc := binary.LittleEndian.Uint64(b.blockCycles[idx*8 : (idx+1)*8])
			chk := binary.LittleEndian.Uint32(b.blockChks[idx*4 : (idx+1)*4])
			sum += float64(cyc)
			if cyc < minCyc {
				minCyc = cyc
			}
			if cyc > maxCyc {
				maxCyc = cyc
			}
			cnt++
			if b.verification && chk != b.wantChk {
				return fmt.Errorf("block %d wave %d checksum mismatch for %s: got %#x want %#x",
					blk, w, *kernelNameFlag, chk, b.wantChk)
			}
		}
	}
	mean := 0.0
	if cnt > 0 {
		mean = sum / float64(cnt)
	}
	fmt.Printf("model_summary: mean_cycles=%.2f min_cycles=%d max_cycles=%d\n", mean, minCyc, maxCyc)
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
