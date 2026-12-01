package main

import (
	"encoding/binary"
	"flag"
	"fmt"
	"math"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/sarchlab/mgpusim/v5/amd/insts"
	gpuruntime "github.com/sarchlab/mgpusim/v5/amd/runtime"
	"github.com/sarchlab/mgpusim/v5/amd/tests/deterministic/internal/harness"
)

const (
	// The generated code object is emitted as an amdhsa/OpenCL-style kernel.
	// Besides the explicit pointer and repeat-group argument, the kernarg buffer
	// also carries launch-shape metadata such as block counts, workgroup sizes,
	// remainders, and global offsets.
	kernelArgSize         = 272
	hiddenArgOffset       = 16
	float32ByteSize       = 4
	waveSize              = 32
	wmmaOpsPerRepeatGroup = 8
	wmmaProductsPerWMMAOp = 16
	defaultRepeatGroups   = 16384
	defaultKernelName     = "wmma_dualwave_scheduler_kernel"
)

var hsacoPathFlag = flag.String(
	"hsaco",
	"",
	"Optional path to an extracted HSACO file. If empty, extract from -fatbin-object.",
)

var fatbinObjectFlag = flag.String(
	"fatbin-object",
	defaultFatbinObjectPath(),
	"Path to the host object that contains the embedded scheduler microbenchmark fatbin.",
)

var kernelNameFlag = flag.String(
	"kernel",
	defaultKernelName,
	"Kernel symbol name.",
)

var repeatGroupsFlag = flag.Uint(
	"repeat-groups",
	defaultRepeatGroups,
	"Number of 8-WMMA repeat groups each wave executes.",
)

var gridXFlag = flag.Uint(
	"grid-x",
	1,
	"Grid size X in workgroups.",
)

var wgXFlag = flag.Uint(
	"wg-x",
	256,
	"Workgroup size X in threads. Must be a multiple of 32.",
)

type Benchmark struct {
	sg *harness.SingleGPU

	hsaco        *insts.KernelCodeObject
	outData      []byte
	verification bool
}

func sourceDir() string {
	_, file, _, ok := runtime.Caller(0)
	if !ok {
		panic("failed to resolve source path")
	}

	return filepath.Dir(file)
}

func defaultFatbinObjectPath() string {
	return filepath.Join(sourceDir(), "hip", "build", "wmma_dualwave_scheduler.cuda.o")
}

func NewBenchmark() *Benchmark {
	return &Benchmark{}
}

func (b *Benchmark) EnableVerification() {
	b.verification = true
}

func (b *Benchmark) Verify() {
	if !b.verification {
		return
	}

	want := expectedOutputValue()
	wantBits := math.Float32bits(want)
	for i := 0; i < len(b.outData); i += float32ByteSize {
		gotBits := binary.LittleEndian.Uint32(b.outData[i : i+float32ByteSize])
		if gotBits == wantBits {
			continue
		}

		panic(fmt.Sprintf(
			"unexpected output at thread %d: got %g want %g",
			i/float32ByteSize,
			math.Float32frombits(gotBits),
			want,
		))
	}
}

func (b *Benchmark) submit(sg *harness.SingleGPU) error {
	b.sg = sg
	b.loadProgram()
	b.initOutput()
	b.exec()
	return nil
}

func (b *Benchmark) verify(sg *harness.SingleGPU) error {
	b.Verify()
	return nil
}

func (b *Benchmark) loadProgram() {
	b.hsaco = harness.LoadKernelCodeObject(*hsacoPathFlag, *fatbinObjectFlag, *kernelNameFlag, kernelArgSize)
}

func (b *Benchmark) initOutput() {
	threadCount := int(*gridXFlag * *wgXFlag)
	b.outData = make([]byte, threadCount*float32ByteSize)
}

func (b *Benchmark) exec() {
	outPtr := b.sg.AllocateOutput(uint64(len(b.outData)))
	launch := harness.NewLaunchDims(uint32(*gridXFlag), 1, 1, uint16(*wgXFlag), 1, 1)

	fmt.Printf(
		"wmma_dualwave_scheduler: kernel=%s grid=(%d,1,1) block=(%d,1,1) "+
			"repeat_groups=%d hsaco_vgpr=%d hsaco_sgpr=%d lds=%dB kernarg=%dB out=%#x (%dB)\n",
		*kernelNameFlag,
		*gridXFlag,
		*wgXFlag,
		*repeatGroupsFlag,
		b.hsaco.WIVgprCount,
		b.hsaco.WFSgprCount,
		b.hsaco.GroupSegmentByteSize,
		b.hsaco.KernargSegmentByteSize,
		outPtr,
		len(b.outData),
	)

	b.sg.LaunchKernel(
		b.hsaco,
		launch.GlobalSize(),
		launch.WorkgroupSize(),
		makeKernelArgs(outPtr, launch),
	)

	b.sg.EnqueueCopyD2H(b.outData, outPtr)
}

func makeKernelArgs(outPtr gpuruntime.Ptr, launch harness.LaunchDims) []byte {
	args := make([]byte, kernelArgSize)
	binary.LittleEndian.PutUint64(args[0:8], uint64(outPtr))
	binary.LittleEndian.PutUint32(args[8:12], uint32(*repeatGroupsFlag))
	harness.WriteDispatchHiddenArgs(args, hiddenArgOffset, launch)
	return args
}

func expectedOutputValue() float32 {
	opsPerGroup := uint(wmmaOpsPerRepeatGroup)
	if strings.Contains(*kernelNameFlag, "dab_chain") {
		opsPerGroup = 1
	} else if strings.Contains(*kernelNameFlag, "wmma_ratio") {
		opsPerGroup = 2
	}

	return float32(*repeatGroupsFlag * opsPerGroup * uint(wmmaProductsPerWMMAOp))
}

func validateFlags() {
	if *gridXFlag == 0 {
		panic("-grid-x must be positive")
	}

	if *wgXFlag == 0 || *wgXFlag%waveSize != 0 {
		panic("-wg-x must be a positive multiple of 32")
	}

	if *wgXFlag > 1024 {
		panic("-wg-x must not exceed 1024")
	}

	if *repeatGroupsFlag == 0 {
		panic("-repeat-groups must be positive")
	}
}

func main() {
	flag.Parse()
	validateFlags()

	b := NewBenchmark()
	b.EnableVerification()
	harness.RunExperiment(b.submit, b.verify)
}
