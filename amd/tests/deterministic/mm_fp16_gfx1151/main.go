package main

import (
	"debug/elf"
	"encoding/binary"
	"flag"
	"fmt"
	"os"

	"github.com/sarchlab/mgpusim/v5/amd/benchmarks"
	"github.com/sarchlab/mgpusim/v5/amd/driver"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/samples/runner"
)

var fatbinObjectFlag = flag.String(
	"fatbin-object",
	"/home/wd/ComfyUI-FeatherOps/kernel/hip/build/mm_hip_fp16_ext/hip_kernel_fp16.cuda.o",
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

var mFlag = flag.Int64("m", 16, "Matrix M dimension.")
var nFlag = flag.Int64("n", 32, "Matrix N dimension.")
var kFlag = flag.Int64("k", 32, "Matrix K dimension.")
var hasBiasFlag = flag.Bool("bias", false, "Enable bias addition.")

const (
	kernelArgSize    = 60
	threadsPerBlockX = 32
	configBlockM     = 16
	configBlockN     = 32
	halfByteSize     = 2
)

// Benchmark launches one concrete FP16 gfx1151 kernel specialization.
type Benchmark struct {
	driver  *driver.Driver
	context *driver.Context
	gpu     int

	hsaco *insts.KernelCodeObject

	aData      []byte
	bPrepacked []byte
	biasData   []byte
	outData    []byte

	useUnifiedMemory bool
}

var _ benchmarks.Benchmark = (*Benchmark)(nil)

func NewBenchmark(driver *driver.Driver) *Benchmark {
	return &Benchmark{
		driver:  driver,
		context: driver.Init(),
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
	for i, v := range b.outData {
		if v != 0 {
			panic(fmt.Sprintf("expected zero output byte at %d, got %d", i, v))
		}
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
		b.hsaco = insts.LoadKernelCodeObjectFromFS(*hsacoPathFlag, *kernelNameFlag)
		return
	}

	elfBytes := extractEmbeddedELF(*fatbinObjectFlag)
	b.hsaco = insts.LoadKernelCodeObjectFromBytes(elfBytes, *kernelNameFlag)
	if b.hsaco == nil {
		panic("failed to load kernel code object")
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
}

func (b *Benchmark) exec() {
	aPtr := b.allocateAndCopy(b.aData)
	bPtr := b.allocateAndCopy(b.bPrepacked)
	biasPtr := b.allocateAndCopy(b.biasData)
	outPtr := b.allocateOutput(uint64(len(b.outData)))
	fmt.Printf(
		"mm_fp16_gfx1151: a=%#x (%dB) b=%#x (%dB) bias=%#x (%dB) out=%#x (%dB)\n",
		aPtr, len(b.aData),
		bPtr, len(b.bPrepacked),
		biasPtr, len(b.biasData),
		outPtr, len(b.outData),
	)

	args := makeKernelArgs(aPtr, bPtr, biasPtr, outPtr)
	gridX := uint32(*nFlag / configBlockN)
	gridY := uint32(*mFlag / configBlockM)

	b.driver.LaunchKernel(
		b.context,
		b.hsaco,
		[3]uint32{gridX, gridY, 1},
		[3]uint16{threadsPerBlockX, 1, 1},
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

func main() {
	flag.Parse()

	if *mFlag%configBlockM != 0 || *nFlag%configBlockN != 0 || *kFlag%32 != 0 {
		fmt.Fprintf(os.Stderr, "M must be a multiple of %d, N of %d, and K of 32\n", configBlockM, configBlockN)
		os.Exit(2)
	}

	r := new(runner.Runner).Init()
	b := NewBenchmark(r.Driver())
	r.AddBenchmark(b)
	r.Run()
}
