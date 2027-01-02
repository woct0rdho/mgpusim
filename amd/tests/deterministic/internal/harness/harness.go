package harness

import (
	"debug/elf"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/sarchlab/mgpusim/v5/amd/benchmarks"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/kernels"
	gpuruntime "github.com/sarchlab/mgpusim/v5/amd/runtime"
	"github.com/sarchlab/mgpusim/v5/amd/samples/runner"
	"github.com/sarchlab/mgpusim/v5/amd/samples/sample"
)

// SingleGPU carries the common single-GPU session used by the deterministic
// harnesses. It wraps the runtime handles of one GPU and records the output
// copies whose host-side readbacks the experiment verifies after the global
// simulation drain.
type SingleGPU struct {
	Runtime          *gpuruntime.Runtime
	Context          gpuruntime.Context
	Queue            gpuruntime.CommandQueue
	GPU              int
	UseUnifiedMemory bool

	readbacks []d2hReadback
}

type d2hReadback struct {
	destination []byte
	buffer      gpuruntime.HostBuffer
}

// init opens the runtime session for the selected GPU.
func (b *SingleGPU) init(
	rt *gpuruntime.Runtime,
	gpu int,
	unified bool,
) {
	b.Runtime = rt
	b.GPU = gpu
	b.UseUnifiedMemory = unified
	b.Context = rt.Init()
	rt.SelectGPU(b.Context, gpu)
	b.Queue = rt.CreateCommandQueue(b.Context)
}

// LaunchDims describes one kernel launch in workgroups.
type LaunchDims struct {
	Grid      [3]uint32
	Workgroup [3]uint16
}

// NewLaunchDims builds one launch-shape helper.
func NewLaunchDims(
	gridX, gridY, gridZ uint32,
	wgX, wgY, wgZ uint16,
) LaunchDims {
	return LaunchDims{
		Grid:      [3]uint32{gridX, gridY, gridZ},
		Workgroup: [3]uint16{wgX, wgY, wgZ},
	}
}

// GlobalSize expands the launch into the driver global-size shape.
func (d LaunchDims) GlobalSize() [3]uint32 {
	return [3]uint32{
		d.Grid[0] * uint32(d.Workgroup[0]),
		d.Grid[1] * uint32(d.Workgroup[1]),
		d.Grid[2] * uint32(d.Workgroup[2]),
	}
}

// WorkgroupSize returns the workgroup shape for the launch.
func (d LaunchDims) WorkgroupSize() [3]uint16 {
	return d.Workgroup
}

// TryWriteDispatchHiddenArgs populates the common launch metadata that HIP/OpenCL
// kernels expect after the explicit kernel arguments.
func TryWriteDispatchHiddenArgs(args []byte, offset int, dims LaunchDims) bool {
	const (
		hiddenArgBytes       = 24
		hiddenArgEnableDelta = 64
		hiddenArgEnableBytes = 2
	)

	if offset < 0 || offset+hiddenArgBytes > len(args) {
		return false
	}

	enableOffset := offset + hiddenArgEnableDelta
	if enableOffset+hiddenArgEnableBytes > len(args) {
		return false
	}

	binary.LittleEndian.PutUint32(args[offset:offset+4], dims.Grid[0])
	binary.LittleEndian.PutUint32(args[offset+4:offset+8], dims.Grid[1])
	binary.LittleEndian.PutUint32(args[offset+8:offset+12], dims.Grid[2])
	binary.LittleEndian.PutUint16(args[offset+12:offset+14], dims.Workgroup[0])
	binary.LittleEndian.PutUint16(args[offset+14:offset+16], dims.Workgroup[1])
	binary.LittleEndian.PutUint16(args[offset+16:offset+18], dims.Workgroup[2])
	binary.LittleEndian.PutUint16(args[offset+18:offset+20], 0)
	binary.LittleEndian.PutUint16(args[offset+20:offset+22], 0)
	binary.LittleEndian.PutUint16(args[offset+22:offset+24], 0)
	binary.LittleEndian.PutUint16(args[enableOffset:enableOffset+2], 1)
	return true
}

// WriteDispatchHiddenArgs requires the hidden launch metadata to be present.
func WriteDispatchHiddenArgs(args []byte, offset int, dims LaunchDims) {
	if !TryWriteDispatchHiddenArgs(args, offset, dims) {
		panic(fmt.Sprintf(
			"kernarg buffer is too small for hidden launch metadata at offset %d",
			offset,
		))
	}
}

// SelectGPU selects the only supported GPU for deterministic harnesses.
func (b *SingleGPU) SelectGPU(gpus []int) {
	if len(gpus) != 1 {
		panic("deterministic harness requires exactly one GPU")
	}

	b.GPU = gpus[0]
}

// SetUnifiedMemory records unified-memory selection.
func (b *SingleGPU) SetUnifiedMemory() {
	b.UseUnifiedMemory = true
}

// AllocateAndCopy allocates device memory and copies the provided data. The
// CPU buffer stays allocated until the copy completes at the next drain.
func (b *SingleGPU) AllocateAndCopy(data []byte) gpuruntime.Ptr {
	ptr := b.AllocateOutput(uint64(len(data)))
	host := b.Runtime.AllocateHostBuffer(b.Queue, len(data))
	if err := b.Runtime.WriteHost(host, data); err != nil {
		panic(err)
	}
	b.Runtime.EnqueueMemCopyH2D(b.Queue, ptr, host.Address, host.ByteSize)
	return ptr
}

// AllocateOutput allocates device or unified memory for output buffers.
func (b *SingleGPU) AllocateOutput(size uint64) gpuruntime.Ptr {
	if b.UseUnifiedMemory {
		return b.Runtime.AllocateUnifiedMemory(b.Context, size)
	}

	return b.Runtime.AllocateMemory(b.Context, size)
}

// EnqueueCopyD2H schedules a device-to-host copy into destination. The bytes
// arrive after the global drain; RunExperiment reads them back before Verify.
func (b *SingleGPU) EnqueueCopyD2H(destination []byte, source gpuruntime.Ptr) {
	host := b.Runtime.AllocateHostBuffer(b.Queue, len(destination))
	b.Runtime.EnqueueMemCopyD2H(b.Queue, host.Address, source, host.ByteSize)
	b.readbacks = append(b.readbacks, d2hReadback{
		destination: destination,
		buffer:      host,
	})
}

// LaunchKernel enqueues one kernel launch described by raw kernarg bytes.
func (b *SingleGPU) LaunchKernel(
	co *insts.KernelCodeObject,
	grid [3]uint32,
	group [3]uint16,
	args []byte,
) {
	b.Runtime.EnqueueLaunchKernel(b.Queue, co, grid, group, &args)
}

// LaunchKernelWithSelection enqueues one kernel launch restricted to a
// contiguous work-group slice while preserving each work-group's grid ID.
func (b *SingleGPU) LaunchKernelWithSelection(
	co *insts.KernelCodeObject,
	grid [3]uint32,
	group [3]uint16,
	args []byte,
	selection kernels.WGSelection,
) {
	b.Runtime.EnqueueLaunchKernelWithSelection(b.Queue, co, grid, group, &args, selection)
}

// completeReadbacks copies the finished D2H transfers into their destinations.
func (b *SingleGPU) completeReadbacks() error {
	for _, readback := range b.readbacks {
		data := make([]byte, len(readback.destination))
		if err := b.Runtime.ReadHost(readback.buffer, data); err != nil {
			return err
		}
		copy(readback.destination, data)
	}
	b.readbacks = nil

	return nil
}

// Experiment is one deterministic run: Submit enqueues work in the first
// host phase, and after the global drain Verify reads back and checks it.
type Experiment struct {
	benchmarks.Progress
	benchmarks.Checkpoint[benchmarks.Progress]

	rt      *gpuruntime.Runtime
	gpu     int
	session *SingleGPU
	submit  func(*SingleGPU) error
	verify  func(*SingleGPU) error
}

// SelectGPU records the single GPU the experiment runs on.
func (e *Experiment) SelectGPU(gpus []int) {
	if len(gpus) != 1 {
		panic("deterministic harness requires exactly one GPU")
	}

	e.gpu = gpus[0]
}

// SetUnifiedMemory selects unified-memory allocation for the experiment.
func (e *Experiment) SetUnifiedMemory() {}

// Step advances the experiment through submission and verification.
func (e *Experiment) Step() error {
	if err := e.Prepare(); err != nil {
		return err
	}

	if e.Phase == 0 {
		e.session = &SingleGPU{}
		e.session.init(e.rt, e.gpu, false)
		if err := e.submit(e.session); err != nil {
			return err
		}
		e.Phase = 1
		return nil
	}

	if e.verify != nil {
		if err := e.session.completeReadbacks(); err != nil {
			return err
		}
		if err := e.verify(e.session); err != nil {
			return err
		}
	}
	e.Ended = true
	return nil
}

func (e *Experiment) SaveCheckpoint(w io.Writer) error {
	return e.Checkpoint.SaveCheckpoint(w)
}

func (e *Experiment) LoadCheckpoint(r io.Reader) error {
	return e.Checkpoint.LoadCheckpoint(r)
}

// RunExperiment builds the tracing platform chosen by the command-line flags,
// runs submit and verify around one global drain, and stops the simulation.
func RunExperiment(
	submit func(*SingleGPU) error,
	verify func(*SingleGPU) error,
) {
	config := sample.ParseConfig()
	simulation, rt, finish := config.Build()
	defer finish()

	experiment := &Experiment{rt: rt, gpu: 1, submit: submit, verify: verify}
	experiment.Checkpoint = benchmarks.NewCheckpoint(
		&experiment.Progress, func() error { return nil })
	config.Configure(experiment)

	run := runner.New(simulation, rt)
	run.AddBenchmark(experiment)

	if err := simulation.Initialize(); err != nil {
		panic(err)
	}
	if err := run.Run(); err != nil {
		panic(err)
	}
}

// KernelSelection identifies one resolved kernel specialization.
type KernelSelection[T any] struct {
	Name   string
	Config T
}

// ResolveKernelSelection resolves a config either from -kernel-config or from
// the kernel symbol itself.
func ResolveKernelSelection[T any](
	kernelConfigRaw string,
	kernelName string,
	parseCSV func(string) (T, error),
	parseSymbol func(string) (T, error),
	validate func(T) error,
	kernelSymbol func(T) string,
) (KernelSelection[T], error) {
	if kernelConfigRaw != "" {
		config, err := parseCSV(kernelConfigRaw)
		if err != nil {
			return KernelSelection[T]{}, err
		}
		if err := validate(config); err != nil {
			return KernelSelection[T]{}, err
		}

		return KernelSelection[T]{
			Name:   kernelSymbol(config),
			Config: config,
		}, nil
	}

	config, err := parseSymbol(kernelName)
	if err != nil {
		return KernelSelection[T]{}, err
	}
	if err := validate(config); err != nil {
		return KernelSelection[T]{}, err
	}

	return KernelSelection[T]{
		Name:   kernelName,
		Config: config,
	}, nil
}

// ParseIntFields parses the leading integer fields of a comma-separated config.
func ParseIntFields(
	raw string,
	intFieldCount int,
	totalFieldCount int,
) ([]int, []string, error) {
	parts := strings.Split(raw, ",")
	if len(parts) != totalFieldCount {
		return nil, nil, fmt.Errorf(
			"invalid -kernel-config %q: want %d comma-separated fields",
			raw,
			totalFieldCount,
		)
	}

	ints := make([]int, intFieldCount)
	for i := range ints {
		value, err := strconv.Atoi(strings.TrimSpace(parts[i]))
		if err != nil {
			return nil, nil, fmt.Errorf(
				"invalid -kernel-config %q: field %d is not an integer: %w",
				raw,
				i,
				err,
			)
		}
		ints[i] = value
	}

	return ints, parts[intFieldCount:], nil
}

// ParseBool parses one config boolean field.
func ParseBool(raw string) (bool, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "0", "false":
		return false, nil
	case "1", "true":
		return true, nil
	default:
		return false, fmt.Errorf(
			"boolean field %q must be one of 0, 1, false, true",
			raw,
		)
	}
}

// ValidateLaunchDimensions checks the common launch-shape constraints for one
// resolved kernel configuration.
func ValidateLaunchDimensions(
	config fmt.Stringer,
	threadsPerBlock uint16,
	blockM int64,
	blockN int64,
	chunkK int64,
	m int64,
	n int64,
	k int64,
) error {
	if threadsPerBlock > 1024 {
		return fmt.Errorf("kernel config %s exceeds 1024 threads per block", config)
	}

	if m%blockM != 0 || n%blockN != 0 || k%chunkK != 0 {
		return fmt.Errorf(
			"M must be a multiple of %d, N of %d, and K of %d for kernel config %s",
			blockM,
			blockN,
			chunkK,
			config,
		)
	}

	return nil
}

// LoadKernelCodeObject loads a kernel code object from either an extracted
// HSACO file or a host object with an embedded HIP fatbin.
func LoadKernelCodeObject(
	hsacoPath string,
	fatbinObject string,
	kernelName string,
	kernargSize uint64,
) *insts.KernelCodeObject {
	var hsaco *insts.KernelCodeObject
	if hsacoPath != "" {
		hsaco = insts.LoadKernelCodeObjectFromFS(hsacoPath, kernelName)
	} else {
		elfBytes := ExtractEmbeddedELF(fatbinObject)
		hsaco = insts.LoadKernelCodeObjectFromBytes(elfBytes, kernelName)
	}

	if hsaco == nil {
		panic(fmt.Sprintf("failed to load kernel code object %q", kernelName))
	}

	if kernargSize > 0 && hsaco.KernargSegmentByteSize != kernargSize {
		panic(fmt.Sprintf(
			"unexpected kernarg size: got %d want %d",
			hsaco.KernargSegmentByteSize,
			kernargSize,
		))
	}

	return hsaco
}

// ExtractEmbeddedELF pulls the embedded HSACO ELF out of a HIP host object.
func ExtractEmbeddedELF(filePath string) []byte {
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

// DefaultFeatherPath resolves a path under the local Feather workspace.
func DefaultFeatherPath(relativePath string) string {
	homeDir, err := os.UserHomeDir()
	if err != nil {
		panic(err)
	}

	return filepath.Join(homeDir, "feather-ops", relativePath)
}

// FindFeatherObject locates a built Feather host object by file name in the
// current workspace, preferring the cpp_benchmarks build tree.
func FindFeatherObject(fileName string) string {
	homeDir, err := os.UserHomeDir()
	if err != nil {
		panic(err)
	}

	roots := []string{
		filepath.Join(homeDir, "feather-ops", "cpp_benchmarks", "build"),
		filepath.Join(homeDir, "feather-ops", "build"),
		filepath.Join(homeDir, "ComfyUI-FeatherOps"),
	}
	for _, root := range roots {
		if _, err := os.Stat(root); err != nil {
			continue
		}
		var found string
		_ = filepath.WalkDir(root, func(path string, entry os.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if entry.IsDir() || entry.Name() != fileName {
				return nil
			}
			found = path
			return filepath.SkipAll
		})
		if found != "" {
			return found
		}
	}

	panic(fmt.Sprintf("Feather build object %q not found; build the Feather benchmarks first", fileName))
}
