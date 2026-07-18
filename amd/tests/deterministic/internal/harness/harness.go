package harness

import (
	"debug/elf"
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/sarchlab/mgpusim/v5/amd/driver"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

// SingleGPU carries the common single-GPU benchmark setup used by the
// deterministic harnesses.
type SingleGPU struct {
	Driver           *driver.Driver
	Context          *driver.Context
	GPU              int
	UseUnifiedMemory bool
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

// NewSingleGPU initializes the common deterministic benchmark state.
func NewSingleGPU(driver *driver.Driver) SingleGPU {
	return SingleGPU{
		Driver:  driver,
		Context: driver.Init(),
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

// AllocateAndCopy allocates device memory and copies the provided data.
func (b *SingleGPU) AllocateAndCopy(data []byte) driver.Ptr {
	ptr := b.AllocateOutput(uint64(len(data)))
	b.Driver.MemCopyH2D(b.Context, ptr, data)
	return ptr
}

// AllocateOutput allocates device or unified memory for output buffers.
func (b *SingleGPU) AllocateOutput(size uint64) driver.Ptr {
	if b.UseUnifiedMemory {
		return b.Driver.AllocateUnifiedMemory(b.Context, size)
	}

	return b.Driver.AllocateMemory(b.Context, size)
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

	return filepath.Join(homeDir, "ComfyUI-FeatherOps", relativePath)
}
