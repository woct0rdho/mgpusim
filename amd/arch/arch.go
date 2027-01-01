// Package arch provides architecture configurations for AMD GPU architectures.
package arch

// Type represents the GPU architecture type.
type Type int

const (
	// GCN3 represents the GCN3 architecture (gfx803).
	GCN3 Type = iota
	// CDNA3 represents the CDNA3 architecture (gfx942).
	CDNA3
	// CDNA4 represents the gfx950 architecture.
	CDNA4
	// RDNA35 represents the RDNA3.5 architecture (gfx1151).
	RDNA35
)

// IsCDNA reports whether the target uses the shared CDNA execution model.
func (t Type) IsCDNA() bool { return t == CDNA3 || t == CDNA4 }

// CDNA4Config describes the MI355X per-CU LDS and wavefront resources.
var CDNA4Config = &Config{
	Name: "CDNA4", Type: CDNA4, NumVGPRsPerLane: 512,
	NumSGPRs: 106, WavefrontSize: 64, LDSSize: 160 * 1024,
}

// String returns the string representation of the architecture type.
func (t Type) String() string {
	switch t {
	case GCN3:
		return "GCN3"
	case CDNA3:
		return "CDNA3"
	case CDNA4:
		return "CDNA4"
	case RDNA35:
		return "RDNA35"
	default:
		return "Unknown"
	}
}

// Config represents architecture-specific configuration.
type Config struct {
	// Name is the human-readable architecture name.
	Name string

	// Type is the architecture type.
	Type Type

	// NumVGPRsPerLane is the number of VGPRs per work-item.
	NumVGPRsPerLane int

	// NumSGPRs is the number of SGPRs per wavefront.
	NumSGPRs int

	// WavefrontSize is the number of work-items per wavefront.
	WavefrontSize int

	// LDSSize is the size of the Local Data Share in bytes.
	LDSSize int

	// NumCUs is the number of compute units in the modeled GPU profile.
	NumCUs int

	// TimingNumCUPerShaderArray is the number of compute units per shader array.
	TimingNumCUPerShaderArray int

	// TimingNumShaderArrays is the number of shader arrays in the GPU.
	TimingNumShaderArrays int

	// TimingSIMDCountPerCU is the number of SIMD units per CU.
	TimingSIMDCountPerCU int

	// TimingWfPoolSize is the number of wavefront slots per SIMD.
	TimingWfPoolSize int

	// TimingVGPRCountPerSIMD is the vector register-file size per SIMD in lane-dwords.
	TimingVGPRCountPerSIMD int

	// TimingSGPRCountPerCU is the scalar register-file size per CU in 32-bit words.
	TimingSGPRCountPerCU int

	// TimingSGPRAllocationGranularity is the SGPR allocation quantum per wave.
	TimingSGPRAllocationGranularity int

	// TimingVGPRAllocationGranularity is the VGPR allocation quantum per wave.
	TimingVGPRAllocationGranularity int

	// TimingLDSAllocationGranularity is the LDS allocation quantum per work-group.
	TimingLDSAllocationGranularity int

	// TimingMaxLDSPerWorkGroup is the largest LDS allocation allowed for one work-group.
	TimingMaxLDSPerWorkGroup int

	// TimingMaxBarrierWorkGroups is the maximum number of multi-wave work-groups
	// that may reserve a barrier resource in one logical timing CU.
	TimingMaxBarrierWorkGroups int

	// TimingSingleWaveWGBypassBarrier indicates that single-wave work-groups do not
	// consume a barrier resource.
	TimingSingleWaveWGBypassBarrier bool
}

// ConfigForType returns the configuration for a GPU architecture.
func ConfigForType(t Type) *Config {
	switch t {
	case CDNA3:
		return CDNA3Config
	case CDNA4:
		return CDNA4Config
	case RDNA35:
		return RDNA35Config
	default:
		return GCN3Config
	}
}

// TimingWfPoolSizes returns the wavefront-pool capacities for each SIMD in a CU.
func (c *Config) TimingWfPoolSizes() []int {
	return repeatedInts(c.TimingSIMDCountPerCU, c.TimingWfPoolSize)
}

// TimingVRegCounts returns the VGPR capacities for each SIMD in a CU.
func (c *Config) TimingVRegCounts() []int {
	return repeatedInts(c.TimingSIMDCountPerCU, c.TimingVGPRCountPerSIMD)
}

func repeatedInts(count, value int) []int {
	values := make([]int, count)
	for i := range values {
		values[i] = value
	}

	return values
}
