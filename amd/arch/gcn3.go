package arch

// GCN3Config provides the configuration for GCN3 (gfx803) architecture.
var GCN3Config = &Config{
	Name:                            "GCN3",
	Type:                            GCN3,
	NumVGPRsPerLane:                 256,
	NumSGPRs:                        102,
	WavefrontSize:                   64,
	LDSSize:                         65536, // 64KB
	NumCUs:                          64,
	TimingNumCUPerShaderArray:       4,
	TimingNumShaderArrays:           16,
	TimingSIMDCountPerCU:            4,
	TimingWfPoolSize:                10,
	TimingVGPRCountPerSIMD:          16384,
	TimingSGPRCountPerCU:            3200,
	TimingSGPRAllocationGranularity: 16,
	TimingVGPRAllocationGranularity: 4,
	TimingLDSAllocationGranularity:  256,
}
