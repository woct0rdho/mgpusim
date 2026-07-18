package arch

// RDNA35Config provides the configuration for RDNA3.5 (gfx1151) architecture.
var RDNA35Config = &Config{
	Name:                            "RDNA35",
	Type:                            RDNA35,
	NumVGPRsPerLane:                 256,
	NumSGPRs:                        106,
	WavefrontSize:                   32,
	LDSSize:                         131072, // 128KB per logical timing WGP
	NumCUs:                          40,
	TimingNumCUPerShaderArray:       1,
	TimingNumShaderArrays:           20,
	TimingSIMDCountPerCU:            4,
	TimingWfPoolSize:                16,
	TimingVGPRCountPerSIMD:          49152,
	TimingSGPRCountPerCU:            6784,
	TimingSGPRAllocationGranularity: 8,
	TimingVGPRAllocationGranularity: 24,
	TimingLDSAllocationGranularity:  1024,
	TimingMaxLDSPerWorkGroup:        64 * 1024,
	TimingMaxBarrierWorkGroups:      32,
	TimingSingleWaveWGBypassBarrier: true,
}
