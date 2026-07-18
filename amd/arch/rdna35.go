package arch

// RDNA35Config provides the configuration for RDNA3.5 (gfx1151) architecture.
var RDNA35Config = &Config{
	Name:                      "RDNA35",
	Type:                      RDNA35,
	NumVGPRsPerLane:           256,
	NumSGPRs:                  106,
	WavefrontSize:             32,
	LDSSize:                   65536, // 64KB per CU
	NumCUs:                    40,
	TimingNumCUPerShaderArray: 2,
	TimingNumShaderArrays:     20,
	TimingSIMDCountPerCU:      2,
	TimingWfPoolSize:          16,
	TimingVGPRCountPerSIMD:    49152,
	TimingSGPRCountPerCU:      3392,
}
