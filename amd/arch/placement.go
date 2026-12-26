package arch

// WavePlacement is the architectural placement of one wave. The hardware ID
// registers report these fields; functional and timing models fill the ones
// they know and leave the rest zero.
type WavePlacement struct {
	WaveID         uint32
	SIMDID         uint32
	WGPID          uint32
	ShaderArrayID  uint32
	ShaderEngineID uint32
}

// HWID1 encodes the fields reported in HW_ID1.
func (p WavePlacement) HWID1() uint32 {
	return (p.WaveID & 0x1f) |
		((p.SIMDID & 0x3) << 8) |
		((p.WGPID & 0xf) << 10) |
		((p.ShaderArrayID & 0x1) << 16) |
		((p.ShaderEngineID & 0x7) << 18)
}

// HWID2 reports queue and pipeline identity, which the current models do not
// synthesize.
func (p WavePlacement) HWID2() uint32 { return 0 }

// WaveSIMDForIndex maps a wave's index in a workgroup to a SIMD through the
// architecture's allocation order. It returns index when the order is not
// architecture-specific.
func WaveSIMDForIndex(archType Type, waveIndex, simdCount int) int {
	if archType == RDNA35 && simdCount == 4 {
		return [...]int{0, 2, 1, 3}[waveIndex%4]
	}

	if simdCount <= 0 {
		return 0
	}

	return waveIndex % simdCount
}

// WaveSIMDAndSlotForIndex maps a wave's index in a workgroup to its SIMD and
// per-SIMD wave slot. On RDNA 3.5 CU mode the workgroup occupies one CU half:
// two SIMDs (0/2 or 1/3) with four wave slots each, rather than four SIMDs
// with two slots each.
func WaveSIMDAndSlotForIndex(
	archType Type, waveIndex, simdCount int, cuMode bool,
) (simd, slot int) {
	if archType == RDNA35 && cuMode && simdCount == 4 {
		return [...]int{0, 2}[waveIndex%2], waveIndex / 2
	}
	if simdCount <= 0 {
		return 0, 0
	}
	return WaveSIMDForIndex(archType, waveIndex, simdCount),
		waveIndex / simdCount
}
