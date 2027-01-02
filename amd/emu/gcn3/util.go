package gcn3

import (
	"math"

	"github.com/sarchlab/mgpusim/v5/amd/emu"
)

// Unexported helper aliases for the bit-reinterpretation utilities used by the
// GCN3 per-format ALU emulation code. They delegate to the shared exported
// helpers in the emu package.
func asInt16(bits uint16) int16        { return emu.AsInt16(bits) }
func asInt32(bits uint32) int32        { return emu.AsInt32(bits) }
func asInt64(bits uint64) int64        { return emu.AsInt64(bits) }
func asFloat32(bits uint32) float32    { return emu.AsFloat32(bits) }
func int16ToBits(num int16) uint16     { return emu.Int16ToBits(num) }
func int32ToBits(num int32) uint32     { return emu.Int32ToBits(num) }
func int64ToBits(num int64) uint64     { return emu.Int64ToBits(num) }
func float32ToBits(num float32) uint32 { return emu.Float32ToBits(num) }

func isSignalingNaN32(bits uint32) bool {
	return (bits&0x7f800000) == 0x7f800000 &&
		(bits&0x007fffff) != 0 &&
		(bits&0x00400000) == 0
}

// amdMaxF32 implements AMD WAVE_MODE.IEEE v_max_f32: sNaN quiets, non-NaN wins
// over qNaN, and +0.0 > -0.0.
func amdMaxF32(a, b float32) float32 {
	ab := math.Float32bits(a)
	bb := math.Float32bits(b)
	if isSignalingNaN32(ab) {
		return math.Float32frombits(ab | 0x00400000)
	}
	if isSignalingNaN32(bb) {
		return math.Float32frombits(bb | 0x00400000)
	}
	if math.IsNaN(float64(b)) {
		return a
	}
	if math.IsNaN(float64(a)) {
		return b
	}
	if a > b || (a == 0 && b == 0 && (ab>>31) == 0 && (bb>>31) != 0) {
		return a
	}
	return b
}

// amdMinF32 implements AMD WAVE_MODE.IEEE v_min_f32: sNaN quiets, non-NaN wins
// over qNaN, and -0.0 < +0.0.
func amdMinF32(a, b float32) float32 {
	ab := math.Float32bits(a)
	bb := math.Float32bits(b)
	if isSignalingNaN32(ab) {
		return math.Float32frombits(ab | 0x00400000)
	}
	if isSignalingNaN32(bb) {
		return math.Float32frombits(bb | 0x00400000)
	}
	if math.IsNaN(float64(b)) {
		return a
	}
	if math.IsNaN(float64(a)) {
		return b
	}
	if a < b || (a == 0 && b == 0 && (ab>>31) != 0 && (bb>>31) == 0) {
		return a
	}
	return b
}

func bfloat16ToFloat32(h uint16) float32 {
	return math.Float32frombits(uint32(h) << 16)
}
