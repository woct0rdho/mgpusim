package gcn3

import (
	"encoding/binary"
	"log"
	"math"

	"github.com/sarchlab/mgpusim/v5/amd/emu"
)

const (
	wmmaWave32LaneCount     = 32
	wmmaMatrixSize          = 16
	wmmaPackedHalfPerLane   = 16
	wmmaFloatAccumPerLane   = 8
	wmmaPackedHalfByteSize  = 32
	wmmaFloatAccumByteSize  = 32
	vpkPackedHalfWordStride = 2
)

func (u *ALU) runVOP3P(state emu.InstEmuState) {
	inst := state.Inst()

	switch inst.InstName {
	case "v_pk_add_f16":
		u.runVPKAddF16(state)
	case "v_wmma_f32_16x16x16_f16":
		u.runVWMMAF32_16x16x16F16W32(state)
	default:
		log.Panicf("Opcode %d for VOP3P format is not implemented", inst.Opcode)
	}
}

func (u *ALU) runVPKAddF16(state emu.InstEmuState) {
	inst := state.Inst()
	exec := state.EXEC()

	for lane := 0; lane < 64; lane++ {
		if exec&(1<<uint(lane)) == 0 {
			continue
		}

		src0 := uint32(state.ReadOperand(inst.Src0, lane))
		src1 := uint32(state.ReadOperand(inst.Src1, lane))

		lo := float16ToFloat32(uint16(src0)) + float16ToFloat32(uint16(src1))
		hi := float16ToFloat32(uint16(src0>>16)) + float16ToFloat32(uint16(src1>>16))

		dst := uint32(float32ToFloat16(lo)) |
			(uint32(float32ToFloat16(hi)) << 16)
		state.WriteOperand(inst.Dst, lane, uint64(dst))
	}
}

func (u *ALU) runVWMMAF32_16x16x16F16W32(state emu.InstEmuState) {
	inst := state.Inst()

	if inst.Neg != 0 || inst.Clamp {
		log.Panic("v_wmma_f32_16x16x16_f16 modifiers are not implemented")
	}

	// CK's gfx11 WMMA tests use the same builtin and document the live wave32
	// fragment layout this kernel relies on: A and B are duplicated across the
	// two 16-lane halves, and each lane holds one output column with eight rows
	// interleaved across the half-wave.
	var a [wmmaMatrixSize][wmmaMatrixSize]float32
	var b [wmmaMatrixSize][wmmaMatrixSize]float32
	for lane := 0; lane < wmmaMatrixSize; lane++ {
		aBytes := state.ReadOperandBytes(inst.Src0, lane, wmmaPackedHalfByteSize)
		bBytes := state.ReadOperandBytes(inst.Src1, lane, wmmaPackedHalfByteSize)

		for k := 0; k < wmmaPackedHalfPerLane; k++ {
			offset := k * vpkPackedHalfWordStride
			a[lane][k] = float16ToFloat32(binary.LittleEndian.Uint16(aBytes[offset:]))
			b[lane][k] = float16ToFloat32(binary.LittleEndian.Uint16(bBytes[offset:]))
		}
	}

	var c [wmmaMatrixSize][wmmaMatrixSize]float32
	for lane := 0; lane < wmmaWave32LaneCount; lane++ {
		accumBytes := state.ReadOperandBytes(inst.Src2, lane, wmmaFloatAccumByteSize)
		col := lane % wmmaMatrixSize
		rowParity := lane / wmmaMatrixSize

		for i := 0; i < wmmaFloatAccumPerLane; i++ {
			row := i*2 + rowParity
			c[row][col] = math.Float32frombits(
				binary.LittleEndian.Uint32(accumBytes[i*4:]),
			)
		}
	}

	var d [wmmaMatrixSize][wmmaMatrixSize]float32
	for row := 0; row < wmmaMatrixSize; row++ {
		for col := 0; col < wmmaMatrixSize; col++ {
			acc := c[row][col]
			for k := 0; k < wmmaMatrixSize; k++ {
				acc += a[row][k] * b[col][k]
			}
			d[row][col] = acc
		}
	}

	for lane := 0; lane < wmmaWave32LaneCount; lane++ {
		var out [wmmaFloatAccumByteSize]byte
		col := lane % wmmaMatrixSize
		rowParity := lane / wmmaMatrixSize

		for i := 0; i < wmmaFloatAccumPerLane; i++ {
			row := i*2 + rowParity
			binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(d[row][col]))
		}

		state.WriteOperandBytes(inst.Dst, lane, out[:])
	}
}

func float16ToFloat32(h uint16) float32 {
	sign := uint32(h>>15) & 0x1
	exp := uint32(h>>10) & 0x1f
	frac := uint32(h & 0x03ff)

	var bits uint32
	switch {
	case exp == 0:
		if frac == 0 {
			bits = sign << 31
			break
		}

		exp = 127 - 15 + 1
		for frac&0x0400 == 0 {
			frac <<= 1
			exp--
		}
		frac &= 0x03ff
		bits = (sign << 31) | (exp << 23) | (frac << 13)
	case exp == 0x1f:
		bits = (sign << 31) | 0x7f800000 | (frac << 13)
	default:
		bits = (sign << 31) | ((exp + (127 - 15)) << 23) | (frac << 13)
	}

	return math.Float32frombits(bits)
}

func float32ToFloat16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 31) & 0x1)
	exp := int((bits >> 23) & 0xff)
	frac := bits & 0x7fffff

	var f16exp uint16
	var f16frac uint16

	switch {
	case exp == 0:
		f16exp = 0
		f16frac = 0
	case exp == 0xff:
		f16exp = 31
		if frac != 0 {
			f16frac = 1
		}
	default:
		newExp := exp - 127 + 15
		switch {
		case newExp >= 31:
			f16exp = 31
			f16frac = 0
		case newExp <= 0:
			f16exp = 0
			f16frac = 0
		default:
			f16exp = uint16(newExp)
			f16frac = uint16(frac >> 13)
		}
	}

	return (sign << 15) | (f16exp << 10) | f16frac
}
