package gcn3

import (
	"encoding/binary"
	"log"
	"math"

	"github.com/sarchlab/mgpusim/v5/amd/emu"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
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
	case "v_fma_mix_f32":
		u.runVFMAMixF32(state)
	case "v_fma_mixlo_f16":
		u.runVFMAMixF16(state, false)
	case "v_fma_mixhi_f16":
		u.runVFMAMixF16(state, true)
	case "v_wmma_f32_16x16x16_f16":
		u.runVWMMAF32_16x16x16W32(state, false)
	case "v_wmma_f32_16x16x16_bf16":
		u.runVWMMAF32_16x16x16W32(state, true)
	default:
		log.Panicf("Opcode %d for VOP3P format is not implemented", inst.Opcode)
	}
}

func (u *ALU) runVPKAddF16(state emu.InstEmuState) {
	inst := state.Inst()

	forEachExecLane(state, func(lane int) {
		src0 := uint32(state.ReadOperand(inst.Src0, lane))
		src1 := uint32(state.ReadOperand(inst.Src1, lane))

		lo := float16ToFloat32(uint16(src0)) + float16ToFloat32(uint16(src1))
		hi := float16ToFloat32(uint16(src0>>16)) + float16ToFloat32(uint16(src1>>16))

		dst := uint32(float32ToFloat16(lo)) |
			(uint32(float32ToFloat16(hi)) << 16)
		state.WriteOperand(inst.Dst, lane, uint64(dst))
	})
}

func (u *ALU) runVFMAMixF32(state emu.InstEmuState) {
	inst := state.Inst()

	forEachExecLane(state, func(lane int) {
		result := mixedFMAResult(state, lane)
		state.WriteOperand(inst.Dst, lane, uint64(math.Float32bits(result)))
	})
}

func (u *ALU) runVFMAMixF16(state emu.InstEmuState, writeHigh bool) {
	inst := state.Inst()

	forEachExecLane(state, func(lane int) {
		result := uint32(float32ToFloat16(mixedFMAResult(state, lane)))
		dst := uint32(state.ReadOperand(inst.Dst, lane))
		if writeHigh {
			dst = (dst & 0x0000ffff) | (result << 16)
		} else {
			dst = (dst & 0xffff0000) | result
		}
		state.WriteOperand(inst.Dst, lane, uint64(dst))
	})
}

func mixedFMAResult(state emu.InstEmuState, lane int) float32 {
	inst := state.Inst()
	src0 := mixedFMAInput(state, inst.Src0, lane, 0)
	src1 := mixedFMAInput(state, inst.Src1, lane, 1)
	src2 := mixedFMAInput(state, inst.Src2, lane, 2)
	result := float32(math.FMA(float64(src0), float64(src1), float64(src2)))

	if inst.Clamp {
		result = max(0, min(1, result))
	}

	return result
}

func mixedFMAInput(
	state emu.InstEmuState,
	operand *insts.Operand,
	lane int,
	srcIndex int,
) float32 {
	inst := state.Inst()
	bits := uint32(state.ReadOperand(operand, lane))

	var value float32
	if inst.OpSelHi&(1<<srcIndex) == 0 {
		value = math.Float32frombits(bits)
	} else {
		half := uint16(bits)
		if inst.OpSel&(1<<srcIndex) != 0 {
			half = uint16(bits >> 16)
		}
		value = float16ToFloat32(half)
	}

	if mixedFMASourceAbs(inst, srcIndex) {
		value = float32(math.Abs(float64(value)))
	}
	if mixedFMASourceNeg(inst, srcIndex) {
		value = -value
	}

	return value
}

func mixedFMASourceAbs(inst *insts.Inst, srcIndex int) bool {
	switch srcIndex {
	case 0:
		return inst.Src0Abs
	case 1:
		return inst.Src1Abs
	case 2:
		return inst.Src2Abs
	default:
		return false
	}
}

func mixedFMASourceNeg(inst *insts.Inst, srcIndex int) bool {
	switch srcIndex {
	case 0:
		return inst.Src0Neg
	case 1:
		return inst.Src1Neg
	case 2:
		return inst.Src2Neg
	default:
		return false
	}
}

func (u *ALU) runVWMMAF32_16x16x16W32(state emu.InstEmuState, isBF16 bool) {
	inst := state.Inst()

	if inst.Neg != 0 || inst.Clamp {
		log.Panicf("%s modifiers are not implemented", inst.InstName)
	}

	// CK's gfx11 WMMA tests use the same builtin and document the live wave32
	// fragment layout this kernel relies on: A and B are duplicated across the
	// two 16-lane halves, and each lane holds one output column with eight rows
	// interleaved across the half-wave.
	decodeHalf := float16ToFloat32
	if isBF16 {
		decodeHalf = bfloat16ToFloat32
	}
	var a [wmmaMatrixSize][wmmaMatrixSize]float32
	var b [wmmaMatrixSize][wmmaMatrixSize]float32
	for lane := 0; lane < wmmaMatrixSize; lane++ {
		aBytes := state.ReadOperandBytes(inst.Src0, lane, wmmaPackedHalfByteSize)
		bBytes := state.ReadOperandBytes(inst.Src1, lane, wmmaPackedHalfByteSize)

		for k := 0; k < wmmaPackedHalfPerLane; k++ {
			offset := k * vpkPackedHalfWordStride
			a[lane][k] = decodeHalf(binary.LittleEndian.Uint16(aBytes[offset:]))
			b[lane][k] = decodeHalf(binary.LittleEndian.Uint16(bBytes[offset:]))
		}
	}

	c := readWMMACMatrix(state, inst.Src2)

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

func readWMMACMatrix(
	state emu.InstEmuState, src2 *insts.Operand,
) [wmmaMatrixSize][wmmaMatrixSize]float32 {
	var c [wmmaMatrixSize][wmmaMatrixSize]float32
	for lane := 0; lane < wmmaWave32LaneCount; lane++ {
		col := lane % wmmaMatrixSize
		rowParity := lane / wmmaMatrixSize
		if src2.OperandType == insts.RegOperand {
			accumBytes := state.ReadOperandBytes(src2, lane, wmmaFloatAccumByteSize)
			for i := 0; i < wmmaFloatAccumPerLane; i++ {
				c[i*2+rowParity][col] = math.Float32frombits(
					binary.LittleEndian.Uint32(accumBytes[i*4:]),
				)
			}
			continue
		}
		scalar := math.Float32frombits(uint32(state.ReadOperand(src2, lane)))
		for i := 0; i < wmmaFloatAccumPerLane; i++ {
			c[i*2+rowParity][col] = scalar
		}
	}
	return c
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
