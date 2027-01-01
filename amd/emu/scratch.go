package emu

import (
	"log"
	"strconv"

	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

// RequiredScratchBytesPerLane returns the per-lane scratch size needed by the
// decoded kernel stream. It fails closed if scratch inference cannot be
// completed, because a partial scan can silently under-allocate scratch.
func RequiredScratchBytesPerLane(
	decoder Decoder,
	co *insts.KernelCodeObject,
	base uint32,
) uint32 {
	if co == nil || decoder == nil {
		return base
	}

	required := base
	for offset := 0; offset < len(co.Data); {
		inst, err := decoder.Decode(co.Data[offset:])
		if err != nil {
			log.Panicf(
				"cannot infer scratch size for kernel %s at instruction offset 0x%x: %v",
				scratchKernelName(co),
				offset,
				err,
			)
		}
		if inst == nil || inst.ByteSize <= 0 {
			log.Panicf(
				"cannot infer scratch size for kernel %s at instruction offset 0x%x: invalid decoded instruction size %s",
				scratchKernelName(co),
				offset,
				decodedByteSize(inst),
			)
		}

		if inst.FormatType == insts.FLAT && inst.Segment == 1 {
			byteSize, ok := ScratchOpcodeByteSize(int(inst.Opcode))
			if !ok {
				log.Panicf(
					"cannot infer scratch size for kernel %s: unsupported scratch opcode %s (%d) at instruction offset 0x%x",
					scratchKernelName(co),
					inst.InstName,
					inst.Opcode,
					offset,
				)
			}

			end := inst.Offset0 + uint32(byteSize)
			if end > required {
				required = end
			}
		}

		offset += inst.ByteSize
	}

	return required
}

// ScratchOpcodeByteSize returns the number of bytes transferred by a scratch
// FLAT opcode.
func ScratchOpcodeByteSize(opcode int) (int, bool) {
	switch opcode {
	case 20, 26:
		return 4, true
	case 21, 27:
		return 8, true
	case 22, 28:
		return 12, true
	case 23, 29:
		return 16, true
	case 24:
		return 1, true
	case 25:
		return 2, true
	default:
		return 0, false
	}
}

func scratchKernelName(co *insts.KernelCodeObject) string {
	if co == nil || co.Symbol == nil || co.Symbol.Name == "" {
		return "<anonymous>"
	}

	return co.Symbol.Name
}

func decodedByteSize(inst *insts.Inst) string {
	if inst == nil {
		return "<nil>"
	}

	return strconv.Itoa(inst.ByteSize)
}
