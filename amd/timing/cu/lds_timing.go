package cu

import (
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

type ldsAccess struct {
	addr     uint32
	byteSize int
}

func ldsExecLatency(
	timingSpec LDSTimingSpec,
	wf *wavefront.Wavefront,
) int {
	if wf == nil || wf.Inst() == nil {
		return 1
	}

	maxBankAccesses := ldsMaxBankAccesses(timingSpec, wf)
	if maxBankAccesses < 1 {
		return 1
	}

	return min(timingSpec.MaxLatency, maxBankAccesses)
}

func ldsMaxBankAccesses(
	timingSpec LDSTimingSpec,
	wf *wavefront.Wavefront,
) int {
	if wf == nil || wf.Inst() == nil || wf.Inst().Addr == nil || wf.RegAccessor == nil {
		return 0
	}

	laneCount := wf.LaneCount()
	if laneCount <= 0 {
		laneCount = 64
	}

	exec := wf.EXEC()
	bankAccesses := make([]int, timingSpec.BankCount)
	for lane := 0; lane < laneCount; lane++ {
		if exec&(uint64(1)<<lane) == 0 {
			continue
		}

		for _, access := range ldsLaneAccesses(wf, lane) {
			ldsRecordBankAccesses(timingSpec, bankAccesses, access)
		}
	}

	maxBankAccesses := 0
	for _, accessCount := range bankAccesses {
		maxBankAccesses = max(maxBankAccesses, accessCount)
	}

	return maxBankAccesses
}

func ldsLaneAccesses(wf *wavefront.Wavefront, lane int) []ldsAccess {
	inst := wf.Inst()
	if inst == nil || inst.Addr == nil {
		return nil
	}

	baseAddr := uint32(wf.ReadOperand(inst.Addr, lane))
	instName := inst.InstName

	switch instName {
	case "ds_write2_b32", "ds_read2_b32":
		return []ldsAccess{
			{addr: baseAddr + inst.Offset0*4, byteSize: 4},
			{addr: baseAddr + inst.Offset1*4, byteSize: 4},
		}
	case "ds_write2_b64", "ds_read2_b64":
		return []ldsAccess{
			{addr: baseAddr + inst.Offset0*8, byteSize: 8},
			{addr: baseAddr + inst.Offset1*8, byteSize: 8},
		}
	case "ds_permute_b32", "ds_bpermute_b32":
		return []ldsAccess{{addr: baseAddr, byteSize: 4}}
	default:
		byteSize := ldsSingleAccessByteSize(inst)
		return []ldsAccess{{addr: baseAddr + inst.Offset0, byteSize: byteSize}}
	}
}

func ldsRecordBankAccesses(
	timingSpec LDSTimingSpec,
	bankAccesses []int,
	access ldsAccess,
) {
	if access.byteSize <= 0 {
		return
	}

	wordBytes := uint32(timingSpec.BankWordBytes)
	bankCount := uint32(timingSpec.BankCount)
	for offset := 0; offset < access.byteSize; offset += timingSpec.BankWordBytes {
		bank := int((access.addr + uint32(offset)) / wordBytes % bankCount)
		bankAccesses[bank]++
	}
}

func ldsSingleAccessByteSize(inst *insts.Inst) int {
	if inst == nil {
		return 4
	}

	if inst.DSTWidth > 0 {
		return max(1, inst.DSTWidth/8)
	}

	if inst.SRC0Width > 0 {
		return max(1, inst.SRC0Width/8)
	}

	switch inst.InstName {
	case "ds_write_b8":
		return 1
	case "ds_store_b16", "ds_store_b16_d16_hi":
		return 2
	case "ds_write_b64", "ds_read_b64":
		return 8
	case "ds_store_b128", "ds_load_b128":
		return 16
	default:
		return 4
	}
}
