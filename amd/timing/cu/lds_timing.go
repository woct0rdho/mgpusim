package cu

import (
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

const (
	rdna35LDSBankCount     = 64
	rdna35LDSBankWordBytes = 4
	rdna35LDSMaxLatency    = 64
)

type ldsAccess struct {
	addr     uint32
	byteSize int
}

var ldsTimingInstNames = map[insts.Opcode]string{
	13:  "ds_write_b32",
	14:  "ds_write2_b32",
	30:  "ds_write_b8",
	31:  "ds_store_b16",
	54:  "ds_read_b32",
	55:  "ds_read2_b32",
	66:  "ds_store_b16_d16_hi",
	77:  "ds_write_b64",
	78:  "ds_write2_b64",
	118: "ds_read_b64",
	119: "ds_read2_b64",
	190: "ds_store_b128",
	254: "ds_load_b128",
}

func ldsExecLatency(wf *wavefront.Wavefront) int {
	if wf == nil || wf.Inst() == nil {
		return 1
	}

	maxBankAccesses := ldsMaxBankAccesses(wf)
	if maxBankAccesses < 1 {
		return 1
	}

	return min(rdna35LDSMaxLatency, maxBankAccesses)
}

func ldsMaxBankAccesses(wf *wavefront.Wavefront) int {
	if wf == nil || wf.Inst() == nil || wf.Inst().Addr == nil || wf.RegAccessor == nil {
		return 0
	}

	laneCount := wf.LaneCount()
	if laneCount <= 0 {
		laneCount = 64
	}

	exec := wf.EXEC()
	bankAccesses := make([]int, rdna35LDSBankCount)
	for lane := 0; lane < laneCount; lane++ {
		if exec&(uint64(1)<<lane) == 0 {
			continue
		}

		for _, access := range ldsLaneAccesses(wf, lane) {
			ldsRecordBankAccesses(bankAccesses, access)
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
	instName := ldsTimingInstName(inst)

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

func ldsRecordBankAccesses(bankAccesses []int, access ldsAccess) {
	if access.byteSize <= 0 {
		return
	}

	for offset := 0; offset < access.byteSize; offset += rdna35LDSBankWordBytes {
		bank := int((access.addr + uint32(offset)) / rdna35LDSBankWordBytes % rdna35LDSBankCount)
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

	switch ldsTimingInstName(inst) {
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

func ldsTimingInstName(inst *insts.Inst) string {
	if inst == nil {
		return ""
	}

	if inst.InstName != "" {
		return inst.InstName
	}

	return ldsTimingInstNames[inst.Opcode]
}
