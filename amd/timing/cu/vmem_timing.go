package cu

import "github.com/sarchlab/mgpusim/v5/amd/insts"

func vmemMetricName(inst *insts.Inst) string {
	if !isGlobalVMemInst(inst) {
		return "vmem"
	}

	switch {
	case isGlobalLoadB128Inst(inst):
		return "global_load_b128"
	case isGlobalStoreB128Inst(inst):
		return "global_store_b128"
	case isGlobalLoadU16Inst(inst):
		return "global_load_u16"
	default:
		return "vmem"
	}
}

func vmemWaitMetricName(inst *insts.Inst) string {
	metricName := vmemMetricName(inst)
	if metricName == "vmem" {
		return "vmem_wait"
	}

	return "vmem_wait_" + metricName
}

func isGlobalVMemInst(inst *insts.Inst) bool {
	return inst != nil && inst.ExeUnit == insts.ExeUnitVMem &&
		inst.FormatType == insts.FLAT && inst.Segment != 1
}

func isGlobalLoadB128Inst(inst *insts.Inst) bool {
	return isGlobalVMemInst(inst) && inst.InstName == "flat_load_b128"
}

func isGlobalStoreB128Inst(inst *insts.Inst) bool {
	return isGlobalVMemInst(inst) && inst.InstName == "flat_store_b128"
}

func isGlobalLoadU16Inst(inst *insts.Inst) bool {
	return isGlobalVMemInst(inst) && inst.InstName == "flat_load_ushort"
}
