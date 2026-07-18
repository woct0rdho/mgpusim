package cu

import "github.com/sarchlab/mgpusim/v5/amd/insts"

const (
	vmemCacheLineBytes                 = 64
	defaultVMemUnderutilizationPenalty = 4
	globalLoadB128Penalty              = 2
	globalStoreB128Penalty             = 2
	globalLoadU16Penalty               = 1
	genericGlobalVMemPenalty           = 1
)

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

func computeVMemTransactionPenalty(
	txn VectorMemAccessInfo,
	configuredMaxPenalty int,
) int {
	var rawInst *insts.Inst
	if txn.Inst != nil {
		rawInst = txn.Inst.Inst
	}

	basePenalty := vmemBasePenalty(rawInst)
	usefulBytes := min(vmemCacheLineBytes, vmemUsefulByteCount(txn))
	if usefulBytes >= vmemCacheLineBytes {
		return basePenalty
	}

	maxPenalty := configuredMaxPenalty
	if maxPenalty <= 0 {
		maxPenalty = defaultVMemUnderutilizationPenalty
	}

	wastedFraction := float64(vmemCacheLineBytes-usefulBytes) /
		float64(vmemCacheLineBytes)

	return basePenalty + int(wastedFraction*float64(maxPenalty))
}

func vmemBasePenalty(inst *insts.Inst) int {
	switch {
	case isGlobalLoadB128Inst(inst):
		return globalLoadB128Penalty
	case isGlobalStoreB128Inst(inst):
		return globalStoreB128Penalty
	case isGlobalLoadU16Inst(inst):
		return globalLoadU16Penalty
	case isGlobalVMemInst(inst):
		return genericGlobalVMemPenalty
	default:
		return 0
	}
}

func vmemUsefulByteCount(txn VectorMemAccessInfo) int {
	if txn.Read != nil {
		usefulBytes := 0
		for _, laneInfo := range txn.laneInfo {
			usefulBytes += laneInfo.byteSize
		}
		return usefulBytes
	}

	if txn.Write != nil {
		dirtyBytes := 0
		for _, dirty := range txn.Write.DirtyMask {
			if dirty {
				dirtyBytes++
			}
		}
		return dirtyBytes
	}

	return 0
}

func isGlobalVMemInst(inst *insts.Inst) bool {
	return inst != nil && inst.ExeUnit == insts.ExeUnitVMem &&
		inst.FormatType == insts.FLAT && inst.Segment != 1
}

func isGlobalLoadB128Inst(inst *insts.Inst) bool {
	return isGlobalVMemInst(inst) &&
		(inst.InstName == "flat_load_b128" || inst.Opcode == 23)
}

func isGlobalStoreB128Inst(inst *insts.Inst) bool {
	return isGlobalVMemInst(inst) &&
		(inst.InstName == "flat_store_b128" || inst.Opcode == 29)
}

func isGlobalLoadU16Inst(inst *insts.Inst) bool {
	return isGlobalVMemInst(inst) &&
		(inst.InstName == "flat_load_ushort" || inst.Opcode == 18)
}

func vmemLaneByteSize(inst *insts.Inst) int {
	if inst == nil {
		return 4
	}

	switch inst.Opcode {
	case 16, 17:
		return 1
	case 18, 19:
		return 2
	default:
		return 4
	}
}
