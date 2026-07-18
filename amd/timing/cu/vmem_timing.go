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

func computeVMemTransactionPenalty(
	timingSpec VectorMemoryTimingSpec,
	cacheLineBytes int,
	txn VectorMemAccessInfo,
) int {
	if !txn.ApplyPenalty {
		return 0
	}

	basePenalty := vmemBasePenalty(timingSpec, txn)
	usefulBytes := min(cacheLineBytes, vmemUsefulByteCount(txn))
	if usefulBytes >= cacheLineBytes {
		return basePenalty
	}

	wastedFraction := float64(cacheLineBytes-usefulBytes) /
		float64(cacheLineBytes)

	return basePenalty +
		int(wastedFraction*float64(timingSpec.UnderutilizationPenalty))
}

func vmemBasePenalty(
	timingSpec VectorMemoryTimingSpec,
	txn VectorMemAccessInfo,
) int {
	var inst *insts.Inst
	if txn.Inst != nil {
		inst = txn.Inst.Inst
	}

	switch {
	case isGlobalLoadB128Inst(inst):
		return timingSpec.GlobalLoadB128Penalty
	case isGlobalStoreB128Inst(inst):
		return timingSpec.GlobalStoreB128Penalty
	case isGlobalLoadU16Inst(inst):
		return timingSpec.GlobalLoadU16Penalty
	case isGlobalVMemInst(inst):
		return timingSpec.GenericGlobalPenalty
	default:
		return 0
	}
}

func vmemResultReadyLatency(
	timingSpec VectorMemoryTimingSpec,
	inst *insts.Inst,
) int {
	if isGlobalLoadB128Inst(inst) {
		return timingSpec.GlobalLoadB128ResultLatency
	}

	return 0
}

func vmemCompletionLatency(
	timingSpec VectorMemoryTimingSpec,
	inst *insts.Inst,
) int {
	if isGlobalLoadB128Inst(inst) {
		return timingSpec.GlobalLoadB128CompletionDelay
	}

	return 0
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
	return isGlobalVMemInst(inst) && inst.InstName == "flat_load_b128"
}

func isGlobalStoreB128Inst(inst *insts.Inst) bool {
	return isGlobalVMemInst(inst) && inst.InstName == "flat_store_b128"
}

func isGlobalLoadU16Inst(inst *insts.Inst) bool {
	return isGlobalVMemInst(inst) && inst.InstName == "flat_load_ushort"
}

func vmemLaneByteSize(inst *insts.Inst) int {
	if inst == nil {
		return 4
	}

	switch inst.InstName {
	case "flat_load_ubyte", "flat_load_sbyte", "flat_store_byte":
		return 1
	case "flat_load_ushort", "flat_load_sshort", "flat_store_short":
		return 2
	default:
		return 4
	}
}
