package sample

import (
	"strings"

	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/akita/v5/sim/tasks"
	"github.com/sarchlab/mgpusim/v5/amd/driver"
	"github.com/sarchlab/mgpusim/v5/amd/protocol"
	"github.com/sarchlab/mgpusim/v5/amd/timing/cp"
	"github.com/sarchlab/mgpusim/v5/amd/timing/cu"
)

const (
	launchKernelCommand = "*driver.LaunchKernelCommand"
	launchKernelRequest = "LaunchKernelReq"
)

// Visual traces, memory traces, ISA debug, CPI stack, and -report-all need
// the full task stream. Aggregate counters (-report-inst-count, cache/TLB hit
// rates and latencies, DRAM/RDMA counts, SIMD busy time) only observe specific
// task kinds and never inspect port-buffer transfers, so -kernel-only-tracing
// can keep port-buffer filtering active and admit only the needed task kinds.
func timingTaskSelection() tasks.Selection {
	if !*kernelOnlyTracing || *visTracing || *memTracing || *isaDebug ||
		*reportAll || *reportCPIStackFlag {
		return tasks.Selection{}
	}
	return tasks.Selection{PortBuffer: kernelTimingBuffer, Start: kernelTimingTask}
}

// The per-GPU busy time includes time spent waiting at the CP before admission.
// Dispatch rows, by contrast, begin only when the CP starts handling the launch.
func kernelTimingBuffer(port messaging.Port, msg messaging.Msg, incoming bool) bool {
	if req, launch := msg.Payload.(protocol.LaunchKernelReq); !incoming || !launch || req.InternalCopy {
		return false
	}
	_, processor := port.Owner().(*cp.Comp)
	return processor
}

func kernelTimingTask(owner tasks.Owner, info tasks.StartInfo) bool {
	switch info.Kind {
	case "Driver Command":
		_, driverOwner := owner.(*driver.Comp)
		return driverOwner && info.What == launchKernelCommand
	case "inst":
		if !*instCountReportFlag {
			return false
		}
		_, computeUnit := owner.(*cu.Comp)
		return computeUnit
	case tasks.KindPipeline:
		return *simdBusyTimeTracerFlag && strings.Contains(info.What, ".SIMD")
	case tasks.KindReqIn:
		if *reportWorkgroupPlacement && info.What == "MapWGReq" {
			_, computeUnit := owner.(*cu.Comp)
			return computeUnit
		}
		if (*cacheHitRateReportFlag || *cacheLatencyReportFlag) && reportedCache(owner) {
			return true
		}
		if *tlbHitRateReportFlag && strings.Contains(owner.Name(), "TLB") {
			return true
		}
		if *dramTransactionCountReportFlag && strings.Contains(owner.Name(), "DRAM") {
			return true
		}
		if *rdmaTransactionCountReportFlag && strings.Contains(owner.Name(), "RDMA") {
			return true
		}
		_, processor := owner.(*cp.Comp)
		return processor && isApplicationLaunch(tasks.Task{What: info.What, Detail: info.Detail})
	case tasks.KindIncomingBuffer:
		// kernelTimingBuffer already selected the CP's incoming launches.
		return info.What == launchKernelRequest
	default:
		return false
	}
}

func isApplicationLaunch(task tasks.Task) bool {
	if task.What != launchKernelRequest {
		return false
	}
	if msg, ok := task.Detail.(messaging.Msg); ok {
		if req, ok := msg.Payload.(protocol.LaunchKernelReq); ok {
			return !req.InternalCopy
		}
	}
	return true
}
