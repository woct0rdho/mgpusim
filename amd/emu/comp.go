package emu

import (
	"math"

	"github.com/sarchlab/akita/v5/messaging"
	"github.com/sarchlab/akita/v5/modeling"
	"github.com/sarchlab/akita/v5/timing"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
)

// DispatchPortName is the name of the port that connects the emulation
// ComputeUnit with the dispatcher and the command processor.
const DispatchPortName = "ToDispatcher"

// Spec is the immutable configuration of an emulation ComputeUnit.
type Spec struct {
	Freq timing.Freq `json:"freq"`
}

// State is the pure, serializable runtime state of an emulation ComputeUnit.
//
// The complex emulation structures (queued work-groups, wavefront objects,
// the decoded-instruction cache) cannot be expressed as pure state and live
// on the processor instead.
type State struct {
	// NextEmulationAt is the time at which the queued work-groups will be
	// emulated. Work-groups that arrive before this time are batched into
	// the same emulation pass.
	NextEmulationAt timing.VTimeInPicoSec

	// FinishedMapWGReqIDs accumulates the IDs of the MapWGReqs whose
	// work-groups have completed but have not been acknowledged with a
	// WGCompletionMsg yet.
	FinishedMapWGReqIDs []uint64

	// CompletionDst is the port to send the WGCompletionMsg to.
	CompletionDst messaging.RemotePort
}

// Resources holds the shared references that an emulation ComputeUnit needs.
type Resources struct {
	Decoder         Decoder
	ALU             ALU
	StorageAccessor StorageAccessor
}

// Comp is the emulation ComputeUnit. It omits the pipeline design but can
// still functionally execute GCN3/CDNA3 instructions. It is reactive: it
// wakes up when a protocol.MapWGReq arrives on the "ToDispatcher" port,
// emulates the work-group, and responds with a protocol.WGCompletionMsg.
type Comp = modeling.EventDrivenComponent[Spec, State, Resources]

// DispatcherView adapts an emulation ComputeUnit to the interface that the
// command processor's resource pool expects from a dispatchable CU. The
// emulation CU has no resource limits.
type DispatcherView struct {
	CU *Comp
}

// DispatchingPort returns the port that the dispatcher can use to dispatch
// work-groups to the CU.
func (v DispatcherView) DispatchingPort() messaging.RemotePort {
	return v.CU.GetPortByName(DispatchPortName).AsRemote()
}

// ControlPort returns the port that can receive controlling messages from
// the Command Processor.
func (v DispatcherView) ControlPort() messaging.RemotePort {
	return v.CU.GetPortByName(DispatchPortName).AsRemote()
}

// WfPoolSizes returns an array of the numbers of wavefronts that each SIMD
// unit can execute.
func (v DispatcherView) WfPoolSizes() []int {
	return []int{math.MaxInt32}
}

// VRegCounts returns an array of the numbers of vector registers in each
// SIMD unit.
func (v DispatcherView) VRegCounts() []int {
	return []int{-1}
}

// WavefrontSize returns the number of lanes in an emulated wavefront.
func (v DispatcherView) WavefrontSize() int {
	return 64
}

// SRegCount returns the number of scalar registers in the Compute Unit.
func (v DispatcherView) SRegCount() int {
	return -1
}

// LDSBytes returns the number of bytes in the LDS of the CU.
func (v DispatcherView) LDSBytes() int {
	return -1
}

// SGPRAllocationGranularity returns the SGPR allocation quantum per wave.
func (v DispatcherView) SGPRAllocationGranularity() int {
	return 0
}

// VGPRAllocationGranularity returns the VGPR allocation quantum per wave.
func (v DispatcherView) VGPRAllocationGranularity() int {
	return 0
}

// LDSAllocationGranularity returns the LDS allocation quantum per work-group.
func (v DispatcherView) LDSAllocationGranularity() int {
	return 0
}

// MaxLDSPerWorkGroup returns the maximum LDS allocation per work-group.
func (v DispatcherView) MaxLDSPerWorkGroup() int {
	return 0
}

// MaxBarrierWorkGroups returns the number of work-groups that may reserve a barrier resource.
func (v DispatcherView) MaxBarrierWorkGroups() int {
	return 0
}

// SingleWaveWGBypassBarrier reports whether single-wave work-groups bypass the barrier limit.
func (v DispatcherView) SingleWaveWGBypassBarrier() bool {
	return false
}

// ArchitectureType returns the default emulation architecture identifier.
func (v DispatcherView) ArchitectureType() arch.Type {
	return arch.GCN3
}
