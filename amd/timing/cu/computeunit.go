package cu

import (
	"log"
	"reflect"
	"slices"

	"github.com/sarchlab/akita/v5/mem/memprotocol"
	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/akita/v5/sim/tasks"
	"github.com/sarchlab/akita/v5/sim/timing"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/emu"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/kernels"
	"github.com/sarchlab/mgpusim/v5/amd/protocol"
	"github.com/sarchlab/mgpusim/v5/amd/timing/scalaratomic"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

// A ComputeUnit provides a detailed and accurate simulation of a GCN3
// ComputeUnit. It is the (single) middleware of the timing compute-unit
// component: its Tick method completes sampled waves, advances the pipeline,
// and drains completed groups.
//
// Mutable execution values belong to comp.State; the middleware holds only
// behavior, fixed dependencies, and a pure immutable instruction-description cache.
type ComputeUnit struct {
	comp  *Comp
	names taskNames

	WfDispatcher WfDispatcher
	Decoder      emu.Decoder
	decoded      map[decodeKey]*insts.Inst
	WfPools      []*WavefrontPool

	// Immutable identity views, never pointers into State. Each slot keeps
	// only its last view, checked against the current occupant on lookup.
	waveViews  []*Wavefront
	groupViews []*WorkGroup

	InFlightVectorMemAccessLimit int

	Scheduler        Scheduler
	BranchUnit       SubComponent
	BranchUnits      []SubComponent
	VectorMemDecoder SubComponent
	VectorMemUnit    SubComponent
	ScalarDecoder    SubComponent
	VectorDecoder    SubComponent
	LDSDecoder       SubComponent
	ScalarUnit       SubComponent
	ScalarUnits      []SubComponent
	SIMDUnit         []SubComponent
	LDSUnit          SubComponent
	SRegFile         RegisterFile
	VRegFile         []RegisterFile

	// Optional calibration diagnostics, sampled every tick.
	WavefrontStateTracker      *WavefrontStateTracker
	FrontendStateTracker       *FrontendStateTracker
	SchedulerPopulationTracker *SchedulerPopulationTracker

	// Port instances, resolved lazily from the component (ports are assigned
	// externally after Build). Tests may set these fields directly.
	ToACE     messaging.Port
	ToInstMem messaging.Port
	// ToInstPrefetch sends instruction prefetches.
	ToInstPrefetch messaging.Port
	ToScalarMem    messaging.Port
	ToVectorMem    messaging.Port
	ToVectorMem1   messaging.Port
}

// Comp returns the component this middleware belongs to.
func (cu *ComputeUnit) Comp() *Comp {
	return cu.comp
}

func (cu *ComputeUnit) acePort() messaging.Port {
	if cu.ToACE == nil {
		cu.ToACE = cu.comp.Ports.Top
	}

	return cu.ToACE
}

func (cu *ComputeUnit) branchUnitForWave(wf *Wavefront) SubComponent {
	if len(cu.BranchUnits) == 0 {
		return cu.BranchUnit
	}
	simd := wf.execution().SIMDID
	if simd < 0 || simd >= len(cu.BranchUnits) {
		return cu.BranchUnits[0]
	}
	return cu.BranchUnits[simd]
}

func (cu *ComputeUnit) instMemPort() messaging.Port {
	if cu.ToInstMem == nil {
		cu.ToInstMem = cu.comp.Ports.InstMem
	}

	return cu.ToInstMem
}

func (cu *ComputeUnit) instPrefetchPort() messaging.Port {
	if cu.ToInstPrefetch == nil {
		cu.ToInstPrefetch = cu.comp.Ports.InstPrefetch[0]
	}

	return cu.ToInstPrefetch
}

func (cu *ComputeUnit) scalarMemPort() messaging.Port {
	if cu.ToScalarMem == nil {
		cu.ToScalarMem = cu.comp.Ports.ScalarMem
	}

	return cu.ToScalarMem
}

func (cu *ComputeUnit) vectorMemPort(partition int) messaging.Port {
	if partition <= 0 {
		if cu.ToVectorMem == nil {
			if cu.comp.Spec.Texture.enabled() {
				cu.ToVectorMem = cu.comp.Ports.VectorBatch[0]
			} else {
				cu.ToVectorMem = cu.comp.Ports.VectorMem
			}
		}

		return cu.ToVectorMem
	}

	if len(cu.comp.Ports.VectorMemExtra) == 0 {
		return cu.vectorMemPort(0)
	}
	if cu.ToVectorMem1 == nil {
		cu.ToVectorMem1 = cu.comp.Ports.VectorMemExtra[0]
	}

	return cu.ToVectorMem1
}

// CurrentTime returns the current simulation time.
func (cu *ComputeUnit) CurrentTime() timing.VTimeInPicoSec {
	return cu.comp.CurrentTime()
}

// Tick advances the pipeline, handles input, and releases drained groups.
func (cu *ComputeUnit) Tick() bool {
	madeProgress := cu.retireDelayedVectorReturns()
	if madeProgress {
		cu.retireGroups()
	}

	madeProgress = cu.completeSampledWaves() || madeProgress
	if madeProgress {
		cu.retireGroups()
	}

	if cu.WavefrontStateTracker != nil {
		cu.WavefrontStateTracker.Tick()
	}
	if cu.SchedulerPopulationTracker != nil {
		cu.SchedulerPopulationTracker.Tick()
	}
	if cu.FrontendStateTracker != nil {
		cu.FrontendStateTracker.Tick()
	}

	madeProgress = cu.runPipeline() || madeProgress
	madeProgress = cu.processInput() || madeProgress
	// A zero-duration prediction added by processInput is due on this edge.
	// TickAt deduplicates the current edge, so finish it before leaving the tick.
	madeProgress = cu.completeSampledWaves() || madeProgress
	cu.retireGroups()

	return madeProgress
}

//nolint:gocyclo
func (cu *ComputeUnit) runPipeline() bool {
	madeProgress := false
	if u, ok := cu.LDSUnit.(*rdna35LDSUnit); ok {
		nowCycle := cu.comp.Spec.Freq.Cycle(cu.CurrentTime())
		madeProgress = u.retireReturns(nowCycle) || madeProgress
	}

	for _, branchUnit := range cu.BranchUnits {
		madeProgress = branchUnit.Run() || madeProgress
	}
	if len(cu.BranchUnits) == 0 {
		madeProgress = cu.BranchUnit.Run() || madeProgress
	}
	for _, scalarUnit := range cu.ScalarUnits {
		madeProgress = scalarUnit.Run() || madeProgress
	}
	if len(cu.ScalarUnits) == 0 {
		madeProgress = cu.ScalarUnit.Run() || madeProgress
	}
	madeProgress = cu.ScalarDecoder.Run() || madeProgress
	for _, simdUnit := range cu.SIMDUnit {
		madeProgress = simdUnit.Run() || madeProgress
	}
	madeProgress = cu.VectorDecoder.Run() || madeProgress
	madeProgress = cu.LDSUnit.Run() || madeProgress
	// Schedule RDNA 3.5 VMEM return crossbar entries after LDSUnit.Run() so
	// LDS loads completing bank rounds on this cycle claim the shared per-CU
	// return crossbar first instead of phase-locking behind earlier ticks.
	madeProgress = cu.scheduleDelayedVectorReturns() || madeProgress
	madeProgress = cu.LDSDecoder.Run() || madeProgress
	madeProgress = cu.VectorMemUnit.Run() || madeProgress
	madeProgress = cu.VectorMemDecoder.Run() || madeProgress
	madeProgress = cu.advanceGL0Inv() || madeProgress
	madeProgress = cu.Scheduler.Run() || madeProgress

	return madeProgress
}

func (cu *ComputeUnit) processInput() bool {
	madeProgress := false

	madeProgress = cu.processInputFromACE() || madeProgress
	madeProgress = cu.processInputFromInstMem() || madeProgress
	if cu.comp.Spec.InstPrefetchLines > 0 {
		madeProgress = cu.processInputFromInstPrefetch() || madeProgress
	}
	madeProgress = cu.processInputFromScalarMem() || madeProgress
	if len(cu.comp.Ports.CoherentScalar) != 0 {
		if rsp, ok := cu.comp.Ports.CoherentScalar[0].RetrieveIncoming(); ok {
			cu.handleScalarDataLoadReturn(rsp)
			madeProgress = true
		}
	}
	if !cu.comp.Spec.Texture.enabled() {
		madeProgress = cu.processInputFromVectorMem() || madeProgress
	}
	madeProgress = cu.processInputFromL1VControl() || madeProgress

	return madeProgress
}

func (cu *ComputeUnit) processInputFromACE() bool {
	req, ok := cu.acePort().RetrieveIncoming()
	if !ok {
		return false
	}

	switch req.Payload.(type) {
	case protocol.MapWGReq:

		return cu.handleMapWGReq(req)
	default:
		panic("unknown req type")
	}
}

// completeSampledWaves drains the time-ordered State list under the tick's lock.
func (cu *ComputeUnit) completeSampledWaves() bool {
	pending := cu.comp.State.SampledCompletions
	n := 0
	for n < len(pending) && pending[n].At <= cu.CurrentTime() {
		wf := cu.wave(pending[n].Wave)
		wf.state().StopFetch = true
		wf.execution().State = wavefront.WfCompleted
		// Sampled waves never initialize or use physical register locations.
		cu.endWaveTask(wf)
		n++
	}
	cu.comp.State.SampledCompletions = slices.Delete(pending, 0, n)
	return n > 0
}

func (cu *ComputeUnit) scheduleSampledCompletion(at timing.VTimeInPicoSec, wave wavefront.Handle) {
	pending := cu.comp.State.SampledCompletions
	// Insert after equal-time entries to preserve wave dispatch order.
	i := len(pending)
	for i > 0 && pending[i-1].At > at {
		i--
	}
	cu.comp.State.SampledCompletions = slices.Insert(pending, i, SampledCompletion{At: at, Wave: wave})
	cu.comp.TickAt(at)
}

func (cu *ComputeUnit) handleMapWGReq(
	req messaging.Msg,
) bool {
	now := cu.CurrentTime()

	raw, err := req.Payload.(protocol.MapWGReq).WorkGroup.Restore()
	if err != nil {
		panic(err)
	}
	wg := cu.wrapWG(raw, req)

	cu.comp.State.WGTasks[req.ID] = cu.comp.TaskTracker().StartReqIn(cu.comp, req)

	skipSimulate := cu.scheduleSampledWaves(wg, now)

	if !skipSimulate {
		for i, wf := range wg.waves() {
			location := req.Payload.(protocol.MapWGReq).Wavefronts[i]
			wf.execution().HardwareWaveSlot = -1
			cu.WfPools[location.SIMDID].AddWf(wf)
			cu.WfDispatcher.DispatchWf(wf, req.Payload.(protocol.MapWGReq).Wavefronts[i])
			wf.execution().State = wavefront.WfReady
			if cu.comp.Spec.ArchitectureType == arch.RDNA35 && i > 0 {
				// gfx1151 ATT occupancy.json confirms intra-WG waves launch at
				// 1 wave/SCLK cycle in allocation order (SIMD 0,2,1,3,...),
				// giving an exact +4 cycle skew between slots 0 and 1 on the
				// same SIMD.
				wf.execution().LaunchReadyAt = cu.comp.Spec.Freq.NCyclesLater(i, now)
				cu.comp.TickAt(wf.execution().LaunchReadyAt)
			}

			cu.comp.State.WFTasks[wf.UID] = cu.comp.TaskTracker().StartTask(cu.comp, tasks.StartInfo{
				ParentID: cu.comp.State.WGTasks[req.ID],
				Kind:     "wavefront",
				What:     "wavefront",
				Location: cu.names.wavefrontPool,
			})
		}
		if cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
			cu.comp.Spec.InstPrefetchLines > 0 && len(wg.waves()) > 0 {
			cu.armRDNA35InstPreload(wg.waves()[0])
		}
	}

	cu.comp.State.Running = true
	cu.comp.TickLater()

	return true
}

func (cu *ComputeUnit) scheduleSampledWaves(wg *WorkGroup, now timing.VTimeInPicoSec) bool {
	// sampling
	skipSimulate := false
	if cu.comp.Resources.Sampler != nil && !cu.comp.Resources.Sampler.IfDisable() {
		for _, wf := range wg.waves() {
			cu.comp.State.WFTimes[wf.UID] = now
		}

		wfpredicttime, wfsampled := cu.comp.Resources.Sampler.Predict()
		predtime := wfpredicttime
		skipSimulate = wfsampled

		for _, wf := range wg.waves() {
			if skipSimulate {
				predictedTime := predtime + now
				wf.execution().State = wavefront.WfSampledWaiting
				cu.scheduleSampledCompletion(predictedTime, handleOf(wf))
				cu.comp.State.WFTasks[wf.UID] = cu.comp.TaskTracker().StartTask(cu.comp, tasks.StartInfo{
					ParentID: cu.comp.State.WGTasks[wg.state().Request.ID],
					Kind:     "wavefront",
					What:     "wavefront",
					// The sampled fast path forgot the location, so the wavefront task
					// fell back to the bare CU name and collided with fetch. Pin it to
					// the same .WFPool location the normal path uses.
					Location: cu.names.wavefrontPool,
				})
			}
		}
	}

	return skipSimulate
}

func (cu *ComputeUnit) clearWGResource(wg *WorkGroup) {
	g := wg.state()
	belongsToGroup := func(id waveHandle) bool { return slices.Contains(g.Waves, id) }
	cu.comp.State.Scheduler.Internal = slices.DeleteFunc(cu.comp.State.Scheduler.Internal, belongsToGroup)
	cu.comp.State.Scheduler.Barrier = slices.DeleteFunc(cu.comp.State.Scheduler.Barrier, belongsToGroup)
	for _, wf := range wg.waves() {
		wfPool := cu.WfPools[wf.execution().SIMDID]
		wfPool.RemoveWf(wf)
	}
}

func (cu *ComputeUnit) isAllWfInWGCompleted(wg *WorkGroup) bool {
	for _, wf := range wg.waves() {
		if wf.execution().State != wavefront.WfCompleted {
			return false
		}
	}
	return true
}

// hasPeerSMEMInFlight reports whether another wavefront on the same SIMD
// currently has an outstanding scalar memory transaction. Hardware ATT and
// mask-0x7f sweeps show the per-SIMD SMEM path adds two cycles of turnaround
// only when two waves on the same SIMD overlap SMEM activity (lone waves on
// another SIMD and non-SMEM/LDS peers are unaffected).
func (cu *ComputeUnit) hasPeerSMEMInFlight(wf *Wavefront) bool {
	simd := wf.execution().SIMDID
	if simd < 0 || simd >= len(cu.WfPools) {
		return false
	}
	for i := range cu.comp.State.Scalar {
		other := cu.comp.State.Scalar[i].WF
		if other == 0 || other == wf.handle {
			continue
		}
		if cu.wave(other).execution().SIMDID == simd {
			return true
		}
	}
	return false
}

func (cu *ComputeUnit) scalarUnit(simdID int) *ScalarUnit {
	if len(cu.ScalarUnits) > 0 {
		idx := simdID
		if idx < 0 {
			idx = 0
		}
		idx %= len(cu.ScalarUnits)
		if u, ok := cu.ScalarUnits[idx].(*ScalarUnit); ok {
			return u
		}
	}
	u, _ := cu.ScalarUnit.(*ScalarUnit)
	return u
}

func (cu *ComputeUnit) hasMoreWfsToRun() bool {
	for _, wfpool := range cu.WfPools {
		if len(wfpool.ids()) > 0 {
			return true
		}
	}
	return false
}

func (cu *ComputeUnit) wrapWG(
	raw *kernels.WorkGroup,
	req messaging.Msg,
) *WorkGroup {
	return cu.newGroup(raw, req)
}

// processInputFromInstPrefetch takes the response of a prefetched line.
func (cu *ComputeUnit) processInputFromInstPrefetch() bool {
	maxReplies := 1
	if cu.comp.Spec.ArchitectureType == arch.RDNA35 && len(cu.WfPools) > 1 {
		maxReplies = len(cu.WfPools)
	}
	madeProgress := false
	for i := 0; i < maxReplies; i++ {
		rsp, ok := cu.instPrefetchPort().RetrieveIncoming()
		if !ok {
			break
		}

		if _, isData := rsp.Payload.(memprotocol.DataReadyRsp); !isData {
			log.Panicf("cannot handle request of type %s from InstPrefetch port",
				reflect.TypeOf(rsp))
		}
		cu.handleFetchReturn(rsp)
		madeProgress = true
	}

	return madeProgress
}

func (cu *ComputeUnit) processInputFromInstMem() bool {
	maxReplies := 1
	if cu.comp.Spec.ArchitectureType == arch.RDNA35 && len(cu.WfPools) > 1 {
		// Mirror RDNA 3.5's 4-SIMD/cycle L0I request bandwidth on the return
		// path so coalesced MSHR replies to all four SIMDs do not serialize
		// behind a single-reply port bottleneck.
		maxReplies = len(cu.WfPools)
	}
	madeProgress := false
	for i := 0; i < maxReplies; i++ {
		rsp, ok := cu.instMemPort().RetrieveIncoming()
		if !ok {
			break
		}

		switch rsp.Payload.(type) {
		case memprotocol.DataReadyRsp:
			cu.handleFetchReturn(rsp)
		default:
			log.Panicf("cannot handle request of type %s from InstMem port",
				reflect.TypeOf(rsp))
		}
		madeProgress = true
	}
	return madeProgress
}

func (cu *ComputeUnit) handleFetchReturn(
	rsp messaging.Msg,
) bool {
	s := &cu.comp.State
	i := slices.IndexFunc(s.InstFetch, func(f FetchState) bool { return f.Req.ID == rsp.RspTo })
	if i < 0 || s.InstFetch[i].Data != nil {
		return false
	}
	info := s.InstFetch[i]
	cu.completeRequest(info.Req.ID)

	// A prefetch only warmed the instruction cache. Its wavefront may be gone.
	if info.Prefetch {
		s.InstFetch = slices.Delete(s.InstFetch, i, i+1)
		if info.Task != 0 {
			cu.comp.TaskTracker().EndTask(info.Task)
		}
		return true
	}

	if info.Line != 0 {
		cu.handleLineFetchReturn(info, rsp.Payload.(memprotocol.DataReadyRsp).Data)
		return true
	}

	s.InstFetch[i].Data = rsp.Payload.(memprotocol.DataReadyRsp).Data
	// The list is in request order. A miss holds only subsequent blocks
	// of its own stream. A redirect starts a new epoch immediately.
	for i := 0; i < len(s.InstFetch); {
		f := s.InstFetch[i]
		if f.WF != info.WF || f.Epoch != info.Epoch {
			i++
			continue
		}
		if f.Data == nil {
			break
		}
		s.InstFetch = slices.Delete(s.InstFetch, i, i+1)
		cu.retireFetch(f)
	}
	return true
}

// handleLineFetchReturn completes a 128 B L1I line fill and delivers the
// requested 64 B block to the primary wave and every coalesced waiter on the
// same SIMD that attached to the pending line.
func (cu *ComputeUnit) handleLineFetchReturn(info FetchState, lineData []byte) {
	s := &cu.comp.State
	lineSize := cu.instLineByteSize()
	if uint64(len(lineData)) < lineSize {
		lineSize = uint64(len(lineData))
	}
	primary := cu.wave(info.WF)
	cu.frontBufferInsert(primary, info.Line, lineData[:lineSize])

	batch := make([]FetchState, 0, 2)
	remaining := s.InstFetch[:0]
	for _, f := range s.InstFetch {
		if !f.Prefetch && f.PID == info.PID && f.SIMD == info.SIMD && f.Line == info.Line {
			batch = append(batch, f)
			continue
		}
		remaining = append(remaining, f)
	}
	s.InstFetch = remaining

	blockSize := cu.fetchUnitByteSize()
	for _, f := range batch {
		offset := f.Address - f.Line
		if offset+blockSize > lineSize {
			offset = 0
		}
		end := offset + blockSize
		if end > lineSize {
			end = lineSize
		}
		blockData := append([]byte(nil), lineData[offset:end]...)
		cu.retireFetchData(f, blockData)
	}
	cu.comp.TickLater()
}

func (cu *ComputeUnit) retireFetch(info FetchState) {
	wf := cu.wave(info.WF)
	if info.Data != nil && !info.Prefetch {
		cu.frontBufferInsert(wf, info.Address, info.Data)
	}
	cu.retireFetchData(info, info.Data)
}

func (cu *ComputeUnit) retireFetchData(info FetchState, data []byte) {
	wf := cu.wave(info.WF)
	info.Data = data
	wasWaitingForFetch := wf.execution().InFlightInsts == 0 && !cu.hasInstructionReady(wf)

	used := cu.continuesInstBuffer(wf, info)
	if used {
		wf.execution().InstBuffer = append(wf.execution().InstBuffer, info.Data...)
		if cu.FrontendStateTracker != nil {
			cu.FrontendStateTracker.RecordFetchedBytes(len(info.Data))
		}
	} else if len(info.Data) > 0 && info.Epoch == wf.execution().FetchEpoch &&
		info.Address >= wf.execution().InstBufferStartPC {
		cu.storePendingInstBlock(wf, info)
	}
	if used {
		used = cu.drainPendingInstBlocks(wf) || used
	}

	wf.execution().IsFetching = cu.hasOutstandingFetch(info.WF)
	if !wf.execution().IsFetching && wf.execution().State == wavefront.WfDraining {
		wf.execution().State = wavefront.WfCompleted
	}
	wf.execution().LastFetchTime = cu.CurrentTime()

	if used && wasWaitingForFetch {
		// The fetched instruction bytes arrived while nothing was executing: the
		// interval since the fetch went out was spent waiting for this data. A
		// line that is dropped ends no wait.
		cu.markWfMilestone(wf, tasks.MilestoneKindData, "inst_fetch")
	}

	if info.Task != 0 {
		cu.comp.TaskTracker().EndTask(info.Task)
	}
}

func (cu *ComputeUnit) storePendingInstBlockRaw(
	wf *Wavefront, address uint64, data []byte, epoch uint64,
) {
	cu.storePendingInstBlock(wf, FetchState{
		Address: address, Data: data, Epoch: epoch,
	})
}

func (cu *ComputeUnit) storePendingInstBlock(wf *Wavefront, info FetchState) {
	state := wf.execution()
	for i := range state.PendingInstBlocks {
		if state.PendingInstBlocks[i].Address == info.Address {
			state.PendingInstBlocks[i].Data = append([]byte(nil), info.Data...)
			state.PendingInstBlocks[i].Epoch = info.Epoch
			return
		}
	}
	state.PendingInstBlocks = append(state.PendingInstBlocks, wavefront.PendingInstBlock{
		Address: info.Address,
		Data:    append([]byte(nil), info.Data...),
		Epoch:   info.Epoch,
	})
}

// drainPendingInstBlocks appends any buffered lookahead blocks that continue
// the wavefront buffer in address order.
func (cu *ComputeUnit) drainPendingInstBlocks(wf *Wavefront) bool {
	state := wf.execution()
	progress := false
	for {
		expected := state.InstBufferStartPC + uint64(len(state.InstBuffer))
		found := -1
		for i, b := range state.PendingInstBlocks {
			if b.Epoch != state.FetchEpoch {
				continue
			}
			if b.Address+uint64(len(b.Data)) <= expected ||
				(len(state.InstBuffer) == 0 && b.Address == expected) {
				if b.Address == expected && len(state.InstBuffer) == 0 {
					found = i
					break
				}
				if b.Address+uint64(len(b.Data)) <= expected {
					found = i
					break
				}
			}
			if b.Address == expected {
				found = i
				break
			}
		}
		if found < 0 {
			break
		}
		b := state.PendingInstBlocks[found]
		state.PendingInstBlocks = append(state.PendingInstBlocks[:found], state.PendingInstBlocks[found+1:]...)
		if b.Address+uint64(len(b.Data)) <= expected {
			continue
		}
		state.InstBuffer = append(state.InstBuffer, b.Data...)
		if cu.FrontendStateTracker != nil {
			cu.FrontendStateTracker.RecordFetchedBytes(len(b.Data))
		}
		progress = true
	}
	return progress
}

// continuesInstBuffer reports whether a returned line or block is appended to
// the wavefront's instruction buffer.
func (cu *ComputeUnit) continuesInstBuffer(wf *Wavefront, info FetchState) bool {
	state := wf.execution()
	continues := info.Address == state.InstBufferStartPC+uint64(len(state.InstBuffer))

	// Fetching one line at a time, a line that continues the buffer is used
	// even when a taken branch has made its fetch obsolete.
	if cu.comp.Spec.InstBlockByteSize == 0 {
		return continues
	}

	// A block of an earlier stream is dropped. Within a stream the blocks
	// return in the order they were requested.
	if info.Epoch != state.FetchEpoch {
		return false
	}
	if !continues {
		if wf.PC() >= info.Address && wf.PC() < info.Address+uint64(len(info.Data)) {
			state.InstBufferStartPC = info.Address
			state.InstBuffer = append(state.InstBuffer[:0], info.Data...)
			return true
		}
		return false
	}

	return true
}

// hasOutstandingFetch reports whether any fetch of the wavefront, of any
// fetch stream, has not returned yet. Prefetches belong to no wavefront.
func (cu *ComputeUnit) hasOutstandingFetch(wf waveHandle) bool {
	for _, info := range cu.comp.State.InstFetch {
		if info.WF == wf {
			return true
		}
	}

	return false
}

func (cu *ComputeUnit) processInputFromScalarMem() bool {
	limit := max(1, cu.comp.Spec.ScalarUnitCount)
	madeProgress := false
	for i := 0; i < limit; i++ {
		rsp, ok := cu.scalarMemPort().RetrieveIncoming()
		if !ok {
			break
		}

		switch rsp.Payload.(type) {
		case memprotocol.DataReadyRsp:
			cu.handleScalarDataLoadReturn(rsp)
		default:
			log.Panicf("cannot handle request of type %s from ScalarMem port",
				reflect.TypeOf(rsp))
		}
		madeProgress = true
	}
	return madeProgress
}

func (cu *ComputeUnit) handleScalarDataLoadReturn(
	rsp messaging.Msg,
) {
	if rsp.RspTo != 0 && cu.comp.State.AtomicPublish == rsp.RspTo {
		cu.completeRequest(rsp.RspTo)
		cu.comp.State.AtomicPublish = 0
		return
	}
	pending := cu.comp.State.Scalar
	matchIdx := slices.IndexFunc(pending, func(info ScalarAccessState) bool { return info.Req.ID == rsp.RspTo })
	if matchIdx < 0 {
		return
	}
	info := pending[matchIdx]
	cu.comp.State.Scalar = slices.Delete(pending, matchIdx, matchIdx+1)
	cu.completeRequest(info.Req.ID)
	wf := cu.wave(info.WF)
	if reply, ok := rsp.Payload.(scalaratomic.WaveResponse); ok && !info.ScalarPacket {
		cu.retireAtomicPacket(wf, info, reply)
		return
	}
	if info.VectorLane != 0 {
		i := cu.instruction(info.Inst)
		if info.Req.Payload.(scalaratomic.Request).Op != scalaratomic.StorePair && i.Dst != nil {
			r := rsp.Payload.(scalaratomic.Response)
			wf.WriteOperand(i.Dst, info.VectorLane-1, uint64(r.Value)|uint64(r.High)<<32)
		}
	} else if info.Register != insts.InvalidRegType {
		var data []byte
		switch r := rsp.Payload.(type) {
		case memprotocol.DataReadyRsp:
			data = r.Data
		case scalaratomic.Response:
			data = insts.Uint32ToBytes(r.Value)
		case scalaratomic.WaveResponse:
			data = insts.Uint32ToBytes(r.Old[0])
		default:
			panic("cu: unknown scalar response")
		}
		cu.SRegFile.Write(RegisterAccess{
			WaveOffset: wf.execution().SRegOffset, Reg: insts.Regs[info.Register], RegCount: len(data) / 4, Data: data,
		})
	}

	// Coalesced responses can return out of order, so the last request
	// generated is not necessarily the last received. Release the s_waitcnt
	// counter, end the inst task and mark the data wait only once no access
	// for this instruction is still in flight; releasing the counter earlier
	// lets the wavefront reuse the destination SGPRs before the remaining
	// responses overwrite them.
	if info.VectorLane != 0 && wf.state().CoherentIssue.Remaining != 0 {
		return
	}
	if !cu.hasInFlightScalarMemFor(info.Inst) {
		cu.completeScalarMemReturn(wf, info)
	}
}

func (cu *ComputeUnit) completeScalarMemReturn(wf *Wavefront, info ScalarAccessState) {
	wf.execution().OutstandingScalarMemAccess--
	if info.VectorLane != 0 {
		wf.state().CoherentIssue.Inst = 0
		wf.execution().OutstandingVectorMemAccess--
		cu.markInstDataReturned(info.Inst, "vmem")
	} else {
		if cu.comp.Spec.ArchitectureType == arch.RDNA35 && wf.scoreboard() != nil {
			if inst := cu.instruction(info.Inst); inst != nil && inst.FormatType == insts.SMEM {
				wf.scoreboard().MarkSMEMReturnBusy(inst.Data, 3)
			}
		}
		cu.markInstDataReturned(info.Inst, "smem")
	}
	cu.completeInstruction(wf, info.Inst)
}

// markInstDataReturned records a "data" milestone on a memory instruction's
// task when its last memory response returns. The instruction's task ends at
// that same moment, so this closes the otherwise-unattributed gap between the
// memory request going out (or the in-flight slot being acquired) and the data
// coming back.
func (cu *ComputeUnit) markInstDataReturned(inst uint64, what string) {
	cu.comp.TaskTracker().AddMilestone(tasks.Milestone{
		TaskID: cu.comp.State.InstTasks[inst],
		Kind:   tasks.MilestoneKindData,
		What:   what,
	})
}

// hasInFlightVectorMemFor reports whether any vector-memory transaction for the
// given instruction is still in flight.
func (cu *ComputeUnit) hasInFlightVectorMemFor(inst uint64) bool {
	for _, info := range cu.comp.State.Vector {
		if info.Inst == inst {
			return true
		}
	}

	return false
}

// hasInFlightScalarMemFor reports whether any scalar-memory access for the given
// instruction is still in flight.
func (cu *ComputeUnit) hasInFlightScalarMemFor(inst uint64) bool {
	for _, info := range cu.comp.State.Scalar {
		if info.Inst == inst {
			return true
		}
	}

	return false
}

func (cu *ComputeUnit) processInputFromVectorMem() bool {
	madeProgress := false
	ports := []messaging.Port{cu.vectorMemPort(0)}
	if len(cu.comp.Ports.VectorMemExtra) > 0 {
		ports = append(ports, cu.vectorMemPort(1))
	}

	for _, port := range ports {
		for i := 0; i < 16; i++ {
			rsp, ok := port.RetrieveIncoming()
			if !ok {
				break
			}

			switch rsp.Payload.(type) {
			case memprotocol.DataReadyRsp:

				cu.handleVectorDataLoadReturn(rsp)
			case memprotocol.WriteDoneRsp:

				cu.handleVectorDataStoreRsp(rsp)
			default:

				log.Panicf("cannot handle rsp of type %s from vector mem port",
					reflect.TypeOf(rsp))
			}
			madeProgress = true
		}
	}
	return madeProgress
}

func (cu *ComputeUnit) vectorIssuePartition(simdID int) int {
	if len(cu.comp.Ports.VectorMemExtra) == 0 {
		return 0
	}

	return vmemIssuePartition(simdID)
}

func (cu *ComputeUnit) vectorReturnPartition(simdID int) int {
	if len(cu.comp.Ports.VectorMemExtra) == 0 {
		return 0
	}

	return vmemReturnPartition(simdID)
}

// vmemReturnPartitions is the number of independent in-order VMEM return
// queues in a logical gfx1151 timing CU. A logical CU represents one WGP, so
// its two halves correspond to the two hardware CUs (SIMD 0/2 and SIMD 1/3).
const (
	vmemIssuePartitions  = 2
	vmemReturnPartitions = 2
)

// vmemReturnPartition maps a modeled SIMD to the hardware CU half that owns
// its vector-memory return order.
func vmemReturnPartition(simdID int) int {
	if simdID < 0 {
		return 0
	}

	return simdID % vmemReturnPartitions
}

func vmemIssuePartition(simdID int) int {
	if simdID < 0 {
		return 0
	}

	return simdID % vmemIssuePartitions
}

//nolint:gocyclo,funlen
func (cu *ComputeUnit) handleVectorDataLoadReturn(
	rsp messaging.Msg,
) {
	matchIdx := cu.vectorTransactionIndex(rsp.RspTo)
	if matchIdx < 0 || cu.comp.State.Vector[matchIdx].Read.ID == 0 {
		return
	}

	info := cu.comp.State.Vector[matchIdx]
	cu.comp.State.Vector = append(
		cu.comp.State.Vector[:matchIdx],
		cu.comp.State.Vector[matchIdx+1:]...)
	cu.completeRequest(info.Read.ID)

	wf := cu.wave(info.WF)
	inst := cu.instruction(info.Inst)

	for _, laneInfo := range info.Lanes {
		offset := laneInfo.Offset
		if inst.BufferLDS {
			data := rsp.Payload.(memprotocol.DataReadyRsp).Data
			insts.WriteBufferLDS(wf.group().state().LDS, info.LDSBase, laneInfo.Lane, data[offset:offset+4])
			continue
		}
		access := RegisterAccess{}
		access.WaveOffset = wf.loadRegisterOffset(inst.Dst)
		access.Reg = insts.Regs[laneInfo.Register]
		access.RegCount = laneInfo.Count
		access.LaneID = laneInfo.Lane
		access.Data = vectorLoadData(
			inst, rsp.Payload.(memprotocol.DataReadyRsp).Data,
			offset, laneInfo.Count)
		if access.Data == nil {
			continue
		}
		cu.VRegFile[wf.execution().SIMDID].Write(access)
	}

	if simd := cu.simdUnitOrNil(wf.execution().SIMDID); simd != nil {
		simd.noteVGPRPortAccess(
			cu.comp.Spec.Freq.Cycle(cu.CurrentTime()), true)
	}
	// Coalesced responses can return out of order, so the last request
	// generated is not necessarily the last received. Release
	// the s_waitcnt counters, end the inst task and mark the data wait only
	// once no transaction for this instruction is still in flight; releasing
	// the counter earlier lets the wavefront reuse the destination VGPRs
	// before the remaining responses overwrite them.
	if !cu.hasInFlightVectorMemFor(info.Inst) {
		cu.markInstDataReturned(info.Inst, "vmem")
		at := cu.CurrentTime()

		partition := cu.vectorReturnPartition(wf.execution().SIMDID)
		order := cu.vectorReturnOrder(info.Inst, partition)
		cu.comp.State.VectorReturns = append(
			cu.comp.State.VectorReturns,
			VectorReturnState{
				WF:           wf.handle,
				Inst:         info.Inst,
				Partition:    partition,
				Seq:          order.Seq,
				At:           at,
				ReturnCycles: order.ReturnCycles,
				LineCount:    order.LineCount,
			})
		// A zero-latency return can release on this edge if no earlier
		// return is still outstanding.
		cu.completeDelayedVectorReturns()
	}
}

// vectorReturnOrder returns the order record assigned when the load was
// admitted. A missing entry means the instruction did not go through the
// vector load path; preserving zero keeps the legacy checkpoint/test path
// working, while admitted loads always consume a fresh sequence number.
func (cu *ComputeUnit) vectorReturnOrder(inst uint64, partition int) VMemReturnOrder {
	cu.ensureVMemReturnState()

	order, ok := cu.comp.State.VMemReturnSeq[inst]
	if !ok {
		order = VMemReturnOrder{Partition: partition}
		order.Seq = cu.comp.State.NextVectorReturnSeq[partition]
		cu.comp.State.NextVectorReturnSeq[partition]++
		cu.comp.State.VMemReturnSeq[inst] = order
	}

	return order
}

// assignVectorReturnSeq reserves the load's place in a CU return queue before
// any of its transactions are admitted.
func (cu *ComputeUnit) assignVectorReturnSeq(inst uint64, partition int) {
	cu.assignVectorReturnOrder(inst, partition, 0, 0)
}

func (cu *ComputeUnit) assignVectorReturnOrder(
	inst uint64, partition int, returnCycles uint64, lineCount int,
) {
	cu.ensureVMemReturnState()
	if _, ok := cu.comp.State.VMemReturnSeq[inst]; ok {
		return
	}

	cu.comp.State.VMemReturnSeq[inst] = VMemReturnOrder{
		Partition:    partition,
		Seq:          cu.comp.State.NextVectorReturnSeq[partition],
		ReturnCycles: returnCycles,
		LineCount:    lineCount,
	}
	cu.comp.State.NextVectorReturnSeq[partition]++
}

func (cu *ComputeUnit) ensureVMemReturnState() {
	if cu.comp.State.VMemReturnSeq == nil {
		cu.comp.State.VMemReturnSeq = make(map[uint64]VMemReturnOrder)
	}
	for len(cu.comp.State.NextVectorReturnSeq) < vmemReturnPartitions {
		cu.comp.State.NextVectorReturnSeq = append(cu.comp.State.NextVectorReturnSeq, 0)
	}
	for len(cu.comp.State.NextVectorReturnToRelease) < vmemReturnPartitions {
		cu.comp.State.NextVectorReturnToRelease = append(
			cu.comp.State.NextVectorReturnToRelease, 0)
	}
	for len(cu.comp.State.VMemReturnBusFree) < vmemReturnPartitions {
		cu.comp.State.VMemReturnBusFree = append(cu.comp.State.VMemReturnBusFree, 0)
	}
}

// flatUsesLGKMCnt reports whether a vector-memory instruction also occupies the
// LDS/scalar wait-counter position. On RDNA 3.5 only generic FLAT (SEG=FLAT)
// does; SEG=GLOBAL uses VMCNT/VSCNT alone, and SEG=SCRATCH is scratch.
func flatUsesLGKMCnt(inst *insts.Inst) bool {
	return inst != nil && inst.FormatType == insts.FLAT && inst.Segment == 0
}

func (cu *ComputeUnit) releaseVectorResult(wf *Wavefront, inst uint64) {
	wf.execution().OutstandingVectorMemAccess--
	if flatUsesLGKMCnt(cu.instruction(inst)) {
		wf.execution().OutstandingScalarMemAccess--
	}

	cu.completeInstruction(wf, inst)
}

// completeDelayedVectorReturns schedules ready RDNA 3.5 return crossbar
// entries and releases load results/store acks whose return path has reached
// its result-ready time. Used by zero-latency load-return ingress (which runs
// after LDSUnit.Run in processInput) and direct unit tests.
func (cu *ComputeUnit) completeDelayedVectorReturns() bool {
	madeProgress := cu.scheduleDelayedVectorReturns()
	if cu.retireDelayedVectorReturns() {
		madeProgress = true
		// If a zero-tail load retired on this cycle, allow the next queued
		// load to enter the crossbar immediately.
		madeProgress = cu.scheduleDelayedVectorReturns() || madeProgress
	}
	return madeProgress
}

// scheduleDelayedVectorReturns admits ready RDNA 3.5 vector loads onto each
// physical CU's shared return crossbar in strict issue order. Loads traverse
// the crossbar and then the pipelined VGPR writeback tail
// (RDNA35VGPRReturnTailCycles), so Seq+1 can enter the crossbar as soon as
// Seq's crossbar beats finish while Seq is still in writeback.
func (cu *ComputeUnit) scheduleDelayedVectorReturns() bool {
	if cu.comp.Spec.ArchitectureType != arch.RDNA35 {
		return false
	}
	cu.ensureVMemReturnState()
	madeProgress := false
	for partition := 0; partition < vmemReturnPartitions; partition++ {
		for seq := cu.comp.State.NextVectorReturnToRelease[partition]; ; seq++ {
			idx := -1
			for i, ret := range cu.comp.State.VectorReturns {
				if !ret.IsStore && ret.Partition == partition && ret.Seq == seq {
					idx = i
					break
				}
			}
			if idx < 0 {
				break
			}
			ret := &cu.comp.State.VectorReturns[idx]
			if ret.BusScheduled || ret.ReturnCycles == 0 {
				continue
			}
			if ret.At > cu.CurrentTime() {
				break
			}
			if cu.scheduleVectorReturnBus(ret, partition) {
				madeProgress = true
			}
			// Stop scanning further seqs on this cycle: either seq was
			// deferred (crossbar busy) or seq just claimed the crossbar
			// for [nowCycle, nowCycle+ReturnCycles).
			break
		}
	}
	return madeProgress
}

// retireDelayedVectorReturns releases load results and store acknowledgements
// whose return path has reached its result-ready time. The countdown is part
// of the VMEM result path, not a scheduler wakeup.
func (cu *ComputeUnit) retireDelayedVectorReturns() bool {
	cu.ensureVMemReturnState()
	madeProgress := false

	// A later load may complete before an earlier one, but RDNA 3.5 does not
	// let it release its s_waitcnt result first. Each hardware CU half has its
	// own issue-order queue, so the two halves can make progress independently.
	for partition := 0; partition < vmemReturnPartitions; partition++ {
		for {
			idx := -1
			for i, ret := range cu.comp.State.VectorReturns {
				if !ret.IsStore && ret.Partition == partition &&
					ret.Seq == cu.comp.State.NextVectorReturnToRelease[partition] {
					idx = i
					break
				}
			}
			if idx < 0 {
				break
			}

			ret := &cu.comp.State.VectorReturns[idx]
			if ret.At > cu.CurrentTime() {
				break
			}
			if cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
				ret.ReturnCycles > 0 && !ret.BusScheduled {
				break
			}

			done := *ret
			cu.comp.State.VectorReturns = append(
				cu.comp.State.VectorReturns[:idx],
				cu.comp.State.VectorReturns[idx+1:]...)
			delete(cu.comp.State.VMemReturnSeq, done.Inst)
			if done.LineCount > 0 && partition >= 0 && partition < vmemIssuePartitions {
				vu := &cu.comp.State.VectorUnit
				vu.RDNA35InFlightLines[partition] = max(0, vu.RDNA35InFlightLines[partition]-done.LineCount)
			}
			cu.releaseVectorResult(cu.wave(done.WF), done.Inst)
			cu.comp.State.NextVectorReturnToRelease[partition]++
			cu.comp.TickLater()
			madeProgress = true
		}
	}

	// Release any delayed vector store acknowledgements whose commit time has
	// arrived (independent of load return sequence numbers).
	if cu.completeDelayedVectorStoreAcks() {
		madeProgress = true
	}

	return madeProgress
}

func (cu *ComputeUnit) scheduleVectorReturnBus(ret *VectorReturnState, partition int) bool {
	freq := cu.comp.Spec.Freq
	nowCycle := freq.Cycle(cu.CurrentTime())
	// Each physical CU shares one 128 B/cycle return crossbar between LDS load
	// returns and TD/L0V vector load returns ahead of the shared CU VGPR
	// writeback pipeline (RDNA35VGPRReturnTailCycles), with LDS loads taking
	// priority over vector returns.
	waitUntil := cu.comp.State.VMemReturnBusFree[partition]
	if partition >= 0 && partition < len(cu.comp.State.RDNA35LDS.CULoadReturnEnd) {
		if ldsEnd := cu.comp.State.RDNA35LDS.CULoadReturnEnd[partition]; ldsEnd > waitUntil {
			waitUntil = ldsEnd
		}
	}
	if waitUntil > nowCycle {
		ret.At = freq.NCyclesLater(int(waitUntil-nowCycle), cu.CurrentTime())
		cu.comp.TickAt(ret.At)
		return true
	}
	finish := nowCycle + ret.ReturnCycles
	cu.comp.State.VMemReturnBusFree[partition] = finish
	cu.comp.State.VectorUnit.RDNA35Metrics.ReturnBusCycles += ret.ReturnCycles
	ret.BusScheduled = true
	readyCycle := finish + uint64(max(0, cu.comp.Spec.RDNA35VGPRReturnTailCycles))
	ret.At = freq.NCyclesLater(int(readyCycle-nowCycle), cu.CurrentTime())
	cu.comp.TickAt(ret.At)
	if finish > nowCycle {
		// Wake when crossbar finishes so the next queued load (Seq+1) can
		// immediately enter the crossbar while this load is in writeback.
		cu.comp.TickAt(freq.NCyclesLater(int(finish-nowCycle), cu.CurrentTime()))
	}
	return true
}

func (cu *ComputeUnit) completeDelayedVectorStoreAcks() bool {
	madeProgress := false
	for i := 0; i < len(cu.comp.State.VectorReturns); {
		ret := cu.comp.State.VectorReturns[i]
		if !ret.IsStore || ret.At > cu.CurrentTime() {
			i++
			continue
		}
		cu.comp.State.VectorReturns = append(
			cu.comp.State.VectorReturns[:i],
			cu.comp.State.VectorReturns[i+1:]...)
		wf := cu.wave(ret.WF)
		wf.execution().OutstandingVectorMemAccess--
		wf.execution().OutstandingVectorMemStore--
		if flatUsesLGKMCnt(cu.instruction(ret.Inst)) {
			wf.execution().OutstandingScalarMemAccess--
		}
		cu.markInstDataReturned(ret.Inst, "vmem")
		cu.completeInstruction(wf, ret.Inst)
		cu.comp.TickLater()
		madeProgress = true
	}
	return madeProgress
}

func (cu *ComputeUnit) handleVectorDataStoreRsp(
	rsp messaging.Msg,
) {
	matchIdx := cu.vectorTransactionIndex(rsp.RspTo)
	if matchIdx < 0 || cu.comp.State.Vector[matchIdx].Write.ID == 0 {
		return
	}

	info := cu.comp.State.Vector[matchIdx]
	cu.comp.State.Vector = append(
		cu.comp.State.Vector[:matchIdx],
		cu.comp.State.Vector[matchIdx+1:]...)
	cu.completeRequest(info.Write.ID)
	if cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
		info.Partition >= 0 && info.Partition < vmemIssuePartitions {
		vu := &cu.comp.State.VectorUnit
		vu.RDNA35InFlightLines[info.Partition] = max(0, vu.RDNA35InFlightLines[info.Partition]-1)
	}

	wf := cu.wave(info.WF)

	// Coalesced responses can return out of order; release the s_waitcnt
	// counters, end the inst task and mark the data wait only once no
	// transaction for this instruction remains in flight (see
	// handleVectorDataLoadReturn).
	if !cu.hasInFlightVectorMemFor(info.Inst) {
		if cu.comp.Spec.VMemStoreAckLatency > 0 {
			at := cu.comp.Spec.Freq.NCyclesLater(
				cu.comp.Spec.VMemStoreAckLatency, cu.CurrentTime())
			cu.comp.State.VectorReturns = append(
				cu.comp.State.VectorReturns,
				VectorReturnState{
					WF:      wf.handle,
					Inst:    info.Inst,
					At:      at,
					IsStore: true,
				})
			cu.comp.TickAt(at)
			return
		}
		wf.execution().OutstandingVectorMemAccess--
		wf.execution().OutstandingVectorMemStore--
		if flatUsesLGKMCnt(cu.instruction(info.Inst)) {
			wf.execution().OutstandingScalarMemAccess--
		}

		cu.markInstDataReturned(info.Inst, "vmem")
		cu.completeInstruction(wf, info.Inst)
		cu.comp.TickLater()
	}
}

// ldsCanAcceptWaveFor reports whether the RDNA 3.5 LDS command queue can
// accept another DS instruction from this wave's SIMD.
func (cu *ComputeUnit) ldsCanAcceptWaveFor(wf *Wavefront) bool {
	if u, ok := cu.LDSUnit.(*rdna35LDSUnit); ok {
		return u.CanAcceptWaveFor(wf)
	}
	return true
}

func (cu *ComputeUnit) ldsCanAcceptWaveAt(wf *Wavefront, cycle uint64) bool {
	if u, ok := cu.LDSUnit.(*rdna35LDSUnit); ok {
		return u.CanAcceptWaveAt(wf, cycle)
	}
	return true
}

// waveHasOutstandingLDS reports whether an RDNA 3.5 LDS access of the wave
// is still waiting to complete.
func (cu *ComputeUnit) waveHasOutstandingLDS(wf *Wavefront) bool {
	if u, ok := cu.LDSUnit.(*rdna35LDSUnit); ok {
		return u.waveHasOutstandingLDS(handleOf(wf))
	}
	return false
}

// UpdatePCAndSetReady is self explained
func (cu *ComputeUnit) UpdatePCAndSetReady(wf *Wavefront) {
	wf.execution().State = wavefront.WfReady
	wf.SetPC(wf.PC() + uint64(wf.Inst().ByteSize))
	cu.removeStaleInstBuffer(wf)
}

// servedSIMD returns the SIMD whose wavefronts may issue in this cycle when
// the scheduler rotates over the SIMDs.
func (cu *ComputeUnit) servedSIMD() int {
	cycle := cu.comp.Spec.Freq.Cycle(cu.CurrentTime())
	return int(cycle % numWfPools)
}

// nextIssueTurn returns the first clock edge at or after the given time at
// which the SIMD's wavefronts may issue: any edge without issue rotation,
// otherwise the SIMD's next turn.
func (cu *ComputeUnit) nextIssueTurn(
	simd int,
	at timing.VTimeInPicoSec,
) timing.VTimeInPicoSec {
	freq := cu.comp.Spec.Freq
	edge := freq.ThisTick(at)
	if !cu.comp.Spec.IssueRotation {
		return edge
	}

	wait := (uint64(simd) + numWfPools - freq.Cycle(edge)%numWfPools) % numWfPools

	return freq.NCyclesLater(int(wait), edge)
}

// removeStaleInstBuffer drops the fetch units (lines or blocks) at the start
// of the instruction buffer that the PC has moved past.
func (cu *ComputeUnit) removeStaleInstBuffer(wf *Wavefront) {
	state := wf.execution()
	if len(state.InstBuffer) == 0 {
		return
	}

	unit := cu.fetchUnitByteSize()
	maxPrevInstLines := 3
	if cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
		cu.comp.Spec.InstBlockByteSize > 0 {
		maxPrevInstLines = 3 - cu.prefetchAheadBlocks(wf)
	}
	maxPrevBytes := uint64(maxPrevInstLines) * unit
	for wf.PC() >= state.InstBufferStartPC+unit && uint64(len(state.InstBuffer)) >= unit {
		if maxPrevBytes == 0 {
			state.InstBuffer = state.InstBuffer[unit:]
			state.InstBufferStartPC += unit
			continue
		}
		if len(state.PrevInstBuffer) == 0 ||
			state.PrevInstBufferStartPC+uint64(len(state.PrevInstBuffer)) != state.InstBufferStartPC {
			state.PrevInstBuffer = append([]byte(nil), state.InstBuffer[:unit]...)
			state.PrevInstBufferStartPC = state.InstBufferStartPC
		} else {
			state.PrevInstBuffer = append(state.PrevInstBuffer, state.InstBuffer[:unit]...)
			if uint64(len(state.PrevInstBuffer)) > maxPrevBytes {
				drop := uint64(len(state.PrevInstBuffer)) - maxPrevBytes
				state.PrevInstBuffer = append([]byte(nil), state.PrevInstBuffer[drop:]...)
				state.PrevInstBufferStartPC += drop
			}
		}
		state.InstBuffer = state.InstBuffer[unit:]
		state.InstBufferStartPC += unit
	}
}

// hasInstructionReady reports, for tracing, whether the wavefront has the
// instruction at its PC, so that it is not waiting on instruction fetch. With
// block fetch that takes every byte of the instruction. Fetching whole lines,
// it takes the first 4 bytes, as it always has.
func (cu *ComputeUnit) hasInstructionReady(wf *Wavefront) bool {
	if cu.comp.Spec.InstBlockByteSize > 0 {
		return cu.hasCompleteInstruction(wf)
	}

	return wfHasInstructionReady(wf)
}

func wfHasInstructionReady(wf *Wavefront) bool {
	if wf.NextInst() != nil {
		return true
	}

	if len(wf.execution().InstBuffer) == 0 || wf.PC() < wf.execution().InstBufferStartPC {
		return false
	}

	offset := wf.PC() - wf.execution().InstBufferStartPC
	if offset > uint64(len(wf.execution().InstBuffer)) {
		return false
	}

	return len(wf.execution().InstBuffer[int(offset):]) >= 4
}

// hasCompleteInstruction reports whether the wavefront has every byte of the
// instruction at its PC, decoded or not. An 8-byte instruction that straddles
// two fetched blocks is not complete until the second one arrives, so the wait
// for it is a wait on instruction fetch.
func (cu *ComputeUnit) hasCompleteInstruction(wf *Wavefront) bool {
	if wf.NextInst() != nil {
		return true
	}

	state := wf.execution()
	if wf.PC() < state.InstBufferStartPC {
		return false
	}

	offset := wf.PC() - state.InstBufferStartPC
	if offset+4 > uint64(len(state.InstBuffer)) {
		return false
	}

	_, err := cu.decodeNext(state.InstBuffer[offset:])

	return err == nil
}

// markWfMilestone records a milestone on the wavefront task itself (TaskID
// wf.UID), not on its instruction. These tile the wavefront's life into
// execution (work) and the reasons for a gap between instructions — waiting
// to fetch (hardware_resource), waiting for the fetched bytes (data), and
// waiting for the exec unit to accept the issue (hardware_resource). They are
// only emitted while nothing is in flight (see beginInstruction), so they never
// overlap and a prefetch overlapping execution stays silent.
func (cu *ComputeUnit) markWfMilestone(
	wf *Wavefront, kind tasks.MilestoneKind, what string,
) {
	cu.comp.TaskTracker().AddMilestone(tasks.Milestone{
		TaskID: cu.comp.State.WFTasks[wf.UID],
		Kind:   kind,
		What:   what,
	})
}

// completeInstruction ends execution (including every async memory response).
// Observers can still resolve the instruction until their completion callbacks return.
func (cu *ComputeUnit) completeInstruction(wf *Wavefront, inst uint64) {
	wf.execution().InFlightInsts--
	if wf.execution().InFlightInsts == 0 {
		// The last in-flight instruction finished: close the execution burst
		// as work, so the gap that follows is attributed separately.
		cu.markWfMilestone(wf, tasks.MilestoneKindWork, "execution")
	}
	cu.comp.TaskTracker().EndTask(cu.comp.State.InstTasks[inst])
	delete(cu.comp.State.InstTasks, inst)
	instruction := cu.comp.State.Instructions[inst]
	instruction.ExecutionPending = false
	cu.comp.State.Instructions[inst] = instruction
	cu.releaseInstruction(inst)
}

// beginInstruction starts semantic execution even when task tracking is disabled.
func (cu *ComputeUnit) beginInstruction(wf *Wavefront, inst uint64) {
	description := cu.instruction(inst)
	instruction := cu.comp.State.Instructions[inst]
	instruction.ExecutionPending = true
	cu.comp.State.Instructions[inst] = instruction

	if wf.execution().InFlightInsts == 0 {
		// Issuing after a gap (nothing was in flight): the time since the last
		// milestone was spent waiting to issue this instruction — decode is ~1
		// cycle, so it is dominated by waiting for the exec unit to accept the
		// wave. Attribute it to that unit as a hardware resource.
		cu.markWfMilestone(wf, tasks.MilestoneKindHardwareResource,
			cu.names.units[description.ExeUnit])
	}
	wf.execution().InFlightInsts++

	cu.comp.State.InstTasks[inst] = cu.comp.TaskTracker().StartTask(cu.comp, tasks.StartInfo{
		ParentID: cu.comp.State.WFTasks[wf.UID],
		Kind:     "inst",
		What:     execUnitToString(description.ExeUnit),
		Location: cu.names.units[description.ExeUnit],
		Detail:   InstTaskDetail{Wavefront: wf.UID, Instruction: inst, Format: description.FormatName},
	})
}

func execUnitToString(u insts.ExeUnit) string {
	switch u {
	case insts.ExeUnitVALU:
		return "VALU"
	case insts.ExeUnitScalar:
		return "Scalar"
	case insts.ExeUnitVMem:
		return "VMem"
	case insts.ExeUnitBranch:
		return "Branch"
	case insts.ExeUnitLDS:
		return "LDS"
	case insts.ExeUnitGDS:
		return "GDS"
	case insts.ExeUnitSpecial:
		return "Special"
	}
	panic("unknown exec unit")
}

func (cu *ComputeUnit) wavefrontByID(id uint64) *Wavefront {
	wf := cu.findWavefront(id)
	if wf == nil {
		panic("cu: unknown wavefront ID")
	}
	return wf
}

func (cu *ComputeUnit) findWavefront(id uint64) *Wavefront {
	// ID lookup serves the ISA debugger; execution uses fixed-slot handles.
	for index := range cu.comp.State.Waves {
		state := &cu.comp.State.Waves[index]
		if state.ID == id && id != 0 {
			return &Wavefront{cu: cu, UID: id, handle: makeWaveHandle(index, state.Generation)}
		}
	}
	return nil
}

func (cu *ComputeUnit) startRequest(req messaging.Msg, parent uint64) {
	cu.comp.State.RequestTasks[req.ID] = cu.comp.TaskTracker().StartReqOut(cu.comp, req, parent)
}
func (cu *ComputeUnit) completeRequest(id uint64) {
	cu.comp.TaskTracker().EndReqOut(cu.comp.State.RequestTasks[id])
	delete(cu.comp.State.RequestTasks, id)
}
func (cu *ComputeUnit) completeWGTask(id uint64) {
	cu.comp.TaskTracker().EndReqIn(cu.comp.State.WGTasks[id])
	delete(cu.comp.State.WGTasks, id)
}

func (cu *ComputeUnit) endWaveTask(wf *Wavefront) {
	if task, ok := cu.comp.State.WFTasks[wf.UID]; ok {
		cu.comp.TaskTracker().EndTask(task)
		delete(cu.comp.State.WFTasks, wf.UID)
	}
}

func (cu *ComputeUnit) sendWGCompletionMessage(
	wg *WorkGroup,
) (done bool) {
	if !cu.acePort().CanSend() {
		return false
	}
	mapReq := wg.state().Request
	dispatcher := mapReq.Src

	msg := messaging.Msg{ID: cu.comp.NewID(),
		Src: cu.acePort().AsRemote(),
		Dst: dispatcher,
		Payload: protocol.WGCompletionMsg{RspToIDs: []uint64{mapReq.ID},
			InstructionWindows: wg.state().InstructionTranslation.Touched,
			Timings:            workGroupTimings(wg)}}

	cu.acePort().Send(msg)

	return true
}

// vectorLoadData extracts one lane's loaded data from a response, widening the
// narrow FLAT loads to a full dword.
func vectorLoadData(
	inst *insts.Inst,
	data []byte,
	offset uint64,
	regCount int,
) []byte {
	if inst.FormatType == insts.MUBUF && inst.BufferBytes() <= 2 {
		return insts.Uint32ToBytes(uint32(inst.BufferHalfword(data[offset:])))
	}

	if inst.FormatType == insts.FLAT &&
		(inst.Opcode == 16 || inst.InstName == "flat_load_ubyte") {
		return insts.Uint32ToBytes(uint32(data[offset]))
	}

	if inst.FormatType == insts.FLAT &&
		(inst.Opcode == 18 || inst.InstName == "flat_load_ushort") {
		lo := uint32(data[offset])
		hi := uint32(0)
		if offset+1 < uint64(len(data)) {
			hi = uint32(data[offset+1])
		}
		return insts.Uint32ToBytes(lo | hi<<8)
	}

	end := offset + uint64(4*regCount)
	if end > uint64(len(data)) {
		end = uint64(len(data))
		if offset >= end {
			return nil
		}
	}

	return data[offset:end]
}
