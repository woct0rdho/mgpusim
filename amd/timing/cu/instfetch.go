package cu

import (
	"math"

	"github.com/sarchlab/akita/v5/mem/memprotocol"
	"github.com/sarchlab/akita/v5/mem/vm"
	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/akita/v5/sim/timing"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

// doBlockFetch runs instruction fetch with block fetch (Spec.InstBlockByteSize).
// In one cycle the compute unit requests at most one block into a
// wavefront's instruction buffer and reads at most one line ahead into the
// instruction cache. Prefetches use their own port, so that their responses,
// which are dropped, do not hold up the in-order return of the blocks.
const frontBufferHitCycles = 4

func (s *SchedulerImpl) doBlockFetch() bool {
	madeProgress := false

	if s.cu.comp.Spec.ArchitectureType == arch.RDNA35 {
		// Each SIMD has its own front-end fetch stream; the shared L1I cache
		// accepts up to four requests per cycle.
		for _, pool := range s.cu.WfPools {
			if wf := s.blockFetchCandidateInPool(pool); wf != nil &&
				s.cu.instMemPort().CanSend() {
				s.sendBlockFetch(wf)
				madeProgress = true
			}
		}
		if s.cu.comp.Spec.InstPrefetchLines > 0 {
			madeProgress = s.doRDNA35InstPreload() || madeProgress
		}
		return madeProgress
	}

	if wf := s.blockFetchCandidate(); wf != nil &&
		s.cu.instMemPort().CanSend() {
		s.sendBlockFetch(wf)
		madeProgress = true
	}

	if s.cu.comp.Spec.InstPrefetchLines > 0 && s.cu.instPrefetchPort().CanSend() {
		if wf, addr, ok := s.prefetchCandidate(); ok {
			line := s.cu.instLineByteSize()
			s.sendInstFetch(wf, addr, line, true)
			wf.execution().PrefetchPC = addr + line
			madeProgress = true
		}
	}

	return madeProgress
}

// blockFetchCandidate returns the wavefront that requests a block in this
// cycle, of those with a free buffer block. A redirected fetch stream goes
// first: one that has requested nothing yet, which is the target of a taken
// branch or the start of a new wavefront, and which its wavefront cannot issue
// without. The streams that only read ahead come after. Within either class
// the oldest wavefront goes first. A wavefront held back only by the least
// time between its block requests wakes the compute unit when that time is up.
func (s *SchedulerImpl) blockFetchCandidate() *Wavefront {
	var toFetch *Wavefront
	for _, pool := range s.cu.WfPools {
		wf := s.blockFetchCandidateInPool(pool)
		if wf != nil && (toFetch == nil || fetchesBlockBefore(wf, toFetch)) {
			toFetch = wf
		}
	}
	return toFetch
}

func (s *SchedulerImpl) blockFetchCandidateInPool(
	wfPool *WavefrontPool,
) *Wavefront {
	now := s.cu.CurrentTime()
	var toFetch *Wavefront

	{
		for _, handle := range wfPool.ids() {
			wf := wfPool.cu.wave(handle)
			if !s.hasFreeBlock(wf) {
				continue
			}

			state := wf.execution()
			if now < state.LaunchReadyAt {
				s.cu.comp.TickAt(state.LaunchReadyAt)
				continue
			}
			if now < state.BlockFetchNotBefore {
				s.cu.comp.TickAt(state.BlockFetchNotBefore)
				continue
			}
			if s.cu.comp.Spec.InstructionTranslation.PageBits != 0 && !s.translationReady(wf) {
				continue
			}

			if toFetch == nil || fetchesBlockBefore(wf, toFetch) {
				toFetch = wf
			}
		}
	}

	return toFetch
}

// fetchesBlockBefore reports whether wavefront a requests its next block
// before wavefront b when both have a free buffer block: a redirected fetch
// stream before one that reads ahead, then the older wavefront.
func fetchesBlockBefore(a, b *Wavefront) bool {
	if ra, rb := isRedirectedStream(a), isRedirectedStream(b); ra != rb {
		return ra
	}
	if a.execution().LastFetchTime != b.execution().LastFetchTime {
		return a.execution().LastFetchTime < b.execution().LastFetchTime
	}

	return a.UID < b.UID
}

// isRedirectedStream reports whether the wavefront's fetch stream has
// requested nothing yet: it starts at the wavefront's PC, the target of a
// taken branch or the first instruction of a new wavefront.
func isRedirectedStream(wf *Wavefront) bool {
	return wf.execution().NextFetchPC == 0
}

// hasFreeBlock reports whether the wavefront's instruction buffer has a free
// block for the next block of its fetch stream. A block is taken from when it
// is requested until the wavefront issues the instruction holding its last
// byte.
func (s *SchedulerImpl) hasFreeBlock(wf *Wavefront) bool {
	state := wf.execution()
	if wf.state().StopFetch || state.State == wavefront.WfCompleted {
		return false
	}

	next := s.nextBlockPC(wf)
	if codeEnd, known := codeEnd(wf); known && next >= codeEnd {
		return false
	}

	blockSize := s.cu.fetchUnitByteSize()
	if s.cu.comp.Spec.ArchitectureType == arch.RDNA35 && blockSize > 0 {
		// The gfx1151 wave buffer is a 4-block sliding window: one current
		// block, one demand-lookahead block, and the remaining two blocks
		// retained behind PC. S_SET_INST_PREFETCH_DISTANCE controls the
		// behind-PC retention partition; additional block lookahead does not
		// reduce serialized line-fill latency on large sequential streams.
		pcBlock := wf.PC() &^ (blockSize - 1)
		maxBlock := pcBlock + blockSize
		return next <= maxBlock
	}

	// Once the stream has issued anything, the blocks before the end of the
	// last issued instruction are free. The PC only seeds an empty stream: a
	// taken branch writes its target into the PC before it redirects the
	// stream, and that target frees nothing.
	issued := state.IssuedEnd
	if issued == 0 {
		issued = wf.PC()
	}
	firstTaken := issued &^ (blockSize - 1)

	return next-firstTaken < uint64(s.cu.comp.Spec.InstBufByteSize)
}

// nextBlockPC returns the address of the next block the wavefront requests in
// its fetch stream: the block holding the PC when the stream has requested
// nothing yet.
func (s *SchedulerImpl) nextBlockPC(wf *Wavefront) uint64 {
	if isRedirectedStream(wf) {
		return wf.PC() &^ (s.cu.fetchUnitByteSize() - 1)
	}

	return wf.execution().NextFetchPC
}

// sendFrontBufferBlockFetch appends a synchronous per-SIMD front-buffer hit
// to the wave's instruction buffer or keeps it as a pending lookahead block.
func (s *SchedulerImpl) sendFrontBufferBlockFetch(
	wf *Wavefront, addr, blockSize uint64, data []byte,
) {
	state := wf.execution()
	waiting := !s.cu.hasInstructionReady(wf)
	if state.NextFetchPC == 0 && len(state.InstBuffer) == 0 {
		state.InstBufferStartPC = addr
	}
	appended := false
	if len(state.InstBuffer) == 0 && addr == state.InstBufferStartPC {
		state.InstBuffer = append(state.InstBuffer, data...)
		appended = true
	} else if addr == state.InstBufferStartPC+uint64(len(state.InstBuffer)) {
		state.InstBuffer = append(state.InstBuffer, data...)
		appended = true
	} else if wf.PC() >= addr && wf.PC() < addr+uint64(len(data)) {
		state.InstBufferStartPC = addr
		state.InstBuffer = append(state.InstBuffer[:0], data...)
		appended = true
	} else if addr >= state.InstBufferStartPC {
		s.cu.storePendingInstBlockRaw(wf, addr, data, state.FetchEpoch)
	}
	if appended {
		if s.cu.FrontendStateTracker != nil {
			s.cu.FrontendStateTracker.RecordFetchedBytes(len(data))
		}
		s.cu.drainPendingInstBlocks(wf)
	}
	state.LastFetchTime = s.cu.CurrentTime()
	state.NextFetchPC = addr + blockSize
	state.BlockFetchNotBefore = s.cu.CurrentTime()
	if waiting {
		hold := s.cu.comp.Spec.Freq.NCyclesLater(
			frontBufferHitCycles, s.cu.CurrentTime())
		if state.BranchRedirectNotBefore > hold {
			hold = state.BranchRedirectNotBefore
		} else {
			state.BranchRedirectNotBefore = hold
			state.FetchWaitNotBefore = 0
		}
		s.cu.comp.TickAt(hold)
	}
}

// sendBlockFetch requests the next block of the wavefront's fetch stream.
func (s *SchedulerImpl) sendBlockFetch(wf *Wavefront) {
	state := wf.execution()
	blockSize := s.cu.fetchUnitByteSize()
	addr := s.nextBlockPC(wf)
	if state.NextFetchPC == 0 && len(state.InstBuffer) == 0 {
		state.InstBufferStartPC = addr
	}

	if data, ok := s.cu.frontBufferLookup(wf, addr); ok {
		s.sendFrontBufferBlockFetch(wf, addr, blockSize, data)
		return
	}

	if s.cu.comp.Spec.ArchitectureType != arch.RDNA35 {
		s.sendInstFetch(wf, addr, blockSize, false)
		if s.cu.FrontendStateTracker != nil {
			s.cu.FrontendStateTracker.RecordFetchRequest()
		}
		state.NextFetchPC = addr + blockSize
		state.BlockFetchNotBefore = s.cu.comp.Spec.Freq.NCyclesLater(
			s.cu.comp.Spec.InstBlockFetchCycles, s.cu.CurrentTime())
		return
	}

	lineSize := s.cu.instLineByteSize()
	lineBase := addr &^ (lineSize - 1)
	if s.cu.hasPendingFetchLine(wf, lineBase) {
		s.queueCoalescedBlockFetch(wf, addr, lineBase, lineSize)
		state.LastFetchTime = s.cu.CurrentTime()
		state.NextFetchPC = addr + blockSize
		state.BlockFetchNotBefore = s.cu.CurrentTime()
		return
	}

	s.sendBlockLineFetch(wf, addr, lineBase, lineSize)
	if s.cu.FrontendStateTracker != nil {
		s.cu.FrontendStateTracker.RecordFetchRequest()
	}

	state.NextFetchPC = addr + blockSize
	state.BlockFetchNotBefore = s.cu.comp.Spec.Freq.NCyclesLater(
		s.cu.comp.Spec.InstBlockFetchCycles, s.cu.CurrentTime())
}

// armRDNA35InstPreload configures the WGP's asynchronous L0I preload stream
// from AMDHSA GFX11 COMPUTE_PGM_RSRC3.INST_PREF_SIZE (bits [9:4], 0..63 lines).
func (cu *ComputeUnit) armRDNA35InstPreload(wf *Wavefront) {
	if wf == nil {
		return
	}
	co := &cu.comp.State.Groups[wf.state().Group].Raw.CodeObject
	if !co.Present || !co.HasMeta {
		return
	}
	prefLines := uint64((co.Meta.ComputePgmRsrc3 >> 4) & 0x3F)
	if prefLines == 0 {
		return
	}
	lineSize := cu.instLineByteSize()
	entryLine := wf.PC() &^ (lineSize - 1)
	pid := wf.PID()
	st := &cu.comp.State.InstPreload
	if st.LastEntryPID == pid && st.LastEntryLine == entryLine {
		return
	}
	endLine := entryLine + prefLines*lineSize
	if end, known := codeEnd(wf); known && end > entryLine {
		alignedEnd := (end + lineSize - 1) &^ (lineSize - 1)
		if alignedEnd < endLine {
			endLine = alignedEnd
		}
	}
	*st = InstPreloadState{
		PID:           pid,
		NextLine:      entryLine,
		EndLine:       endLine,
		LastEntryPID:  pid,
		LastEntryLine: entryLine,
	}
}

func (s *SchedulerImpl) doRDNA35InstPreload() bool {
	st := &s.cu.comp.State.InstPreload
	if st.NextLine >= st.EndLine {
		return false
	}
	lineSize := s.cu.instLineByteSize()
	madeProgress := false
	for st.NextLine < st.EndLine {
		if !s.cu.instPrefetchPort().CanSend() {
			break
		}
		line := st.NextLine
		st.NextLine += lineSize
		if s.cu.lineInFlight(st.PID, line) {
			continue
		}
		s.sendInstPreloadLine(st.PID, line, lineSize)
		madeProgress = true
		break
	}
	if st.NextLine < st.EndLine {
		s.cu.comp.TickLater()
	}
	return madeProgress
}

func (s *SchedulerImpl) sendInstPreloadLine(pid vm.PID, line, lineSize uint64) {
	port := s.cu.instPrefetchPort()
	req := messaging.Msg{
		ID:  s.cu.comp.NewID(),
		Src: port.AsRemote(),
		Dst: s.cu.comp.Spec.InstPrefetchMem,
		Payload: memprotocol.ReadReq{
			Address:        line,
			AccessByteSize: lineSize,
			PID:            pid,
		},
	}
	s.cu.startRequest(req, 0)
	port.Send(req)
	s.cu.comp.State.InstFetch = append(s.cu.comp.State.InstFetch, FetchState{
		Req:      req,
		Address:  line,
		PID:      pid,
		Prefetch: true,
	})
}

// prefetchAheadBlocks returns the number of 64 B blocks the wave requests
// ahead of its current PC. Prefetch mode 0 is the hardware default observed on
// the loop probe and behaves like one line ahead.
func (cu *ComputeUnit) prefetchAheadBlocks(wf *Wavefront) int {
	pf := wf.execution().PrefetchDistance
	if pf < 1 || pf > 3 {
		pf = 1
	}
	return pf
}

func (cu *ComputeUnit) hasPendingFetchLine(wf *Wavefront, lineBase uint64) bool {
	pid := wf.PID()
	for _, info := range cu.comp.State.InstFetch {
		if !info.Prefetch && !info.Coalesced && info.Line == lineBase &&
			info.PID == pid && info.SIMD == wf.execution().SIMDID &&
			info.WF != wf.handle {
			return true
		}
	}
	return false
}

func (s *SchedulerImpl) queueCoalescedBlockFetch(
	wf *Wavefront, blockAddr, lineBase, lineSize uint64,
) {
	req := messaging.Msg{Payload: memprotocol.ReadReq{
		Address: lineBase, AccessByteSize: lineSize, PID: wf.PID()}}
	info := new(InstFetchReqInfo)
	info.Req = req
	info.Address = blockAddr
	info.Line = lineBase
	info.PID = wf.PID()
	info.SIMD = wf.execution().SIMDID
	info.Coalesced = true
	info.Epoch = wf.execution().FetchEpoch
	info.Wavefront = wf
	wf.execution().IsFetching = true
	s.cu.comp.State.InstFetch = append(s.cu.comp.State.InstFetch, s.cu.fetchState(info))
}

// prefetchCandidate returns a wavefront and the line it reads ahead into the
// instruction cache in this cycle, if any: of the wavefronts with a line left
// to prefetch, the one that has waited longest for an instruction fetch.
func (s *SchedulerImpl) prefetchCandidate() (*Wavefront, uint64, bool) {
	oldestTime := timing.VTimeInPicoSec(math.MaxUint64)
	var toFetch *Wavefront
	var toFetchAddr uint64

	for _, wfPool := range s.cu.WfPools {
		for _, handle := range wfPool.ids() {
			wf := wfPool.cu.wave(handle)
			addr, ok := s.nextPrefetchLine(wf)
			if !ok {
				continue
			}

			if wf.execution().LastFetchTime < oldestTime {
				toFetch = wf
				toFetchAddr = addr
				oldestTime = wf.execution().LastFetchTime
			}
		}
	}

	return toFetch, toFetchAddr, toFetch != nil
}

// nextPrefetchLine returns the next line the wavefront reads ahead into the
// instruction cache. The wavefront reads up to Spec.InstPrefetchLines lines
// past the line of the next block it requests, never past the end of its
// code. It skips the lines that the compute unit has a request in flight for
// and records them as read.
func (s *SchedulerImpl) nextPrefetchLine(wf *Wavefront) (uint64, bool) {
	state := wf.execution()
	if wf.state().StopFetch || state.State == wavefront.WfCompleted || !knowsCodeEnd(wf) {
		return 0, false
	}

	codeEnd, _ := codeEnd(wf)
	line := s.cu.instLineByteSize()
	limit := wf.execution().PrefetchDistance
	if limit <= 0 {
		limit = s.cu.comp.Spec.InstPrefetchLines
	}
	if limit > s.cu.comp.Spec.InstPrefetchLines {
		limit = s.cu.comp.Spec.InstPrefetchLines
	}
	demandLine := s.nextBlockPC(wf) &^ (line - 1)
	last := demandLine + uint64(limit)*line

	addr := max(state.PrefetchPC, demandLine+line)
	for ; addr <= last && addr < codeEnd; addr += line {
		if !s.cu.lineInFlight(wf.PID(), addr) {
			state.PrefetchPC = addr + line
			return addr, true
		}
	}

	state.PrefetchPC = addr

	return 0, false
}

// instLineByteSize is the size of a line of the instruction cache, which
// prefetches read whole.
func (cu *ComputeUnit) instLineByteSize() uint64 {
	return 1 << cu.comp.Spec.Log2CachelineSize
}

// lineInFlight reports whether the compute unit has an instruction-memory
// request in flight that reads the line in the address space of the process.
func (cu *ComputeUnit) lineInFlight(pid vm.PID, line uint64) bool {
	lineSize := cu.instLineByteSize()
	for _, info := range cu.comp.State.InstFetch {
		read := info.Req.Payload.(memprotocol.ReadReq)
		if read.PID == pid && info.Address&^(lineSize-1) == line {
			return true
		}
	}

	return false
}

// frontBufferLineLimit is the per-SIMD front buffer capacity in 128 B L1I
// lines (4 KiB, FIFO replacement). Hardware sweeps show 3584 B (29 aligned
// lines) fits with zero L1I traffic while 4096 B (33 aligned lines) overflows
// on every iteration across both single-wave (0x01) and dual-wave (0x11/0xff).
const frontBufferLineLimit = 32

func (cu *ComputeUnit) frontBuffer(simd int) *FrontBufferState {
	if simd < 0 {
		return nil
	}
	for len(cu.comp.State.FrontBuffers) <= simd {
		cu.comp.State.FrontBuffers = append(cu.comp.State.FrontBuffers, FrontBufferState{})
	}
	return &cu.comp.State.FrontBuffers[simd]
}

func (cu *ComputeUnit) frontBufferHasAddr(wf *Wavefront, addr uint64) bool {
	if cu.comp.Spec.ArchitectureType != arch.RDNA35 {
		return false
	}
	fb := cu.frontBuffer(wf.execution().SIMDID)
	if fb == nil {
		return false
	}
	lineBase := addr &^ (cu.instLineByteSize() - 1)
	pid := wf.PID()
	for i := range fb.Lines {
		if fb.Lines[i].PID == pid && fb.Lines[i].Address == lineBase {
			return true
		}
	}
	return false
}

func (cu *ComputeUnit) frontBufferLookup(
	wf *Wavefront, blockAddr uint64,
) ([]byte, bool) {
	if cu.comp.Spec.ArchitectureType != arch.RDNA35 {
		return nil, false
	}
	fb := cu.frontBuffer(wf.execution().SIMDID)
	if fb == nil {
		return nil, false
	}
	lineSize := cu.instLineByteSize()
	lineBase := blockAddr &^ (lineSize - 1)
	offset := blockAddr - lineBase
	blockSize := cu.fetchUnitByteSize()
	pid := wf.PID()
	for i := range fb.Lines {
		line := &fb.Lines[i]
		if line.PID != pid || line.Address != lineBase {
			continue
		}
		lineData := line.Data
		if offset+blockSize > uint64(len(lineData)) {
			return nil, false
		}
		return lineData[offset : offset+blockSize], true
	}
	return nil, false
}

func (cu *ComputeUnit) frontBufferInsert(
	wf *Wavefront, addr uint64, data []byte,
) {
	if cu.comp.Spec.ArchitectureType != arch.RDNA35 {
		return
	}
	fb := cu.frontBuffer(wf.execution().SIMDID)
	if fb == nil || len(data) == 0 {
		return
	}
	lineSize := cu.instLineByteSize()
	lineBase := addr &^ (lineSize - 1)
	pid := wf.PID()
	copyData := append([]byte(nil), data...)
	for i := range fb.Lines {
		if fb.Lines[i].PID == pid && fb.Lines[i].Address == lineBase {
			fb.Lines[i].Data = copyData
			return
		}
	}
	if len(fb.Lines) >= frontBufferLineLimit {
		copy(fb.Lines, fb.Lines[1:])
		fb.Lines = fb.Lines[:frontBufferLineLimit-1]
	}
	fb.Lines = append(fb.Lines, FrontBufferLine{
		PID: pid, Address: lineBase, Data: copyData,
	})
}

func (cu *ComputeUnit) waveHasFetchInFlight(wf *Wavefront) bool {
	epoch := wf.execution().FetchEpoch
	for _, info := range cu.comp.State.InstFetch {
		if info.WF == wf.handle && info.Epoch == epoch {
			return true
		}
	}
	return false
}
