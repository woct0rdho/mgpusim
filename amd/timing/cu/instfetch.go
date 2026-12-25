package cu

import (
	"math"

	"github.com/sarchlab/akita/v5/mem/memprotocol"
	"github.com/sarchlab/akita/v5/mem/vm"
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

	if wf := s.blockFetchCandidate(); wf != nil && s.cu.instMemPort().CanSend() {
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
	now := s.cu.CurrentTime()
	var toFetch *Wavefront

	for _, wfPool := range s.cu.WfPools {
		for _, handle := range wfPool.ids() {
			wf := wfPool.cu.wave(handle)
			if !s.hasFreeBlock(wf) {
				continue
			}

			state := wf.execution()
			if now < state.BlockFetchNotBefore {
				s.cu.comp.TickAt(state.BlockFetchNotBefore)
				continue
			}
			if s.cu.comp.Spec.ArchitectureType == arch.RDNA35 &&
				s.cu.waveHasFetchInFlight(wf) {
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

	// Once the stream has issued anything, the blocks before the end of the
	// last issued instruction are free. The PC only seeds an empty stream: a
	// taken branch writes its target into the PC before it redirects the
	// stream, and that target frees nothing.
	blockSize := s.cu.fetchUnitByteSize()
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

// sendBlockFetch requests the next block of the wavefront's fetch stream.
func (s *SchedulerImpl) sendBlockFetch(wf *Wavefront) {
	state := wf.execution()
	blockSize := s.cu.fetchUnitByteSize()
	addr := s.nextBlockPC(wf)
	if state.NextFetchPC == 0 && len(state.InstBuffer) == 0 {
		state.InstBufferStartPC = addr
	}

	if data, ok := s.cu.frontBufferLookup(wf, addr); ok {
		waiting := !s.cu.hasInstructionReady(wf)
		if state.NextFetchPC == 0 && len(state.InstBuffer) == 0 {
			state.InstBufferStartPC = addr
		}
		if len(state.InstBuffer) == 0 {
			state.InstBufferStartPC = addr
			state.InstBuffer = append(state.InstBuffer, data...)
		} else if addr == state.InstBufferStartPC+uint64(len(state.InstBuffer)) {
			state.InstBuffer = append(state.InstBuffer, data...)
		} else if wf.PC() >= addr && wf.PC() < addr+uint64(len(data)) {
			state.InstBufferStartPC = addr
			state.InstBuffer = append(state.InstBuffer[:0], data...)
		}
		if s.cu.FrontendStateTracker != nil {
			s.cu.FrontendStateTracker.RecordFetchedBytes(len(data))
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
			}
			s.cu.comp.TickAt(hold)
		}
		return
	}
	s.sendInstFetch(wf, addr, blockSize, false)
	if s.cu.FrontendStateTracker != nil {
		s.cu.FrontendStateTracker.RecordFetchRequest()
	}

	state.NextFetchPC = addr + blockSize
	state.BlockFetchNotBefore = s.cu.comp.Spec.Freq.NCyclesLater(
		s.cu.comp.Spec.InstBlockFetchCycles, s.cu.CurrentTime())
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
			state.PrefetchPC = addr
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

// frontBufferLineLimit is the per-SIMD front buffer capacity in 128 B blocks.
// A 4 KiB buffer holds the 3.5 KiB probe loops without touching L1I; the
// 4 KiB loop crosses one line and streams through L1I.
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

func (cu *ComputeUnit) frontBufferLookup(
	wf *Wavefront, addr uint64,
) ([]byte, bool) {
	if cu.comp.Spec.ArchitectureType != arch.RDNA35 {
		return nil, false
	}
	fb := cu.frontBuffer(wf.execution().SIMDID)
	if fb == nil {
		return nil, false
	}
	pid := wf.PID()
	for i := range fb.Lines {
		line := &fb.Lines[i]
		if line.PID != pid || line.Address != addr {
			continue
		}
		data := line.Data
		if i != len(fb.Lines)-1 {
			copy(fb.Lines[i:], fb.Lines[i+1:])
			fb.Lines[len(fb.Lines)-1] = FrontBufferLine{
				PID: pid, Address: addr, Data: data,
			}
		}
		return data, true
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
	pid := wf.PID()
	copyData := append([]byte(nil), data...)
	for i := range fb.Lines {
		if fb.Lines[i].PID == pid && fb.Lines[i].Address == addr {
			fb.Lines[i].Data = copyData
			if i != len(fb.Lines)-1 {
				copy(fb.Lines[i:], fb.Lines[i+1:])
				fb.Lines[len(fb.Lines)-1] = FrontBufferLine{
					PID: pid, Address: addr, Data: copyData,
				}
			}
			return
		}
	}
	if len(fb.Lines) >= frontBufferLineLimit {
		copy(fb.Lines, fb.Lines[1:])
		fb.Lines = fb.Lines[:frontBufferLineLimit-1]
	}
	fb.Lines = append(fb.Lines, FrontBufferLine{
		PID: pid, Address: addr, Data: copyData,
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
