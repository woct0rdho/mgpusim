// Package lineadapter splits whole cache-line fills and writebacks into
// lower-cache accesses and rejoins their responses in address order.
package lineadapter

import (
	"slices"

	"github.com/sarchlab/akita/v5/mem"
	"github.com/sarchlab/akita/v5/mem/memprotocol"
	"github.com/sarchlab/akita/v5/mem/vm"
	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/akita/v5/sim/modeling/ticking"
	"github.com/sarchlab/akita/v5/sim/timing"
	"github.com/sarchlab/mgpusim/v5/amd/timing/xcd"
)

type Spec struct {
	Freq           timing.Freq `json:"freq"`
	LowerLineBytes int         `json:"lower_line_bytes"`
	// LowerMemory selects the memory channel independently for each fragment.
	LowerMemory    mem.AddressMapper    `json:"lower_memory"`
	Destination    messaging.RemotePort `json:"destination"`
	Width          int                  `json:"width"`
	// WriteWidth optionally caps WriteReq issues per cycle below Width while
	// keeping ReadReq and DataReadyRsp at Width (e.g. a per-SA GL1->GL2 link
	// with 256 B/cy read return and 128 B/cy write bandwidth). Zero defaults
	// to Width. When WriteSectorBytes > 0, WriteWidth counts dirty sectors of
	// size WriteSectorBytes per cycle (so a 128 B full-line store costs 2
	// sectors while a 32 B partial-line store in one 64 B sector costs 1).
	WriteWidth       int `json:"write_width,omitempty"`
	WriteSectorBytes int `json:"write_sector_bytes,omitempty"`
	MaxOutstanding int                  `json:"max_outstanding"`
	// CombineWrites keeps at most one write in flight to each lower line. A
	// write that arrives while an earlier write to its lower line is
	// unanswered joins the waiting write of that line: its dirty bytes go over
	// the earlier ones and the dirty masks are joined. The waiting write
	// leaves when the write in flight is answered, and every request in it is
	// answered only after the lower memory has answered that combined write.
	// A fill stays behind a write to its lower line that has not left yet.
	// Accesses to other lines, and a line that a single request writes, are
	// forwarded as without the option. A combined write that leaves counts
	// against Width like a fragment taken from Top in that cycle.
	CombineWrites bool `json:"combine_writes"`
	// A nonzero beat size serializes a write on a single-lane link (or, when
	// paired with ReadBeatBytes > 0, serializes the write channel independently
	// of the read channel on a full-duplex link).
	WriteBeatBytes int `json:"write_beat_bytes"`
	// MinWriteCycles optionally enforces a minimum cycle interval per WriteReq
	// on a single-lane link (e.g. 2 cycles per write-evict on a GL1 bank),
	// regardless of whether the write is partial or full-line.
	MinWriteCycles int `json:"min_write_cycles,omitempty"`
	// ReadBeatBytes optionally serializes reads on an independent read channel
	// (e.g. a full-duplex 64 B/SCLK-cy GL2<->GCEA link with Width=2,
	// ReadBeatBytes=64, WriteBeatBytes=64).
	ReadBeatBytes int `json:"read_beat_bytes,omitempty"`
	// WriteHeaderCycles optionally charges command/header cycles on the write
	// channel once per incoming WriteReq after its final dirty fragment leaves
	// (e.g. 1 FCLK header cycle + 2x64 B data beats = 3 FCLK cy per 128 B GL2
	// writeback on the GCEA->SDF link), without blocking reads.
	WriteHeaderCycles int `json:"write_header_cycles,omitempty"`
	// SkipCleanWriteFragments skips emitting lower fragments of a masked
	// WriteReq whose DirtyMask slice contains no dirty bytes.
	SkipCleanWriteFragments bool `json:"skip_clean_write_fragments,omitempty"`
	// Latency adds a fixed pipelined response delay in cycles at Spec.Freq
	// (0 disables extra delay). Used to model SCLK-domain fabric crossings
	// (e.g., GL2->GCEA/SDF or GLC L0V+GL1 miss traversal) at full bandwidth.
	Latency int `json:"latency,omitempty"`
	// PairPrefetchHitLatency enables RDNA 3.5 SQC->GL1 256 B (even+odd) line
	// pair prefetch on aligned ReadReqs of size LowerLineBytes: fetching an
	// even line prefetches its paired odd line within the same 4 KiB page into
	// a small FIFO buffer and serves subsequent odd-line misses at
	// PairPrefetchHitLatency cycles instead of Latency + lower-tier miss.
	PairPrefetchHitLatency int `json:"pair_prefetch_hit_latency,omitempty"`
	// ForceNonTemporal marks every outgoing ReadReq as non-temporal when an
	// upstream address translator does not preserve ReadReq.NonTemporal.
	ForceNonTemporal bool `json:"force_non_temporal,omitempty"`
}

func DefaultSpec() Spec {
	return Spec{Freq: timing.GHz, LowerLineBytes: 64, Width: 64, MaxOutstanding: 1024}
}

type parentRequest struct {
	RecvTaskID uint64
	Src        messaging.RemotePort
	Remaining  int
	Data       []byte
}

type fragment struct {
	Address    uint64
	Written    bool
	SendTaskID uint64
	ParentID   uint64
	Offset     int
	Size       int
}

// combinedWrite is the waiting write of a lower line: the data of the line
// with the dirty bytes of every write fragment that joined it, in the order
// they arrived.
type combinedWrite struct {
	PID       vm.PID
	Data      []byte
	DirtyMask []bool
	Members   []fragment
}

// combinedGroup is a combined write in flight and the fragments it carries
// that are still to be completed. Answered is set when the lower memory has
// answered the write and its first fragment is completed.
type combinedGroup struct {
	Line       uint64
	SendTaskID uint64
	Answered   bool
	Members    []fragment
}

// delayedResponse holds a completed response waiting for Spec.Latency cycles
// before leaving Top. Uses plain serializable fields for checkpoint support.
type delayedResponse struct {
	RspTo      uint64
	Dst        messaging.RemotePort
	ReadyCycle uint64
	IsRead     bool
	Data       []byte
	RecvTaskID uint64
}

type pairPrefetchLine struct {
	PID        vm.PID
	Address    uint64
	ReadyCycle uint64
	Data       []byte
}

type pairPrefetchWaiter struct {
	RspTo         uint64
	Dst           messaging.RemotePort
	MinReadyCycle uint64
	RecvTaskID    uint64
}

type pairPrefetchPending struct {
	ReqID   uint64
	PID     vm.PID
	Address uint64
	Size    int
	Waiters []pairPrefetchWaiter
}

const pairPrefetchCapacity = 16

type State struct {
	// The partially issued request stays at Top until its final fragment is sent.
	NextOffset          int
	WriteBeatsLeft      int
	ReadBeatsLeft       int
	ReturnBeatsLeft     int
	ReadQueue           []messaging.Msg
	WriteQueue          []messaging.Msg
	ReadNextOffset      int
	WriteNextOffset     int
	Parents             map[uint64]parentRequest
	Fragments           map[uint64]fragment
	DelayedResponses    []delayedResponse
	PairPrefetchLines   []pairPrefetchLine
	PairPrefetchPending []pairPrefetchPending

	// The fields below are used with Spec.CombineWrites. WriteInFlight maps a
	// lower line to the unanswered write that was sent to it. Waiting holds
	// the combined write of such a line. Ready lists the lines whose combined
	// write can leave, in the order in which their writes in flight were
	// answered. Combined maps a combined write in flight to its fragments.
	// Every entry belongs to a fragment of one of the at most
	// Spec.MaxOutstanding requests in Parents.
	WriteInFlight map[uint64]uint64
	Waiting       map[uint64]combinedWrite
	Ready         []uint64
	Combined      map[uint64]combinedGroup
}

type Resources struct{ XCDDirectory *xcd.Directory }
type Ports struct {
	Top    messaging.Port `akita:"role=github.com/sarchlab/akita/v5/mem/memprotocol.responder"`
	Bottom messaging.Port `akita:"role=github.com/sarchlab/akita/v5/mem/memprotocol.requester"`
}
type Comp = ticking.Component[Spec, State, Resources, Ports, Middlewares]
type Middlewares struct{ Forward *forwarder }
type forwarder struct{ c *Comp }

func (m *Middlewares) Initialize(c *Comp) {
	if c.Spec.WriteBeatBytes < 0 || c.Spec.ReadBeatBytes < 0 || c.Spec.WriteHeaderCycles < 0 ||
		c.Spec.MinWriteCycles < 0 || c.Spec.PairPrefetchHitLatency < 0 {
		panic("lineadapter: beat, header, and latency cycles must be non-negative")
	}
	if c.Spec.ReadBeatBytes > 0 && c.Spec.CombineWrites {
		panic("lineadapter: read beats cannot be combined with CombineWrites")
	}
	if c.Spec.WriteBeatBytes > 0 && c.Spec.ReadBeatBytes == 0 && (c.Spec.Width != 1 || c.Spec.CombineWrites) {
		panic("write beats require a single non-combining link")
	}
	if c.Spec.MinWriteCycles > 1 && c.Spec.CombineWrites {
		panic("lineadapter: MinWriteCycles cannot be combined with CombineWrites")
	}
	if c.Spec.LowerLineBytes <= 0 || c.Spec.Width <= 0 || c.Spec.MaxOutstanding <= 0 {
		panic("invalid line adapter configuration")
	}
	if len(c.Spec.LowerMemory.Destinations) > 0 {
		if err := c.Spec.LowerMemory.Validate(); err != nil || c.Spec.Destination != "" {
			panic("lineadapter: invalid lower memory routing")
		}
		// A combined write goes where the fragments of its lower line go.
		if c.Spec.CombineWrites && spansDestinations(c.Spec.LowerMemory, uint64(c.Spec.LowerLineBytes)) {
			panic("lineadapter: a lower line spans two destinations")
		}
	} else if c.Spec.Destination == "" {
		panic("lineadapter: destination required")
	}
	m.Forward = &forwarder{c}
}

// spansDestinations reports whether two bytes of one lower line can have
// different routes: a stripe of several destinations ends inside a line, or a
// bound of the range beyond which requests go to the fallback lies inside one.
func spansDestinations(routes mem.AddressMapper, lower uint64) bool {
	if len(routes.Destinations) > 1 && routes.InterleavingSize%lower != 0 {
		return true
	}
	return routes.RangeHigh != 0 && (routes.RangeLow%lower != 0 || routes.RangeHigh%lower != 0)
}
func (m *forwarder) Handle(timing.Event) bool { return m.Tick() }
func (m *forwarder) Tick() bool {
	progress := false
	if m.c.State.ReturnBeatsLeft > 0 {
		m.c.State.ReturnBeatsLeft--
		progress = true
	} else {
		for i := 0; i < m.c.Spec.Width && m.drainDelayed(); i++ {
			progress = true
			if m.c.State.ReturnBeatsLeft > 0 {
				break
			}
		}
	}
	respLimit := m.c.Spec.Width
	if m.c.Spec.ReadBeatBytes > 0 {
		respLimit = 1
	}
	for i := 0; i < respLimit && m.respond(); i++ {
		progress = true
	}
	independentChannels := m.c.Spec.ReadBeatBytes > 0 || m.c.Spec.WriteHeaderCycles > 0
	if independentChannels {
		progress = m.tickIndependent() || progress
		m.scheduleNextDelayed()
		return progress
	}
	writeBlocked := false
	if m.c.State.WriteBeatsLeft > 0 {
		m.c.State.WriteBeatsLeft--
		writeBlocked = true
		progress = true
		if m.c.Spec.Width == 1 {
			m.scheduleNextDelayed()
			return true
		}
	}
	progress = m.tickShared(writeBlocked) || progress
	m.scheduleNextDelayed()
	return progress
}

func (m *forwarder) tickShared(writeBlocked bool) bool {
	// Combined writes and the fragments of the requests at Top share Width. A
	// combined write leaves before the requests still at Top, so a fill at
	// Top follows the write it waited for. When WriteWidth > 0 && < Width,
	// writes are capped at WriteWidth per cycle while reads use up to Width.
	progress := false
	issued := 0
	writesIssued := 0
	writeLimit := m.c.Spec.Width
	if m.c.Spec.WriteWidth > 0 && m.c.Spec.WriteWidth < writeLimit {
		writeLimit = m.c.Spec.WriteWidth
	}
	for ; issued < m.c.Spec.Width && writesIssued < writeLimit &&
		!writeBlocked && m.c.State.WriteBeatsLeft == 0 && m.sendCombined(); issued++ {
		writesIssued++
		progress = true
	}
	for ; issued < m.c.Spec.Width; issued++ {
		isWrite, writeCost := m.nextTopWriteInfo()
		if isWrite && (writeBlocked || m.c.State.WriteBeatsLeft > 0 ||
			(writesIssued > 0 && writesIssued+writeCost > writeLimit)) {
			break
		}
		if !m.issue() {
			break
		}
		if isWrite {
			writesIssued += writeCost
		}
		progress = true
	}
	return progress
}

func (m *forwarder) tickIndependent() bool {
	c := m.c
	s := &c.State
	progress := false

	qCap := max(c.Spec.Width*4, 16)
	for i := 0; i < max(c.Spec.Width*2, 4); i++ {
		req, ok := c.Ports.Top.PeekIncoming()
		if !ok {
			break
		}
		if _, isWrite := req.Payload.(memprotocol.WriteReq); isWrite {
			if len(s.WriteQueue) >= qCap {
				break
			}
			c.Ports.Top.RetrieveIncoming()
			s.WriteQueue = append(s.WriteQueue, req)
			progress = true
		} else {
			if len(s.ReadQueue) >= qCap {
				break
			}
			c.Ports.Top.RetrieveIncoming()
			s.ReadQueue = append(s.ReadQueue, req)
			progress = true
		}
	}

	readBlocked := false
	writeBlocked := false
	if s.ReadBeatsLeft > 0 {
		readBlocked = true
		s.ReadBeatsLeft--
		progress = true
	}
	if s.WriteBeatsLeft > 0 {
		writeBlocked = true
		s.WriteBeatsLeft--
		progress = true
	}

	issued := 0
	if !readBlocked && s.ReadBeatsLeft == 0 && len(s.ReadQueue) > 0 && issued < c.Spec.Width {
		if m.issueFromQueue(false) {
			issued++
			progress = true
		}
	}
	if !writeBlocked && s.WriteBeatsLeft == 0 && len(s.WriteQueue) > 0 && issued < c.Spec.Width {
		if m.issueFromQueue(true) {
			progress = true
		}
	}
	return progress
}

func (m *forwarder) nextDirtyFragment(payload any, offset, lower int, skipClean bool) (any, int, int, int) {
	piece, total, bytes := split(payload, offset, lower)
	if !skipClean {
		return piece, total, bytes, offset
	}
	for {
		w, isW := piece.(memprotocol.WriteReq)
		if !isW || w.DirtyMask == nil || slices.Contains(w.DirtyMask, true) {
			return piece, total, bytes, offset
		}
		offset += bytes
		if offset >= total {
			return piece, total, bytes, offset
		}
		piece, total, bytes = split(payload, offset, lower)
	}
}

func (m *forwarder) advanceCleanOffset(payload any, nextOff, total, lower int, skipClean bool) int {
	if !skipClean {
		return nextOff
	}
	for nextOff < total {
		np, _, nb := split(payload, nextOff, lower)
		nw := np.(memprotocol.WriteReq)
		if nw.DirtyMask == nil || slices.Contains(nw.DirtyMask, true) {
			break
		}
		nextOff += nb
	}
	return nextOff
}

func (m *forwarder) chargeIssueBeats(piece any, bytes int) {
	c := m.c
	s := &c.State
	if write, isWrite := piece.(memprotocol.WriteReq); isWrite {
		extra := 0
		if n := c.Spec.WriteBeatBytes; n > 0 {
			extra = dirtyBeats(write, n) - 1
		}
		if minExtra := c.Spec.MinWriteCycles - 1; minExtra > extra {
			extra = minExtra
		}
		s.WriteBeatsLeft += extra
	} else if n := c.Spec.ReadBeatBytes; n > 0 {
		s.ReadBeatsLeft += (bytes - 1) / n
	}
}

func (m *forwarder) completeNoopWrite(req messaging.Msg, piece any) {
	m.admitWithCount(req, piece, 0)
	p := m.c.State.Parents[req.ID]
	p.Remaining = 1
	m.finish(req.ID, p)
}

func (m *forwarder) queueHead(isWriteQueue bool) (messaging.Msg, int) {
	s := &m.c.State
	if isWriteQueue {
		return s.WriteQueue[0], s.WriteNextOffset
	}
	return s.ReadQueue[0], s.ReadNextOffset
}

func (m *forwarder) issueFromQueue(isWriteQueue bool) bool {
	c := m.c
	s := &c.State
	if !c.Ports.Bottom.CanSend() {
		return false
	}
	req, startOffset := m.queueHead(isWriteQueue)
	if startOffset == 0 && len(s.Parents) >= c.Spec.MaxOutstanding {
		return false
	}
	lower := c.Spec.LowerLineBytes
	skipClean := isWriteQueue && c.Spec.SkipCleanWriteFragments
	piece, total, bytes, offset := m.nextDirtyFragment(req.Payload, startOffset, lower, skipClean)
	if skipClean && offset >= total {
		s.WriteQueue = s.WriteQueue[1:]
		s.WriteNextOffset = 0
		m.completeNoopWrite(req, piece)
		return true
	}
	if startOffset == 0 {
		m.admitWithCount(req, piece, m.countFragments(req.Payload, lower))
	}
	write, isWrite := piece.(memprotocol.WriteReq)
	f := fragment{ParentID: req.ID, Offset: offset, Size: bytes, Address: addressOf(piece),
		Written: isWrite && (write.DirtyMask == nil || slices.Contains(write.DirtyMask, true))}
	m.send(piece, f)
	m.chargeIssueBeats(piece, bytes)
	nextOff := m.advanceCleanOffset(req.Payload, offset+bytes, total, lower, isWrite && c.Spec.SkipCleanWriteFragments)
	m.finishQueueAdvance(isWriteQueue, nextOff, total)
	return true
}

func (m *forwarder) finishQueueAdvance(isWriteQueue bool, nextOff, total int) {
	c := m.c
	s := &c.State
	if nextOff < total {
		if isWriteQueue {
			s.WriteNextOffset = nextOff
		} else {
			s.ReadNextOffset = nextOff
		}
		return
	}
	if isWriteQueue {
		s.WriteQueue = s.WriteQueue[1:]
		s.WriteNextOffset = 0
		s.WriteBeatsLeft += c.Spec.WriteHeaderCycles
		return
	}
	s.ReadQueue = s.ReadQueue[1:]
	s.ReadNextOffset = 0
}

func dirtyBeats(w memprotocol.WriteReq, beatBytes int) int {
	if beatBytes <= 0 || len(w.Data) == 0 {
		return 1
	}
	if w.DirtyMask == nil {
		return (len(w.Data) + beatBytes - 1) / beatBytes
	}
	beats := 0
	for off := 0; off < len(w.Data); off += beatBytes {
		end := min(off+beatBytes, len(w.Data))
		if slices.Contains(w.DirtyMask[off:end], true) {
			beats++
		}
	}
	return max(beats, 1)
}

func (m *forwarder) nextTopWriteInfo() (bool, int) {
	req, ok := m.c.Ports.Top.PeekIncoming()
	if !ok {
		return false, 0
	}
	w, isWrite := req.Payload.(memprotocol.WriteReq)
	if !isWrite {
		return false, 0
	}
	if sb := m.c.Spec.WriteSectorBytes; sb > 0 {
		return true, dirtyBeats(w, sb)
	}
	return true, 1
}

func (m *forwarder) drainDelayed() bool {
	c := m.c
	s := &c.State
	if len(s.DelayedResponses) == 0 || !c.Ports.Top.CanSend() {
		return false
	}
	nowCycle := c.Spec.Freq.Cycle(c.CurrentTime())
	if s.DelayedResponses[0].ReadyCycle > nowCycle {
		return false
	}
	d := s.DelayedResponses[0]
	s.DelayedResponses = s.DelayedResponses[1:]
	var payload any = memprotocol.WriteDoneRsp{}
	if d.IsRead {
		payload = memprotocol.DataReadyRsp{Data: d.Data}
	}
	c.Ports.Top.Send(messaging.Msg{
		ID: c.NewID(), RspTo: d.RspTo, Src: c.Ports.Top.AsRemote(), Dst: d.Dst,
		Payload: payload, TrafficBytes: 4 + len(d.Data),
	})
	if d.IsRead && c.Spec.ReadBeatBytes > 0 && len(d.Data) > c.Spec.ReadBeatBytes {
		s.ReturnBeatsLeft += (len(d.Data) - 1) / c.Spec.ReadBeatBytes
	}
	c.TaskTracker().EndReqIn(d.RecvTaskID)
	return true
}

func (m *forwarder) scheduleNextDelayed() {
	c := m.c
	if c.State.ReturnBeatsLeft > 0 {
		c.TickLater()
		return
	}
	if len(c.State.DelayedResponses) == 0 {
		return
	}
	nowCycle := c.Spec.Freq.Cycle(c.CurrentTime())
	ready := c.State.DelayedResponses[0].ReadyCycle
	if ready > nowCycle {
		c.TickAt(c.Spec.Freq.NCyclesLater(int(ready-nowCycle), c.CurrentTime()))
	} else if c.Ports.Top.CanSend() {
		c.TickLater()
	}
}

func (m *forwarder) issue() bool {
	c := m.c
	req, ok := c.Ports.Top.PeekIncoming()
	if !ok {
		return false
	}
	if c.Spec.PairPrefetchHitLatency > 0 && c.State.NextOffset == 0 {
		if handled := m.tryServePairPrefetch(req); handled {
			return true
		}
	}
	if !c.Ports.Bottom.CanSend() {
		return false
	}
	s := &c.State
	if s.NextOffset == 0 && len(s.Parents) >= c.Spec.MaxOutstanding {
		return false
	}
	lower := c.Spec.LowerLineBytes
	piece, total, bytes, offset := m.nextDirtyFragment(req.Payload, s.NextOffset, lower, c.Spec.SkipCleanWriteFragments)
	if c.Spec.SkipCleanWriteFragments && offset >= total {
		c.Ports.Top.RetrieveIncoming()
		s.NextOffset = 0
		m.completeNoopWrite(req, piece)
		return true
	}
	address := addressOf(piece)
	join, wait := m.lineOrder(piece, address)
	if wait {
		return false
	}
	if s.NextOffset == 0 {
		m.admitWithCount(req, piece, m.countFragments(req.Payload, lower))
	}
	write, isWrite := piece.(memprotocol.WriteReq)
	f := fragment{ParentID: req.ID, Offset: offset, Size: bytes, Address: address,
		Written: isWrite && (write.DirtyMask == nil || slices.Contains(write.DirtyMask, true))}
	if join {
		m.combine(write, f)
	} else {
		m.send(piece, f)
		m.chargeIssueBeats(piece, bytes)
	}
	s.NextOffset = m.advanceCleanOffset(req.Payload, offset+bytes, total, lower, c.Spec.SkipCleanWriteFragments && isWrite)
	if s.NextOffset == total {
		s.NextOffset = 0
		c.Ports.Top.RetrieveIncoming()
		if isWrite && !join && c.Spec.WriteHeaderCycles > 0 {
			s.WriteBeatsLeft += c.Spec.WriteHeaderCycles
		}
		if !isWrite && c.Spec.PairPrefetchHitLatency > 0 {
			if r, isRead := req.Payload.(memprotocol.ReadReq); isRead {
				m.maybeIssuePairPrefetch(r)
			}
		}
	}
	return true
}

func (m *forwarder) insertDelayedResponse(d delayedResponse) {
	s := &m.c.State
	idx := len(s.DelayedResponses)
	for i := range s.DelayedResponses {
		if d.ReadyCycle < s.DelayedResponses[i].ReadyCycle {
			idx = i
			break
		}
	}
	s.DelayedResponses = slices.Insert(s.DelayedResponses, idx, d)
}

func (m *forwarder) tryServePairPrefetch(req messaging.Msg) bool {
	r, ok := req.Payload.(memprotocol.ReadReq)
	if !ok || int(r.AccessByteSize) != m.c.Spec.LowerLineBytes {
		return false
	}
	c := m.c
	s := &c.State
	nowCycle := c.Spec.Freq.Cycle(c.CurrentTime())
	hitReady := nowCycle + uint64(c.Spec.PairPrefetchHitLatency)
	for i := range s.PairPrefetchLines {
		line := &s.PairPrefetchLines[i]
		if line.PID == r.PID && line.Address == r.Address {
			recvTask := c.TaskTracker().StartReqIn(c, req)
			c.Ports.Top.RetrieveIncoming()
			ready := max(hitReady, line.ReadyCycle)
			m.insertDelayedResponse(delayedResponse{
				RspTo:      req.ID,
				Dst:        req.Src,
				ReadyCycle: ready,
				IsRead:     true,
				Data:       slices.Clone(line.Data),
				RecvTaskID: recvTask,
			})
			return true
		}
	}
	for i := range s.PairPrefetchPending {
		pend := &s.PairPrefetchPending[i]
		if pend.PID == r.PID && pend.Address == r.Address {
			recvTask := c.TaskTracker().StartReqIn(c, req)
			c.Ports.Top.RetrieveIncoming()
			pend.Waiters = append(pend.Waiters, pairPrefetchWaiter{
				RspTo:         req.ID,
				Dst:           req.Src,
				MinReadyCycle: hitReady,
				RecvTaskID:    recvTask,
			})
			return true
		}
	}
	return false
}

func (m *forwarder) maybeIssuePairPrefetch(r memprotocol.ReadReq) {
	c := m.c
	lineBytes := uint64(c.Spec.LowerLineBytes)
	if r.AccessByteSize != lineBytes || (r.Address&(lineBytes-1)) != 0 || (r.Address&lineBytes) != 0 {
		return
	}
	oddAddr := r.Address + lineBytes
	// Stay inside the same 4 KiB page so companion prefetch never crosses an
	// unmapped page boundary.
	if (oddAddr &^ 0xFFF) != (r.Address &^ 0xFFF) {
		return
	}
	s := &c.State
	for i := range s.PairPrefetchLines {
		if s.PairPrefetchLines[i].PID == r.PID && s.PairPrefetchLines[i].Address == oddAddr {
			return
		}
	}
	for i := range s.PairPrefetchPending {
		if s.PairPrefetchPending[i].PID == r.PID && s.PairPrefetchPending[i].Address == oddAddr {
			return
		}
	}
	if !c.Ports.Bottom.CanSend() {
		return
	}
	id := c.NewID()
	msg := messaging.Msg{
		ID:           id,
		Src:          c.Ports.Bottom.AsRemote(),
		Dst:          m.lowerPort(oddAddr),
		Payload:      memprotocol.ReadReq{PID: r.PID, Address: oddAddr, AccessByteSize: lineBytes},
		TrafficBytes: 12,
	}
	c.Ports.Bottom.Send(msg)
	s.PairPrefetchPending = append(s.PairPrefetchPending, pairPrefetchPending{
		ReqID:   id,
		PID:     r.PID,
		Address: oddAddr,
		Size:    int(lineBytes),
	})
}

func (m *forwarder) respondPairPrefetch(rsp messaging.Msg, idx int) bool {
	c := m.c
	s := &c.State
	pend := s.PairPrefetchPending[idx]
	dataRsp, ok := rsp.Payload.(memprotocol.DataReadyRsp)
	if !ok || len(dataRsp.Data) != pend.Size {
		panic("invalid pair-prefetch read response")
	}
	c.Ports.Bottom.RetrieveIncoming()
	s.PairPrefetchPending = slices.Delete(s.PairPrefetchPending, idx, idx+1)
	nowCycle := c.Spec.Freq.Cycle(c.CurrentTime())
	ready := nowCycle + uint64(c.Spec.Latency)
	entry := pairPrefetchLine{
		PID:        pend.PID,
		Address:    pend.Address,
		ReadyCycle: ready,
		Data:       slices.Clone(dataRsp.Data),
	}
	if len(s.PairPrefetchLines) >= pairPrefetchCapacity {
		s.PairPrefetchLines = s.PairPrefetchLines[1:]
	}
	s.PairPrefetchLines = append(s.PairPrefetchLines, entry)
	for _, w := range pend.Waiters {
		m.insertDelayedResponse(delayedResponse{
			RspTo:      w.RspTo,
			Dst:        w.Dst,
			ReadyCycle: max(ready, w.MinReadyCycle),
			IsRead:     true,
			Data:       slices.Clone(dataRsp.Data),
			RecvTaskID: w.RecvTaskID,
		})
	}
	return true
}

func (m *forwarder) countFragments(payload any, lower int) int {
	if !m.c.Spec.SkipCleanWriteFragments {
		piece, total, _ := split(payload, 0, lower)
		address := addressOf(piece)
		return (int(address%uint64(lower)) + total + lower - 1) / lower
	}
	w, isWrite := payload.(memprotocol.WriteReq)
	if !isWrite || w.DirtyMask == nil {
		piece, total, _ := split(payload, 0, lower)
		address := addressOf(piece)
		return (int(address%uint64(lower)) + total + lower - 1) / lower
	}
	count := 0
	for off := 0; off < len(w.Data); {
		p, _, sz := split(payload, off, lower)
		if slices.Contains(p.(memprotocol.WriteReq).DirtyMask, true) {
			count++
		}
		off += sz
	}
	return count
}

// admitWithCount starts the request at the head of Top with remaining fragments.
func (m *forwarder) admitWithCount(req messaging.Msg, piece any, remaining int) {
	c := m.c
	s := &c.State
	if s.Parents == nil {
		s.Parents = make(map[uint64]parentRequest)
		s.Fragments = make(map[uint64]fragment)
	}
	p := parentRequest{
		Src:        req.Src,
		Remaining:  remaining,
		RecvTaskID: c.TaskTracker().StartReqIn(c, req),
	}
	if r, ok := piece.(memprotocol.ReadReq); ok {
		total := int(req.Payload.(memprotocol.ReadReq).AccessByteSize)
		_ = r
		p.Data = make([]byte, total)
	}
	s.Parents[req.ID] = p
}

// send issues the fragment f, whose request is piece, to the lower memory.
func (m *forwarder) send(piece any, f fragment) {
	c := m.c
	s := &c.State
	_, isWrite := piece.(memprotocol.WriteReq)
	id := c.NewID()
	traffic := 12
	if isWrite {
		traffic += f.Size
	}
	dst := m.lowerPort(f.Address)
	if r, isRead := piece.(memprotocol.ReadReq); isRead && c.Spec.ForceNonTemporal {
		r.NonTemporal = true
		piece = r
	}
	msg := messaging.Msg{
		ID: id, Src: c.Ports.Bottom.AsRemote(), Dst: dst,
		Payload: piece, TrafficBytes: traffic,
	}
	f.SendTaskID = c.TaskTracker().StartReqOut(c, msg, s.Parents[f.ParentID].RecvTaskID)
	c.Ports.Bottom.Send(msg)
	s.Fragments[id] = f
	if c.Spec.CombineWrites && isWrite {
		if s.WriteInFlight == nil {
			s.WriteInFlight = make(map[uint64]uint64)
		}
		s.WriteInFlight[m.lowerLine(f.Address)] = id
	}
}

func (m *forwarder) lowerPort(address uint64) messaging.RemotePort {
	if len(m.c.Spec.LowerMemory.Destinations) != 0 {
		return m.c.Spec.LowerMemory.Find(address)
	}
	return m.c.Spec.Destination
}

func (m *forwarder) lowerLine(address uint64) uint64 {
	lower := uint64(m.c.Spec.LowerLineBytes)
	return address / lower * lower
}

// lineOrder decides how the next fragment follows the earlier accesses to its
// lower line. Without Spec.CombineWrites it is sent at once. Otherwise a write
// joins the combined write of its line when the line has a write in flight or
// waiting, and a fill waits at Top while a write to its line has not left
// yet. So does a write of another address space than the waiting write.
func (m *forwarder) lineOrder(piece any, address uint64) (join, wait bool) {
	if !m.c.Spec.CombineWrites {
		return false, false
	}
	s := &m.c.State
	line := m.lowerLine(address)
	waiting, isWaiting := s.Waiting[line]
	write, isWrite := piece.(memprotocol.WriteReq)
	if !isWrite {
		return false, isWaiting
	}
	if isWaiting {
		return true, waiting.PID != write.PID
	}
	_, inFlight := s.WriteInFlight[line]
	return inFlight, false
}

// combine adds the write fragment f to the combined write of its lower line.
// The bytes of a later fragment replace those of an earlier one.
func (m *forwarder) combine(write memprotocol.WriteReq, f fragment) {
	s := &m.c.State
	line := m.lowerLine(write.Address)
	entry, ok := s.Waiting[line]
	if !ok {
		n := m.c.Spec.LowerLineBytes
		entry = combinedWrite{PID: write.PID, Data: make([]byte, n), DirtyMask: make([]bool, n)}
	}
	base := int(write.Address - line)
	for i, b := range write.Data {
		if write.DirtyMask == nil || write.DirtyMask[i] {
			entry.Data[base+i] = b
			entry.DirtyMask[base+i] = true
		}
	}
	entry.Members = append(entry.Members, f)
	if s.Waiting == nil {
		s.Waiting = make(map[uint64]combinedWrite)
	}
	s.Waiting[line] = entry
}

// sendCombined issues the combined write of the next line whose write in
// flight has been answered.
func (m *forwarder) sendCombined() bool {
	c := m.c
	s := &c.State
	if len(s.Ready) == 0 || !c.Ports.Bottom.CanSend() {
		return false
	}
	line := s.Ready[0]
	s.Ready = s.Ready[1:]
	w := s.Waiting[line]
	delete(s.Waiting, line)
	id := c.NewID()
	msg := messaging.Msg{
		ID: id, Src: c.Ports.Bottom.AsRemote(), Dst: m.lowerPort(line),
		Payload:      memprotocol.WriteReq{PID: w.PID, Address: line, Data: w.Data, DirtyMask: w.DirtyMask},
		TrafficBytes: 12 + len(w.Data),
	}
	// The combined write is traced under the first request that joined it.
	taskID := c.TaskTracker().StartReqOut(c, msg, s.Parents[w.Members[0].ParentID].RecvTaskID)
	c.Ports.Bottom.Send(msg)
	if s.Combined == nil {
		s.Combined = make(map[uint64]combinedGroup)
	}
	s.Combined[id] = combinedGroup{Line: line, SendTaskID: taskID, Members: w.Members}
	if s.WriteInFlight == nil {
		s.WriteInFlight = make(map[uint64]uint64)
	}
	s.WriteInFlight[line] = id
	return true
}

// writeAnswered frees the lower line of the answered write id and queues the
// combined write that waited for the line.
func (m *forwarder) writeAnswered(address, id uint64) {
	s := &m.c.State
	line := m.lowerLine(address)
	if inFlight, ok := s.WriteInFlight[line]; !ok || inFlight != id {
		return
	}
	delete(s.WriteInFlight, line)
	if _, waiting := s.Waiting[line]; waiting {
		s.Ready = append(s.Ready, line)
	}
}

// L2 sends aligned line fills and whole-line writebacks, including dirty masks.
func split(payload any, offset, lower int) (any, int, int) {
	switch r := payload.(type) {
	case memprotocol.ReadReq:
		total := int(r.AccessByteSize)
		size := fragmentSize(r.Address, total, offset, lower)
		r.Address += uint64(offset)
		r.AccessByteSize = uint64(size)
		return r, total, size
	case memprotocol.WriteReq:
		total := len(r.Data)
		size := fragmentSize(r.Address, total, offset, lower)
		r.Address += uint64(offset)
		r.Data = r.Data[offset : offset+size]
		if r.DirtyMask != nil {
			r.DirtyMask = r.DirtyMask[offset : offset+size]
		}
		return r, total, size
	default:
		panic("unexpected L2 request")
	}
}

func addressOf(payload any) uint64 {
	switch r := payload.(type) {
	case memprotocol.ReadReq:
		return r.Address
	case memprotocol.WriteReq:
		return r.Address
	}
	panic("unexpected lower-cache request")
}

func fragmentSize(address uint64, total, offset, lower int) int {
	if total <= offset {
		panic("empty lower-memory fragment")
	}
	return min(total-offset, lower-int((address+uint64(offset))%uint64(lower)))
}

func (m *forwarder) respond() bool {
	c := m.c
	rsp, ok := c.Ports.Bottom.PeekIncoming()
	if !ok {
		return false
	}
	s := &c.State
	for i := range s.PairPrefetchPending {
		if s.PairPrefetchPending[i].ReqID == rsp.RspTo {
			return m.respondPairPrefetch(rsp, i)
		}
	}
	if group, combined := s.Combined[rsp.RspTo]; combined {
		return m.respondCombined(rsp, group)
	}
	f, ok := s.Fragments[rsp.RspTo]
	if !ok {
		panic("unknown lower-cache response")
	}
	p := s.Parents[f.ParentID]
	if p.Remaining == 1 && !c.Ports.Top.CanSend() {
		return false
	}
	switch r := rsp.Payload.(type) {
	case memprotocol.DataReadyRsp:
		if p.Data == nil || len(r.Data) != f.Size {
			panic("invalid lower-cache read response")
		}
		copy(p.Data[f.Offset:], r.Data)
	case memprotocol.WriteDoneRsp:
		if p.Data != nil {
			panic("write response to a read")
		}
	default:
		panic("unexpected lower-cache response")
	}
	if directory := c.Resources.XCDDirectory; directory != nil {
		if f.Written {
			directory.Record(p.Src, f.Address)
		} else if p.Data != nil {
			directory.RecordFill(p.Src, f.Address)
		}
	}
	c.Ports.Bottom.RetrieveIncoming()
	c.TaskTracker().EndReqOut(f.SendTaskID)
	delete(s.Fragments, rsp.RspTo)
	if c.Spec.CombineWrites {
		m.writeAnswered(f.Address, rsp.RspTo)
	}
	m.finish(f.ParentID, p)
	return true
}

// respondCombined completes one fragment of an answered combined write for
// each call, so that the answer to each request finds room at Top. The lower
// response stays at Bottom until the last fragment is done.
func (m *forwarder) respondCombined(rsp messaging.Msg, group combinedGroup) bool {
	c := m.c
	s := &c.State
	if _, ok := rsp.Payload.(memprotocol.WriteDoneRsp); !ok {
		panic("unexpected response to a combined write")
	}
	f := group.Members[0]
	p := s.Parents[f.ParentID]
	if p.Remaining == 1 && !c.Ports.Top.CanSend() {
		return false
	}
	if directory := c.Resources.XCDDirectory; directory != nil && f.Written {
		directory.Record(p.Src, f.Address)
	}
	if !group.Answered {
		// The write ends before the first request it was traced under.
		c.TaskTracker().EndReqOut(group.SendTaskID)
		group.Answered = true
	}
	m.finish(f.ParentID, p)
	if group.Members = group.Members[1:]; len(group.Members) > 0 {
		s.Combined[rsp.RspTo] = group
		return true
	}
	c.Ports.Bottom.RetrieveIncoming()
	delete(s.Combined, rsp.RspTo)
	m.writeAnswered(group.Line, rsp.RspTo)
	return true
}

// finish counts an answered fragment of the request id and answers the
// request after its last fragment.
func (m *forwarder) finish(id uint64, p parentRequest) {
	c := m.c
	p.Remaining--
	if p.Remaining > 0 {
		c.State.Parents[id] = p
		return
	}
	extraBeats := 0
	if p.Data != nil && c.Spec.ReadBeatBytes > 0 && len(p.Data) > c.Spec.ReadBeatBytes {
		extraBeats = (len(p.Data) - 1) / c.Spec.ReadBeatBytes
	}
	if c.Spec.Latency > 0 || extraBeats > 0 {
		nowCycle := c.Spec.Freq.Cycle(c.CurrentTime())
		m.insertDelayedResponse(delayedResponse{
			RspTo:      id,
			Dst:        p.Src,
			ReadyCycle: nowCycle + uint64(c.Spec.Latency+extraBeats),
			IsRead:     p.Data != nil,
			Data:       p.Data,
			RecvTaskID: p.RecvTaskID,
		})
		delete(c.State.Parents, id)
		return
	}
	var payload any = memprotocol.WriteDoneRsp{}
	if p.Data != nil {
		payload = memprotocol.DataReadyRsp{Data: p.Data}
	}
	c.Ports.Top.Send(messaging.Msg{
		ID: c.NewID(), RspTo: id, Src: c.Ports.Top.AsRemote(), Dst: p.Src,
		Payload: payload, TrafficBytes: 4 + len(p.Data),
	})
	c.TaskTracker().EndReqIn(p.RecvTaskID)
	delete(c.State.Parents, id)
}
