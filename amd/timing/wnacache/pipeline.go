package wnacache

import (
	"slices"

	"github.com/sarchlab/akita/v5/mem/cache"
	"github.com/sarchlab/akita/v5/mem/memprotocol"
	"github.com/sarchlab/akita/v5/mem/vm"
	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/akita/v5/sim/tasks"
	"github.com/sarchlab/akita/v5/sim/timing"
)

type pipeline struct {
	c *Comp
}

func (m *pipeline) Handle(_ timing.Event) bool {
	return m.step(m.c.Spec.Freq.Cycle(m.c.CurrentTime()))
}

func (m *pipeline) step(now uint64) bool {
	progress := m.control(now)
	// Even while paused for CmdFlush, lower writes and bottom acks must drain.
	if m.c.State.Paused {
		if m.c.State.Control.ID != 0 {
			progress = m.receiveBottom(now) || progress
			progress = m.sendLowerWrites() || progress
			progress = m.control(now) || progress
		}
		return progress
	}
	progress = m.respondTop(now) || progress
	progress = m.sendLowerWrites() || progress
	progress = m.sendLowerFetches(now) || progress
	progress = m.receiveBottom(now) || progress
	progress = m.processDirectory(now) || progress
	progress = m.intakeTop(now) || progress
	if m.c.State.Control.ID != 0 {
		progress = m.control(now) || progress
	}
	return progress
}

func (m *pipeline) wake(cycle uint64) {
	m.c.TickAt(timing.VTimeInPicoSec(cycle) * m.c.Spec.Freq.Period())
}

func (m *pipeline) tag(taskID uint64, what string) {
	m.c.TaskTracker().AddTag(tasks.Tag{TaskID: taskID, What: what})
}

func (m *pipeline) blockSize() int {
	return 1 << m.c.Spec.Log2BlockSize
}

func (m *pipeline) lineOf(addr uint64) uint64 {
	return (addr >> m.c.Spec.Log2BlockSize) << m.c.Spec.Log2BlockSize
}

func (m *pipeline) tagLimit() int {
	if m.c.Spec.TagLookupsPerCycle > 0 {
		return m.c.Spec.TagLookupsPerCycle
	}
	return m.c.Spec.NumReqPerCycle
}

func (m *pipeline) dirWindow() int {
	if m.c.Spec.DirIssueWindow > 0 {
		return m.c.Spec.DirIssueWindow
	}
	return len(m.c.State.Requests)
}

func (m *pipeline) respondTop(now uint64) bool {
	c := m.c
	s := &c.State
	sent := 0
	for i := 0; i < len(s.Requests) && sent < c.Spec.NumReqPerCycle; {
		r := &s.Requests[i]
		if r.Phase != phaseBank || r.ReadyAt > now {
			i++
			continue
		}
		if !c.Ports.Top.CanSend() {
			break
		}
		var payload any = memprotocol.WriteDoneRsp{}
		traffic := 4
		if !r.IsWrite {
			payload = memprotocol.DataReadyRsp{Data: r.ReadData}
			traffic += len(r.ReadData)
		}
		c.Ports.Top.Send(messaging.Msg{
			ID:           c.NewID(),
			RspTo:        r.Msg.ID,
			Src:          c.Ports.Top.AsRemote(),
			Dst:          r.Msg.Src,
			Payload:      payload,
			TrafficBytes: traffic,
		})
		c.TaskTracker().EndReqIn(r.RecvTaskID)
		m.releaseBlockLock(r)
		s.Requests = slices.Delete(s.Requests, i, i+1)
		sent++
	}
	return sent > 0
}

func (m *pipeline) releaseBlockLock(r *request) {
	if r.SetID < 0 || r.WayID < 0 {
		return
	}
	s := &m.c.State
	block := &s.Directory.Sets[r.SetID].Blocks[r.WayID]
	if r.FillLock {
		block.IsLocked = false
		return
	}
	if !r.IsWrite {
		if block.ReadCount > 0 {
			block.ReadCount--
		}
		return
	}
	slot := &s.WriteHits[r.SetID*m.c.Spec.NumWays+r.WayID]
	if slot.Pending > 0 {
		slot.Pending--
		if slot.Pending == 0 {
			block.IsLocked = false
		}
		return
	}
	block.IsLocked = false
}

func (m *pipeline) intakeTop(now uint64) bool {
	c := m.c
	s := &c.State
	if s.Control.ID != 0 {
		return false
	}
	limit := m.tagLimit()
	dirCap := max(limit*4, c.Spec.NumReqPerCycle*2)
	dirQueued := 0
	for i := range s.Requests {
		if s.Requests[i].Phase == phaseDirLookup {
			dirQueued++
		}
	}
	taken := 0
	for ; taken < limit && dirQueued < dirCap; taken++ {
		msg, ok := c.Ports.Top.PeekIncoming()
		if !ok {
			break
		}
		c.Ports.Top.RetrieveIncoming()
		req := m.decodeTop(msg, now)
		s.Requests = append(s.Requests, req)
		dirQueued++
		if req.ReadyAt > now {
			m.wake(req.ReadyAt)
		}
	}
	return taken > 0
}

func (m *pipeline) decodeTop(msg messaging.Msg, now uint64) request {
	recvTask := m.c.TaskTracker().StartReqIn(m.c, msg)
	ready := now + uint64(m.c.Spec.DirLatency)
	switch p := msg.Payload.(type) {
	case memprotocol.ReadReq:
		return request{
			Msg:         msg,
			RecvTaskID:  recvTask,
			IsWrite:     false,
			NonTemporal: p.NonTemporal,
			PID:         p.PID,
			Address:     p.Address,
			Line:        m.lineOf(p.Address),
			Size:        p.AccessByteSize,
			Phase:       phaseDirLookup,
			ReadyAt:     ready,
			SetID:       -1,
			WayID:       -1,
		}
	case memprotocol.WriteReq:
		return request{
			Msg:        msg,
			RecvTaskID: recvTask,
			IsWrite:    true,
			PID:        p.PID,
			Address:    p.Address,
			Line:       m.lineOf(p.Address),
			Size:       uint64(len(p.Data)),
			Data:       slices.Clone(p.Data),
			DirtyMask:  slices.Clone(p.DirtyMask),
			Phase:      phaseDirLookup,
			ReadyAt:    ready,
			SetID:      -1,
			WayID:      -1,
		}
	default:
		panic("wnacache: unexpected top request")
	}
}

func (m *pipeline) hasWriteBufLine(line uint64) bool {
	for i := range m.c.State.WriteBuf {
		if m.c.State.WriteBuf[i].Line == line {
			return true
		}
	}
	return false
}

func (m *pipeline) findFill(pid vm.PID, line uint64) int {
	for i := range m.c.State.Fills {
		f := &m.c.State.Fills[i]
		if !f.Dropped && f.PID == pid && f.Line == line {
			return i
		}
	}
	return -1
}

func (m *pipeline) processDirectory(now uint64) bool {
	c := m.c
	s := &c.State
	window := m.dirWindow()
	issued := 0
	scanned := 0
	var blocked []uint64

	for i := range s.Requests {
		r := &s.Requests[i]
		if r.Phase != phaseDirLookup {
			continue
		}
		if r.ReadyAt > now {
			continue
		}
		if scanned >= window || issued >= c.Spec.NumReqPerCycle {
			break
		}
		scanned++
		if slices.Contains(blocked, r.Line) {
			continue
		}
		if m.hasWriteBufLine(r.Line) {
			if !m.canPartialWriteToWriteBuf(r) {
				blocked = append(blocked, r.Line)
				continue
			}
		}
		var ok bool
		if r.IsWrite {
			ok = m.issueWrite(r, now)
		} else {
			ok = m.issueRead(r, now)
		}
		if ok {
			issued++
		} else {
			blocked = append(blocked, r.Line)
		}
	}
	return issued > 0
}

func (m *pipeline) issueRead(r *request, now uint64) bool {
	c := m.c
	s := &c.State
	if m.findFill(r.PID, r.Line) >= 0 {
		m.tag(r.RecvTaskID, "read-mshr-hit")
		r.Phase = phaseWaitFill
		return true
	}
	setID, wayID, found := c.Spec.SetSelector().Lookup(
		&s.Directory, c.Spec.NumSets, m.blockSize(), r.PID, r.Line)
	if found {
		block := &s.Directory.Sets[setID].Blocks[wayID]
		if block.IsLocked {
			return false
		}
		off := r.Address - r.Line
		if m.readNeedsSublineFill(setID, wayID, off, r.Size) {
			if block.ReadCount > 0 {
				return false
			}
			if !m.startSublineUpgradeFill(setID, wayID, r.PID, r.Line, r.NonTemporal, r.RecvTaskID, now) {
				return false
			}
			r.Phase = phaseWaitFill
			m.tag(r.RecvTaskID, "read-miss")
			return true
		}
		cache.DirectoryVisit(&s.Directory, setID, wayID)
		block.ReadCount++
		r.ReadData = c.Resources.Storage.Read(block.CacheAddress+off, r.Size)
		r.SetID, r.WayID = setID, wayID
		r.Phase = phaseBank
		r.ReadyAt = now + uint64(c.Spec.BankLatency)
		m.wake(r.ReadyAt)
		m.tag(r.RecvTaskID, "read-hit")
		return true
	}
	if !m.startFill(r.PID, r.Line, r.NonTemporal, r.RecvTaskID, now) {
		return false
	}
	r.Phase = phaseWaitFill
	m.tag(r.RecvTaskID, "read-miss")
	return true
}

func (m *pipeline) isFullLineWrite(r *request) bool {
	if int(r.Size) != m.blockSize() || r.Address != r.Line {
		return false
	}
	if r.DirtyMask != nil {
		for _, d := range r.DirtyMask {
			if !d {
				return false
			}
		}
	}
	return true
}

func (m *pipeline) issueWrite(r *request, now uint64) bool {
	c := m.c
	s := &c.State
	if m.findFill(r.PID, r.Line) >= 0 {
		m.tag(r.RecvTaskID, "write-mshr-hit")
		r.Phase = phaseWaitFill
		return true
	}
	setID, wayID, found := c.Spec.SetSelector().Lookup(
		&s.Directory, c.Spec.NumSets, m.blockSize(), r.PID, r.Line)
	if found {
		return m.issueWriteHit(r, setID, wayID, now)
	}
	if m.isFullLineWrite(r) {
		return m.issueFullLineWriteMiss(r, now)
	}
	// Byte-masked GPU partial-line store misses never issue an RFO ReadReq.
	// With SublineWriteAllocate (matching RDNA 3.5 GL2C/MALL PMCs), the cache
	// allocates a partially-valid dirty line using per-byte valid/dirty masks
	// so subsequent stores hit in-cache and evictions emit only dirty bytes.
	// With WriteNoAllocatePartial alone, the partial write goes straight to
	// the coherent posted write buffer without allocating a cache way.
	if c.Spec.SublineWriteAllocate && r.DirtyMask != nil {
		return m.issueSublineWriteMiss(r, now)
	}
	if c.Spec.WriteNoAllocatePartial && r.DirtyMask != nil {
		return m.issuePartialWriteNoAlloc(r, now)
	}
	if !m.startFill(r.PID, r.Line, false, r.RecvTaskID, now) {
		return false
	}
	r.Phase = phaseWaitFill
	m.tag(r.RecvTaskID, "write-miss")
	return true
}

func (m *pipeline) issueWriteHit(r *request, setID, wayID int, now uint64) bool {
	c := m.c
	s := &c.State
	block := &s.Directory.Sets[setID].Blocks[wayID]
	slot := &s.WriteHits[setID*c.Spec.NumWays+wayID]
	if block.ReadCount > 0 {
		return false
	}
	if c.Spec.SameLineWriteHitInterval == 0 {
		if block.IsLocked {
			return false
		}
	} else {
		if block.IsLocked && slot.Pending == 0 {
			return false
		}
		if slot.NextCycle > now {
			m.wake(slot.NextCycle)
			return false
		}
	}
	cache.DirectoryVisit(&s.Directory, setID, wayID)
	m.applyWriteToBlock(block, setID*c.Spec.NumWays+wayID, r)
	block.IsLocked = true
	if c.Spec.SameLineWriteHitInterval > 0 {
		slot.Pending++
		slot.NextCycle = now + uint64(c.Spec.SameLineWriteHitInterval)
	}
	r.SetID, r.WayID = setID, wayID
	r.Phase = phaseBank
	r.ReadyAt = now + uint64(c.Spec.BankLatency)
	m.wake(r.ReadyAt)
	m.tag(r.RecvTaskID, "write-hit")
	return true
}

func (m *pipeline) issueFullLineWriteMiss(r *request, now uint64) bool {
	c := m.c
	s := &c.State
	setID, wayID := c.Spec.SetSelector().FindVictim(
		&s.Directory, c.Spec.NumSets, m.blockSize(), r.Line)
	victim := &s.Directory.Sets[setID].Blocks[wayID]
	if victim.IsLocked || victim.ReadCount > 0 {
		return false
	}
	if victim.IsValid && victim.IsDirty {
		if !m.enqueueEviction(victim, r.RecvTaskID) {
			return false
		}
	}
	slotIdx := setID*c.Spec.NumWays + wayID
	s.WriteHits[slotIdx] = writeHitSlot{}
	s.ValidMasks[slotIdx] = nil
	cache.DirectoryVisit(&s.Directory, setID, wayID)
	victim.Tag = r.Line
	victim.PID = uint32(r.PID)
	victim.IsValid = true
	victim.IsDirty = true
	victim.DirtyMask = make([]bool, m.blockSize())
	for i := range victim.DirtyMask {
		victim.DirtyMask[i] = true
	}
	c.Resources.Storage.Write(victim.CacheAddress, r.Data)
	victim.IsLocked = true
	if c.Spec.SameLineWriteHitInterval > 0 {
		slot := &s.WriteHits[setID*c.Spec.NumWays+wayID]
		slot.Pending = 1
		slot.NextCycle = now + uint64(c.Spec.SameLineWriteHitInterval)
	}
	r.SetID, r.WayID = setID, wayID
	r.Phase = phaseBank
	r.ReadyAt = now + uint64(c.Spec.BankLatency)
	m.wake(r.ReadyAt)
	m.tag(r.RecvTaskID, "write-miss")
	return true
}

func (m *pipeline) issueSublineWriteMiss(r *request, now uint64) bool {
	c := m.c
	s := &c.State
	setID, wayID := c.Spec.SetSelector().FindVictim(
		&s.Directory, c.Spec.NumSets, m.blockSize(), r.Line)
	victim := &s.Directory.Sets[setID].Blocks[wayID]
	if victim.IsLocked || victim.ReadCount > 0 {
		return false
	}
	if victim.IsValid && victim.IsDirty {
		if !m.enqueueEviction(victim, r.RecvTaskID) {
			return false
		}
	}
	slotIdx := setID*c.Spec.NumWays + wayID
	s.WriteHits[slotIdx] = writeHitSlot{}
	cache.DirectoryVisit(&s.Directory, setID, wayID)
	m.writeSublinePayload(setID, wayID, slotIdx, r)
	if c.Spec.SameLineWriteHitInterval > 0 {
		slot := &s.WriteHits[slotIdx]
		slot.Pending = 1
		slot.NextCycle = now + uint64(c.Spec.SameLineWriteHitInterval)
	}
	r.SetID, r.WayID = setID, wayID
	r.Phase = phaseBank
	r.ReadyAt = now + uint64(c.Spec.BankLatency)
	m.wake(r.ReadyAt)
	m.tag(r.RecvTaskID, "write-miss")
	return true
}

func (m *pipeline) writeSublinePayload(setID, wayID, slotIdx int, r *request) {
	c := m.c
	victim := &c.State.Directory.Sets[setID].Blocks[wayID]
	victim.Tag = r.Line
	victim.PID = uint32(r.PID)
	victim.IsValid = true
	victim.IsDirty = true
	bs := m.blockSize()
	dmask := make([]bool, bs)
	vmask := make([]bool, bs)
	buf := make([]byte, bs)
	off := int(r.Address - r.Line)
	for i, b := range r.Data {
		if r.DirtyMask == nil || r.DirtyMask[i] {
			buf[off+i] = b
			dmask[off+i] = true
			vmask[off+i] = true
		}
	}
	c.Resources.Storage.Write(victim.CacheAddress, buf)
	victim.DirtyMask = dmask
	if slices.Contains(vmask, false) {
		c.State.ValidMasks[slotIdx] = vmask
	} else {
		c.State.ValidMasks[slotIdx] = nil
	}
	victim.IsLocked = true
}

func (m *pipeline) readNeedsSublineFill(setID, wayID int, off, size uint64) bool {
	slotIdx := setID*m.c.Spec.NumWays + wayID
	if slotIdx >= len(m.c.State.ValidMasks) {
		return false
	}
	vmask := m.c.State.ValidMasks[slotIdx]
	if vmask == nil {
		return false
	}
	end := min(int(off+size), len(vmask))
	for i := int(off); i < end; i++ {
		if !vmask[i] {
			return true
		}
	}
	return false
}

func (m *pipeline) startSublineUpgradeFill(
	setID, wayID int, pid vm.PID, line uint64, nonTemporal bool, parentTask uint64, now uint64,
) bool {
	c := m.c
	s := &c.State
	activeFills := 0
	for i := range s.Fills {
		if !s.Fills[i].Dropped {
			activeFills++
		}
	}
	if activeFills >= c.Spec.NumMSHREntries {
		return false
	}
	block := &s.Directory.Sets[setID].Blocks[wayID]
	slotIdx := setID*c.Spec.NumWays + wayID
	s.WriteHits[slotIdx] = writeHitSlot{}
	block.IsLocked = true
	preserveData := c.Resources.Storage.Read(block.CacheAddress, uint64(m.blockSize()))
	preserveMask := slices.Clone(block.DirtyMask)
	m.insertLine(setID, wayID, nonTemporal)
	s.Fills = append(s.Fills, fillEntry{
		PID:               pid,
		Line:              line,
		SetID:             setID,
		WayID:             wayID,
		NonTemporal:       nonTemporal,
		ParentTask:        parentTask,
		ReadyAt:           now + 2,
		PreserveDirtyData: preserveData,
		PreserveDirtyMask: preserveMask,
	})
	m.wake(now + 2)
	return true
}

// canPartialWriteToWriteBuf reports whether r is a byte-masked partial-line
// write miss that can safely coalesce into or queue behind an existing posted
// write-buffer entry for the same line and PID without stalling for lower-tier
// completion. Reads and full-line allocations still wait for WriteBuf drain to
// preserve RAW ordering.
func (m *pipeline) canPartialWriteToWriteBuf(r *request) bool {
	if !r.IsWrite || m.c.Spec.SublineWriteAllocate || !m.c.Spec.WriteNoAllocatePartial ||
		r.DirtyMask == nil || m.isFullLineWrite(r) {
		return false
	}
	for i := range m.c.State.WriteBuf {
		w := &m.c.State.WriteBuf[i]
		if w.Line == r.Line && w.PID != r.PID {
			return false
		}
	}
	return true
}

func mergeWriteBufEntry(w *writeBufEntry, r *request) {
	wStart, wEnd := w.Address, w.Address+uint64(len(w.Data))
	rStart, rEnd := r.Address, r.Address+uint64(len(r.Data))
	start := min(wStart, rStart)
	end := max(wEnd, rEnd)
	size := int(end - start)

	data := make([]byte, size)
	mask := make([]bool, size)
	wOff := int(wStart - start)
	for i, b := range w.Data {
		if w.DirtyMask == nil || w.DirtyMask[i] {
			data[wOff+i] = b
			mask[wOff+i] = true
		}
	}
	rOff := int(rStart - start)
	for i, b := range r.Data {
		if r.DirtyMask == nil || r.DirtyMask[i] {
			data[rOff+i] = b
			mask[rOff+i] = true
		}
	}
	w.Address = start
	w.Data = data
	w.DirtyMask = mask
}

// issuePartialWriteNoAlloc handles a partial-line write miss without RFO fetch
// or cache allocation: the byte-masked write coalesces into an unsent posted
// write-buffer entry for the same line if present, otherwise appends to the
// posted write buffer, and acknowledges in the cache's clock domain after
// BankLatency.
func (m *pipeline) issuePartialWriteNoAlloc(r *request, now uint64) bool {
	c := m.c
	s := &c.State
	merged := false
	for i := range s.WriteBuf {
		w := &s.WriteBuf[i]
		if !w.Sent && w.PID == r.PID && w.Line == r.Line {
			mergeWriteBufEntry(w, r)
			merged = true
			break
		}
	}
	if !merged {
		if len(s.WriteBuf) >= c.Spec.WriteBufferCapacity {
			return false
		}
		s.WriteBuf = append(s.WriteBuf, writeBufEntry{
			PID:        r.PID,
			Line:       r.Line,
			Address:    r.Address,
			Data:       slices.Clone(r.Data),
			DirtyMask:  slices.Clone(r.DirtyMask),
			ParentTask: r.RecvTaskID,
		})
	}
	r.SetID, r.WayID = -1, -1
	r.Phase = phaseBank
	r.ReadyAt = now + uint64(c.Spec.BankLatency)
	m.wake(r.ReadyAt)
	m.tag(r.RecvTaskID, "write-miss")
	return true
}

func (m *pipeline) applyWriteToBlock(block *cache.BlockState, slotIdx int, r *request) {
	c := m.c
	if block.DirtyMask == nil {
		block.DirtyMask = make([]bool, m.blockSize())
	}
	block.IsDirty = true
	off := r.Address - r.Line
	var vmask []bool
	if slotIdx >= 0 && slotIdx < len(c.State.ValidMasks) {
		vmask = c.State.ValidMasks[slotIdx]
	}
	if r.DirtyMask == nil {
		c.Resources.Storage.Write(block.CacheAddress+off, r.Data)
		for i := range r.Data {
			block.DirtyMask[int(off)+i] = true
			if vmask != nil {
				vmask[int(off)+i] = true
			}
		}
		if vmask != nil && !slices.Contains(vmask, false) {
			c.State.ValidMasks[slotIdx] = nil
		}
		return
	}
	cur := c.Resources.Storage.Read(block.CacheAddress+off, uint64(len(r.Data)))
	for i, b := range r.Data {
		if r.DirtyMask[i] {
			cur[i] = b
			block.DirtyMask[int(off)+i] = true
			if vmask != nil {
				vmask[int(off)+i] = true
			}
		}
	}
	c.Resources.Storage.Write(block.CacheAddress+off, cur)
	if vmask != nil && !slices.Contains(vmask, false) {
		c.State.ValidMasks[slotIdx] = nil
	}
}

func (m *pipeline) enqueueEviction(victim *cache.BlockState, parentTask uint64) bool {
	c := m.c
	s := &c.State
	if len(s.WriteBuf) >= c.Spec.WriteBufferCapacity {
		return false
	}
	data := c.Resources.Storage.Read(victim.CacheAddress, uint64(m.blockSize()))
	mask := slices.Clone(victim.DirtyMask)
	s.WriteBuf = append(s.WriteBuf, writeBufEntry{
		PID:        vm.PID(victim.PID),
		Line:       victim.Tag,
		Address:    victim.Tag,
		Data:       data,
		DirtyMask:  mask,
		ParentTask: parentTask,
	})
	victim.IsDirty = false
	victim.DirtyMask = nil
	return true
}

func preferEmptyWay(set *cache.SetState, fallback int) int {
	for _, w := range set.LRUOrder {
		b := &set.Blocks[w]
		if !b.IsValid && !b.IsLocked && b.ReadCount == 0 {
			return w
		}
	}
	return fallback
}

func (m *pipeline) insertLine(setID, wayID int, nonTemporal bool) {
	c := m.c
	dir := &c.State.Directory
	cache.DirectoryVisit(dir, setID, wayID)
	if !nonTemporal || !c.Spec.InsertNonTemporalAtLRU {
		return
	}
	set := &dir.Sets[setID]
	order := set.LRUOrder
	for i, w := range order {
		if set.Blocks[w].IsValid {
			copy(order[i+1:], order[i:])
			order[i] = wayID
			return
		}
	}
}

func (m *pipeline) startFill(
	pid vm.PID, line uint64, nonTemporal bool, parentTask uint64, now uint64,
) bool {
	c := m.c
	s := &c.State
	activeFills := 0
	for i := range s.Fills {
		if !s.Fills[i].Dropped {
			activeFills++
		}
	}
	if activeFills >= c.Spec.NumMSHREntries {
		return false
	}
	setID, wayID := c.Spec.SetSelector().FindVictim(
		&s.Directory, c.Spec.NumSets, m.blockSize(), line)
	if c.Spec.InsertNonTemporalAtLRU && nonTemporal {
		wayID = preferEmptyWay(&s.Directory.Sets[setID], wayID)
	}
	victim := &s.Directory.Sets[setID].Blocks[wayID]
	if victim.IsLocked || victim.ReadCount > 0 {
		return false
	}
	if victim.IsValid && victim.IsDirty {
		if !m.enqueueEviction(victim, parentTask) {
			return false
		}
	}
	slotIdx := setID*c.Spec.NumWays + wayID
	s.WriteHits[slotIdx] = writeHitSlot{}
	s.ValidMasks[slotIdx] = nil
	victim.IsLocked = true
	victim.Tag = line
	victim.PID = uint32(pid)
	victim.IsValid = true
	victim.IsDirty = false
	victim.DirtyMask = nil
	m.insertLine(setID, wayID, nonTemporal)
	s.Fills = append(s.Fills, fillEntry{
		PID:         pid,
		Line:        line,
		SetID:       setID,
		WayID:       wayID,
		NonTemporal: nonTemporal,
		ParentTask:  parentTask,
		ReadyAt:     now + 2,
	})
	m.wake(now + 2)
	return true
}

func (m *pipeline) sendLowerFetches(now uint64) bool {
	c := m.c
	s := &c.State
	inFlight := 0
	for i := range s.Fills {
		if s.Fills[i].Sent {
			inFlight++
		}
	}
	sent := 0
	for i := range s.Fills {
		if sent >= c.Spec.NumReqPerCycle || inFlight >= c.Spec.MaxInFlightFetches ||
			!c.Ports.Bottom.CanSend() {
			break
		}
		f := &s.Fills[i]
		if f.Sent || f.Dropped || f.ReadyAt > now {
			continue
		}
		if m.hasWriteBufLine(f.Line) {
			continue
		}
		msg := messaging.Msg{
			ID:  c.NewID(),
			Src: c.Ports.Bottom.AsRemote(),
			Dst: c.Spec.Bottom.Find(f.Line),
			Payload: memprotocol.ReadReq{
				PID:            f.PID,
				Address:        f.Line,
				AccessByteSize: uint64(m.blockSize()),
				NonTemporal:    f.NonTemporal,
			},
			TrafficBytes: 12,
		}
		f.LowerID = msg.ID
		f.TaskID = c.TaskTracker().StartReqOut(c, msg, f.ParentTask)
		f.Sent = true
		c.Ports.Bottom.Send(msg)
		inFlight++
		sent++
	}
	return sent > 0
}

func (m *pipeline) sendLowerWrites() bool {
	c := m.c
	s := &c.State
	inFlight := 0
	var inFlightLines []uint64
	for i := range s.WriteBuf {
		if s.WriteBuf[i].Sent {
			inFlight++
			inFlightLines = append(inFlightLines, s.WriteBuf[i].Line)
		}
	}
	sent := 0
	for i := range s.WriteBuf {
		if sent >= c.Spec.NumReqPerCycle || inFlight >= c.Spec.MaxInFlightWrites ||
			!c.Ports.Bottom.CanSend() {
			break
		}
		w := &s.WriteBuf[i]
		if w.Sent {
			continue
		}
		// Keep at most one lower write in flight per line so ordering is exact.
		if slices.Contains(inFlightLines, w.Line) {
			continue
		}
		msg := messaging.Msg{
			ID:  c.NewID(),
			Src: c.Ports.Bottom.AsRemote(),
			Dst: c.Spec.Bottom.Find(w.Address),
			Payload: memprotocol.WriteReq{
				PID:       w.PID,
				Address:   w.Address,
				Data:      w.Data,
				DirtyMask: w.DirtyMask,
			},
			TrafficBytes: 12 + len(w.Data),
		}
		w.LowerID = msg.ID
		if w.ParentTask != 0 {
			w.TaskID = c.TaskTracker().StartReqOut(c, msg, w.ParentTask)
		}
		w.Sent = true
		c.Ports.Bottom.Send(msg)
		inFlight++
		inFlightLines = append(inFlightLines, w.Line)
		sent++
	}
	return sent > 0
}

func (m *pipeline) receiveBottom(now uint64) bool {
	c := m.c
	taken := 0
	for ; taken < c.Spec.NumReqPerCycle; taken++ {
		msg, ok := c.Ports.Bottom.PeekIncoming()
		if !ok {
			break
		}
		c.Ports.Bottom.RetrieveIncoming()
		switch rsp := msg.Payload.(type) {
		case memprotocol.DataReadyRsp:
			m.completeFill(msg.RspTo, rsp.Data, now)
		case memprotocol.WriteDoneRsp:
			m.completeLowerWrite(msg.RspTo)
		default:
			panic("wnacache: unexpected bottom response")
		}
	}
	return taken > 0
}

func (m *pipeline) completeFill(rspTo uint64, data []byte, now uint64) {
	c := m.c
	s := &c.State
	idx := slices.IndexFunc(s.Fills, func(f fillEntry) bool { return f.LowerID == rspTo })
	if idx < 0 {
		return
	}
	f := s.Fills[idx]
	s.Fills = slices.Delete(s.Fills, idx, idx+1)
	if f.TaskID != 0 {
		c.TaskTracker().EndReqOut(f.TaskID)
	}
	if f.Dropped {
		return
	}
	block := &s.Directory.Sets[f.SetID].Blocks[f.WayID]
	buf, dirtyMask, isDirty := mergePreservedDirty(f, data)
	lockAssigned := m.applyFillToWaiters(f, buf, &dirtyMask, &isDirty, now)
	c.Resources.Storage.Write(block.CacheAddress, buf)
	block.IsDirty = isDirty
	block.DirtyMask = dirtyMask
	if slotIdx := f.SetID*c.Spec.NumWays + f.WayID; slotIdx < len(s.ValidMasks) {
		s.ValidMasks[slotIdx] = nil
	}
	if !lockAssigned {
		block.IsLocked = false
	}
}

func mergePreservedDirty(f fillEntry, data []byte) ([]byte, []bool, bool) {
	buf := slices.Clone(data)
	if f.PreserveDirtyMask == nil {
		return buf, nil, false
	}
	dirtyMask := slices.Clone(f.PreserveDirtyMask)
	isDirty := false
	for j, d := range f.PreserveDirtyMask {
		if d && j < len(buf) && j < len(f.PreserveDirtyData) {
			buf[j] = f.PreserveDirtyData[j]
			isDirty = true
		}
	}
	return buf, dirtyMask, isDirty
}

func (m *pipeline) applyFillToWaiters(
	f fillEntry, buf []byte, dirtyMask *[]bool, isDirty *bool, now uint64,
) bool {
	c := m.c
	s := &c.State
	lockAssigned := false
	for i := range s.Requests {
		r := &s.Requests[i]
		if r.Phase != phaseWaitFill || r.PID != f.PID || r.Line != f.Line {
			continue
		}
		off := int(r.Address - r.Line)
		if !r.IsWrite {
			r.ReadData = slices.Clone(buf[off : off+int(r.Size)])
		} else {
			if *dirtyMask == nil {
				*dirtyMask = make([]bool, m.blockSize())
			}
			*isDirty = true
			for j, b := range r.Data {
				if r.DirtyMask == nil || r.DirtyMask[j] {
					buf[off+j] = b
					(*dirtyMask)[off+j] = true
				}
			}
		}
		if !lockAssigned {
			r.SetID, r.WayID = f.SetID, f.WayID
			r.FillLock = true
			lockAssigned = true
		} else {
			r.SetID, r.WayID = -1, -1
			r.FillLock = false
		}
		r.Phase = phaseBank
		// Fill writes the bank array and resolves through the MSHR response
		// stage before returning to Top (+2 cycles over BankLatency).
		r.ReadyAt = now + uint64(c.Spec.BankLatency) + 2
		m.wake(r.ReadyAt)
	}
	return lockAssigned
}

func (m *pipeline) completeLowerWrite(rspTo uint64) {
	c := m.c
	s := &c.State
	idx := slices.IndexFunc(s.WriteBuf, func(w writeBufEntry) bool { return w.LowerID == rspTo })
	if idx < 0 {
		return
	}
	w := s.WriteBuf[idx]
	s.WriteBuf = slices.Delete(s.WriteBuf, idx, idx+1)
	if w.TaskID != 0 {
		c.TaskTracker().EndReqOut(w.TaskID)
	}
}
