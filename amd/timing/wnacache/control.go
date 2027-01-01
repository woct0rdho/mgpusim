package wnacache

import (
	"github.com/sarchlab/akita/v5/mem/memcontrolprotocol"
	"github.com/sarchlab/akita/v5/mem/vm"
	"github.com/sarchlab/akita/v5/sim/messaging"
)

func (m *pipeline) matches(r memcontrolprotocol.Req, pid vm.PID, line uint64) bool {
	if r.PID != 0 && r.PID != pid {
		return false
	}
	k := m.c.Spec.Log2BlockSize
	if r.HasRange {
		first, last := r.Range.Bounds(k)
		return first <= line && line <= last
	}
	for _, a := range r.Addresses {
		if a>>k == line>>k {
			return true
		}
	}
	return len(r.Addresses) == 0
}

func (m *pipeline) invalidate(r memcontrolprotocol.Req) {
	s := &m.c.State
	for i := range s.Directory.Sets {
		set := &s.Directory.Sets[i]
		for j := range set.Blocks {
			b := &set.Blocks[j]
			if b.IsValid && m.matches(r, vm.PID(b.PID), b.Tag) {
				b.IsValid = false
				b.IsDirty = false
				b.DirtyMask = nil
				if idx := i*m.c.Spec.NumWays + j; idx < len(s.ValidMasks) {
					s.ValidMasks[idx] = nil
				}
			}
		}
	}
}

func (m *pipeline) planFlush(r memcontrolprotocol.Req) {
	s := &m.c.State
	s.FlushQueue = s.FlushQueue[:0]
	for setID := range s.Directory.Sets {
		set := &s.Directory.Sets[setID]
		for wayID := range set.Blocks {
			b := &set.Blocks[wayID]
			if b.IsValid && b.IsDirty && m.matches(r, vm.PID(b.PID), b.Tag) {
				s.FlushQueue = append(s.FlushQueue, setID*m.c.Spec.NumWays+wayID)
			}
		}
	}
}

func (m *pipeline) pumpFlushQueue() bool {
	s := &m.c.State
	pushed := false
	for len(s.FlushQueue) > 0 && len(s.WriteBuf) < m.c.Spec.WriteBufferCapacity {
		idx := s.FlushQueue[0]
		setID := idx / m.c.Spec.NumWays
		wayID := idx % m.c.Spec.NumWays
		b := &s.Directory.Sets[setID].Blocks[wayID]
		if b.IsValid && b.IsDirty {
			if !m.enqueueEviction(b, 0) {
				break
			}
			pushed = true
		}
		s.FlushQueue = s.FlushQueue[1:]
	}
	return pushed
}

func (m *pipeline) control(now uint64) bool {
	c := m.c
	s := &c.State
	if s.Control.ID != 0 {
		return m.finishControl(now)
	}
	msg, ok := c.Ports.Control.PeekIncoming()
	if !ok || !c.Ports.Control.CanSend() {
		return false
	}
	r := msg.Payload.(memcontrolprotocol.Req)
	c.Ports.Control.RetrieveIncoming()
	err := ""
	switch r.Command {
	case memcontrolprotocol.CmdPause:
		if !s.Paused {
			s.Paused = true
			s.PausedAt = now
		}
	case memcontrolprotocol.CmdEnable:
		m.resume(now)
	case memcontrolprotocol.CmdDrain:
		m.resume(now)
		s.Control = msg
		return true
	case memcontrolprotocol.CmdReset:
		m.reset()
	case memcontrolprotocol.CmdInvalidate:
		err = m.handleInvalidate(r)
	case memcontrolprotocol.CmdFlush:
		var started bool
		started, err = m.handleFlush(msg, r)
		if started {
			return true
		}
	default:
		err = memcontrolprotocol.ErrUnsupported
	}
	m.ack(msg, err)
	return true
}

func (m *pipeline) handleInvalidate(r memcontrolprotocol.Req) string {
	if err := r.AddressingError(); err != "" {
		return err
	}
	if !m.c.State.Paused {
		return memcontrolprotocol.ErrMustBePausedOrDrained
	}
	m.invalidate(r)
	return ""
}

func (m *pipeline) handleFlush(msg messaging.Msg, r memcontrolprotocol.Req) (bool, string) {
	if err := r.AddressingError(); err != "" {
		return false, err
	}
	if !m.c.State.Paused && !r.HasAddressFilter() {
		return false, memcontrolprotocol.ErrMustBePausedOrDrained
	}
	m.c.State.Control = msg
	m.planFlush(r)
	m.pumpFlushQueue()
	return true, ""
}

func (m *pipeline) finishControl(now uint64) bool {
	s := &m.c.State
	r := s.Control.Payload.(memcontrolprotocol.Req)
	switch r.Command {
	case memcontrolprotocol.CmdDrain:
		if len(s.Requests) > 0 || len(s.Fills) > 0 || len(s.WriteBuf) > 0 {
			return false
		}
		if !m.c.Ports.Control.CanSend() {
			return false
		}
		s.Paused = true
		s.PausedAt = now
	case memcontrolprotocol.CmdFlush:
		pushed := m.pumpFlushQueue()
		if len(s.FlushQueue) > 0 || len(s.WriteBuf) > 0 {
			return pushed
		}
		if !m.c.Ports.Control.CanSend() {
			return pushed
		}
	}
	m.ack(s.Control, "")
	s.Control = messaging.Msg{}
	return true
}

func (m *pipeline) resume(now uint64) {
	s := &m.c.State
	if !s.Paused {
		return
	}
	delta := now - s.PausedAt
	for i := range s.Requests {
		r := &s.Requests[i]
		if r.Phase == phaseDirLookup || r.Phase == phaseBank {
			r.ReadyAt += delta
			if r.ReadyAt > now {
				m.wake(r.ReadyAt)
			}
		}
	}
	for i := range s.WriteHits {
		if s.WriteHits[i].NextCycle > s.PausedAt {
			s.WriteHits[i].NextCycle += delta
		}
	}
	s.Paused = false
}

func (m *pipeline) ack(msg messaging.Msg, err string) {
	c := m.c
	r := msg.Payload.(memcontrolprotocol.Req)
	c.Ports.Control.Send(messaging.Msg{
		ID:    c.NewID(),
		RspTo: msg.ID,
		Src:   c.Ports.Control.AsRemote(),
		Dst:   msg.Src,
		Payload: memcontrolprotocol.Rsp{
			Command: r.Command,
			Success: err == "",
			Error:   err,
		},
	})
}

func (m *pipeline) reset() {
	c := m.c
	for i := range c.State.Fills {
		if c.State.Fills[i].TaskID != 0 {
			c.TaskTracker().EndReqOut(c.State.Fills[i].TaskID)
		}
	}
	for i := range c.State.WriteBuf {
		if c.State.WriteBuf[i].TaskID != 0 {
			c.TaskTracker().EndReqOut(c.State.WriteBuf[i].TaskID)
		}
	}
	for i := range c.State.Requests {
		c.TaskTracker().EndReqIn(c.State.Requests[i].RecvTaskID)
	}
	c.State.Initialize(c)
	for _, p := range []messaging.Port{c.Ports.Top, c.Ports.Bottom} {
		for {
			if _, ok := p.RetrieveIncoming(); !ok {
				break
			}
		}
	}
}
