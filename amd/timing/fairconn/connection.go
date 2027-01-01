// Package fairconn provides a zero-latency Akita v5 connection with
// work-conserving per-destination round-robin arbitration. Unlike
// directconnection (which steps a single global cursor over both sender and
// receiver ports and drains each sender's buffer in bursts), fairconn keeps an
// independent round-robin cursor per destination port and grants at most one
// message per destination per arbitration pass, preventing N:M sender/receiver
// port-count mismatches from starving subsets of senders under congestion.
package fairconn

import (
	"encoding/json"
	"fmt"
	"io"
	"reflect"
	"slices"
	"sync"
	"sync/atomic"

	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/akita/v5/sim/modeling"
	"github.com/sarchlab/akita/v5/sim/timing"
)

type tickEvent struct {
	timing.EventBase
}

func init() {
	timing.RegisterEvent(tickEvent{})
}

// State holds the checkpoint-serializable runtime state of the connection.
type State struct {
	NextSrc   []int                   `json:"next_src,omitempty"`
	Scheduled []timing.VTimeInPicoSec `json:"scheduled,omitempty"`
}

// Connection delivers messages between bound ports with zero transit latency
// and per-destination round-robin arbitration.
type Connection struct {
	State State

	lock       sync.Mutex
	schedLock  sync.Mutex
	name       string
	simulation modeling.Simulation
	freq       timing.Freq

	ports   []messaging.Port
	portMap map[messaging.RemotePort]int
	pending []uint32

	// Reusable scratch slices for forward() to avoid per-tick allocations.
	scratchDst  []int
	scratchBest []int
	scratchDist []int
}

// NewConnection creates and registers a fair round-robin connection.
func NewConnection(name string, s modeling.Simulation, freq timing.Freq) *Connection {
	if s == nil {
		panic("fairconn: simulation is required")
	}
	if freq == 0 {
		panic(fmt.Sprintf("fairconn: connection %q requires a nonzero frequency", name))
	}
	conn := &Connection{
		name:       name,
		simulation: s,
		freq:       freq,
		portMap:    make(map[messaging.RemotePort]int),
	}
	s.Engine().RegisterHandler(name, conn)
	s.RegisterConnection(conn)
	return conn
}

// Name returns the connection's name.
func (c *Connection) Name() string {
	return c.name
}

// BindPort attaches an owned, named port to this connection.
func (c *Connection) BindPort(port messaging.Port) {
	c.lock.Lock()
	defer c.lock.Unlock()

	if port == nil || (reflect.ValueOf(port).Kind() == reflect.Pointer && reflect.ValueOf(port).IsNil()) {
		panic("fairconn: cannot bind a nil port")
	}
	if port.Owner() == nil {
		panic("fairconn: bind the port owner first")
	}
	if port.Connection() != nil {
		panic("fairconn: port already has a connection")
	}
	name := port.AsRemote()
	if _, exists := c.portMap[name]; exists {
		panic(fmt.Sprintf("fairconn: duplicate port name %q", name))
	}
	port.BindConnection(c)
	idx := len(c.ports)
	c.ports = append(c.ports, port)
	c.portMap[name] = idx
	c.pending = append(c.pending, 1)
	c.State.NextSrc = append(c.State.NextSrc, 0)
}

// NotifyAvailable retries delivery when a bound port frees incoming capacity.
func (c *Connection) NotifyAvailable(_ messaging.Port) {
	c.tickNow()
}

// NotifySend marks port pending and schedules a secondary tick on the current cycle.
func (c *Connection) NotifySend(port messaging.Port) {
	if port != nil {
		name := port.AsRemote()
		idx, found := c.portMap[name]
		if !found || port.Connection() != messaging.Connection(c) {
			panic(fmt.Sprintf(
				"fairconn: connection %q notified by unbound port %q", c.name, name))
		}
		atomic.StoreUint32(&c.pending[idx], 1)
	}
	c.tickNow()
}

func (c *Connection) tickNow() {
	now := c.simulation.Engine().CurrentTime()
	at := c.freq.ThisTick(now)
	c.scheduleSecondary(at)
}

func (c *Connection) tickLater() {
	now := c.simulation.Engine().CurrentTime()
	at := c.freq.NextTick(now)
	c.scheduleSecondary(at)
}

func (c *Connection) scheduleSecondary(at timing.VTimeInPicoSec) {
	c.schedLock.Lock()
	defer c.schedLock.Unlock()

	if slices.Contains(c.State.Scheduled, at) {
		return
	}
	c.State.Scheduled = append(c.State.Scheduled, at)
	ev := tickEvent{
		EventBase: timing.EventBase{
			ID:        c.simulation.NewID(),
			At:        at,
			Handler:   c.name,
			Secondary: true,
		},
	}
	c.simulation.Engine().Schedule(ev)
}

// Handle forwards ready messages on a secondary tick and schedules the next
// tick when progress was made.
func (c *Connection) Handle(e timing.Event) {
	c.schedLock.Lock()
	if idx := slices.Index(c.State.Scheduled, e.Time()); idx >= 0 {
		c.State.Scheduled = slices.Delete(c.State.Scheduled, idx, idx+1)
	}
	c.schedLock.Unlock()

	if c.forward() {
		c.tickLater()
	}
}

func (c *Connection) ensureScratch(n int) {
	if len(c.scratchDst) < n {
		c.scratchDst = make([]int, n)
		c.scratchBest = make([]int, n)
		c.scratchDist = make([]int, n)
	}
	if len(c.State.NextSrc) < n {
		next := make([]int, n)
		copy(next, c.State.NextSrc)
		c.State.NextSrc = next
	}
}

func (c *Connection) forward() bool {
	n := len(c.ports)
	if n == 0 {
		return false
	}
	c.ensureScratch(n)
	anyMoved := false

	for {
		c.selectBestSenders(n)
		if !c.deliverBestSenders(n) {
			break
		}
		anyMoved = true
	}
	return anyMoved
}

func (c *Connection) selectBestSenders(n int) {
	for i := range n {
		c.scratchBest[i] = -1
		c.scratchDist[i] = n + 1
	}
	for srcIdx := range n {
		if atomic.LoadUint32(&c.pending[srcIdx]) == 0 {
			continue
		}
		srcPort := c.ports[srcIdx]
		head, ok := srcPort.PeekOutgoing()
		if !ok {
			atomic.StoreUint32(&c.pending[srcIdx], 0)
			if _, ok2 := srcPort.PeekOutgoing(); ok2 {
				atomic.StoreUint32(&c.pending[srcIdx], 1)
			}
			continue
		}
		dstIdx, found := c.portMap[head.Dst]
		if !found {
			panic(fmt.Sprintf("fairconn: port %s not found on %s", head.Dst, c.name))
		}
		if !c.ports[dstIdx].CanDeliver() {
			continue
		}
		dist := srcIdx - c.State.NextSrc[dstIdx]
		if dist < 0 {
			dist += n
		}
		if dist < c.scratchDist[dstIdx] {
			c.scratchDist[dstIdx] = dist
			c.scratchBest[dstIdx] = srcIdx
		}
	}
}

func (c *Connection) deliverBestSenders(n int) bool {
	passMoved := false
	for dstIdx := range n {
		srcIdx := c.scratchBest[dstIdx]
		if srcIdx < 0 {
			continue
		}
		srcPort := c.ports[srcIdx]
		head, ok := srcPort.PeekOutgoing()
		if !ok {
			continue
		}
		dstPort := c.ports[dstIdx]
		if !dstPort.CanDeliver() {
			continue
		}
		dstPort.Deliver(head)
		srcPort.RetrieveOutgoing()
		c.State.NextSrc[dstIdx] = (srcIdx + 1) % n
		passMoved = true
	}
	return passMoved
}

// SaveCheckpoint serializes the connection's round-robin cursors and pending
// tick schedule.
func (c *Connection) SaveCheckpoint(w io.Writer) error {
	c.schedLock.Lock()
	defer c.schedLock.Unlock()
	return json.NewEncoder(w).Encode(c.State)
}

// LoadCheckpoint restores the connection's state and marks every bound port
// pending so buffered messages are reconsidered after restore.
func (c *Connection) LoadCheckpoint(r io.Reader) error {
	c.schedLock.Lock()
	defer c.schedLock.Unlock()
	if err := json.NewDecoder(r).Decode(&c.State); err != nil {
		return err
	}
	c.ensureScratch(len(c.ports))
	for i := range c.pending {
		atomic.StoreUint32(&c.pending[i], 1)
	}
	return nil
}
