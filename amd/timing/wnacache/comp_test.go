package wnacache

import (
	"bytes"
	"path/filepath"
	"testing"

	"github.com/sarchlab/akita/v5/mem"
	"github.com/sarchlab/akita/v5/mem/memcontrolprotocol"
	"github.com/sarchlab/akita/v5/mem/memprotocol"
	"github.com/sarchlab/akita/v5/sim"
	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/akita/v5/sim/messaging/direct"
	"github.com/sarchlab/akita/v5/sim/messaging/twowaybuffered"
	"github.com/sarchlab/akita/v5/sim/modeling"
	"github.com/sarchlab/akita/v5/sim/modeling/modelingtest"
)

func TestModelingContract(t *testing.T) {
	modelingtest.CheckTicking(t, (*Comp)(nil), DefaultSpec())
}

type rig struct {
	t     *testing.T
	c     *Comp
	s     *sim.Simulation
	cycle uint64
}

func newRig(t *testing.T, modify func(*Spec)) *rig {
	t.Helper()
	s := sim.MakeBuilder().WithTaskTracking().Build()
	t.Cleanup(func() {
		if err := s.Terminate(); err != nil {
			t.Error(err)
		}
	})
	cfg := DefaultSpec()
	cfg.Bottom.Destinations = []messaging.RemotePort{"Lower.Top"}
	cfg.NumSets = 4
	cfg.NumWays = 2
	cfg.DirLatency = 1
	cfg.BankLatency = 2
	cfg.TagLookupsPerCycle = 2
	if modify != nil {
		modify(&cfg)
	}
	c := modeling.MakeBuilder[*Comp](cfg).
		WithSimulation(s).
		WithResources(Resources{
			Storage: mem.MakeStorageBuilder().
				WithSimulation(s).
				WithCapacity(cfg.ByteSize()).
				Build("L2.Storage"),
		}).
		Build("L2")
	link := direct.NewConnection("Link", s, cfg.Freq)
	for _, name := range []string{"Top", "Bottom", "Control"} {
		p := twowaybuffered.MakeBuilder().WithSimulation(s).
			WithSpec(twowaybuffered.Spec{IncomingCapacity: 32, OutgoingCapacity: 32}).Build()
		c.BindPort(name, p)
		link.BindPort(p)
	}
	if err := s.Initialize(); err != nil {
		t.Fatal(err)
	}
	return &rig{t: t, c: c, s: s}
}

func (r *rig) step(n int) {
	for range n {
		r.c.Middlewares.Pipeline.step(r.cycle)
		r.cycle++
	}
}

func (r *rig) send(p messaging.Port, payload any, rspTo uint64) uint64 {
	msg := messaging.Msg{
		ID:      r.c.NewID(),
		RspTo:   rspTo,
		Src:     "Peer.Top",
		Dst:     p.AsRemote(),
		Payload: payload,
	}
	p.Deliver(msg)
	return msg.ID
}

func (r *rig) take(p messaging.Port) messaging.Msg {
	r.t.Helper()
	for range 40 {
		if msg, ok := p.RetrieveOutgoing(); ok {
			return msg
		}
		r.step(1)
	}
	r.t.Fatalf("no outgoing message on %s", p.Name())
	return messaging.Msg{}
}

func TestPartialLineWriteMissNoAllocateZeroRFO(t *testing.T) {
	r := newRig(t, nil)
	data := make([]byte, 128)
	mask := make([]bool, 128)
	for i := 0; i < 32; i++ {
		data[i] = byte(0xA0 + i)
		mask[i] = true
	}
	wid := r.send(r.c.Ports.Top, memprotocol.WriteReq{
		PID: 1, Address: 0x200, Data: data, DirtyMask: mask,
	}, 0)

	// Cache must acknowledge the partial write in its own clock domain and
	// forward a byte-masked WriteReq (NEVER a ReadReq RFO!) to Bottom.
	topRsp := r.take(r.c.Ports.Top)
	if topRsp.RspTo != wid {
		t.Fatalf("top rsp = %d, want %d", topRsp.RspTo, wid)
	}
	if _, ok := topRsp.Payload.(memprotocol.WriteDoneRsp); !ok {
		t.Fatalf("unexpected top payload %T", topRsp.Payload)
	}
	botMsg := r.take(r.c.Ports.Bottom)
	wreq, ok := botMsg.Payload.(memprotocol.WriteReq)
	if !ok {
		t.Fatalf("partial write miss sent %T to Bottom; must send WriteReq (zero RFO)", botMsg.Payload)
	}
	if wreq.Address != 0x200 || !bytes.Equal(wreq.Data[:32], data[:32]) {
		t.Fatalf("unexpected forwarded partial WriteReq: addr=%#x", wreq.Address)
	}
	// Directory must remain empty (write-no-allocate does not pollute cache).
	for _, set := range r.c.State.Directory.Sets {
		for _, blk := range set.Blocks {
			if blk.IsValid {
				t.Fatalf("partial write miss allocated line %#x", blk.Tag)
			}
		}
	}

	// A read to the same line while the posted partial write is still in flight
	// must wait until Bottom acknowledges the write, preserving coherence.
	rid := r.send(r.c.Ports.Top, memprotocol.ReadReq{
		PID: 1, Address: 0x200, AccessByteSize: 32,
	}, 0)
	r.step(10)
	if msg, ok := r.c.Ports.Bottom.PeekOutgoing(); ok {
		t.Fatalf("read bypassed in-flight posted partial write: %T", msg.Payload)
	}

	r.send(r.c.Ports.Bottom, memprotocol.WriteDoneRsp{}, botMsg.ID)
	fetchMsg := r.take(r.c.Ports.Bottom)
	if _, ok := fetchMsg.Payload.(memprotocol.ReadReq); !ok {
		t.Fatalf("expected ReadReq after posted write ack, got %T", fetchMsg.Payload)
	}
	lineData := make([]byte, 128)
	copy(lineData[:32], data[:32])
	r.send(r.c.Ports.Bottom, memprotocol.DataReadyRsp{Data: lineData}, fetchMsg.ID)
	rdRsp := r.take(r.c.Ports.Top)
	if rdRsp.RspTo != rid || !bytes.Equal(rdRsp.Payload.(memprotocol.DataReadyRsp).Data, data[:32]) {
		t.Fatalf("coherent read data mismatch")
	}
}

func TestFullLineWriteAllocatesAndFlushesOnControl(t *testing.T) {
	r := newRig(t, nil)
	full := bytes.Repeat([]byte{0x5A}, 128)
	wid := r.send(r.c.Ports.Top, memprotocol.WriteReq{
		PID: 1, Address: 0x400, Data: full,
	}, 0)
	if rsp := r.take(r.c.Ports.Top); rsp.RspTo != wid {
		t.Fatalf("write ack mismatch")
	}
	if msg, ok := r.c.Ports.Bottom.PeekOutgoing(); ok {
		t.Fatalf("full-line write miss should allocate without bottom traffic, saw %T", msg.Payload)
	}

	// Drain -> Flush -> Invalidate -> Enable must write back the dirty line.
	did := r.send(r.c.Ports.Control, memcontrolprotocol.Req{Command: memcontrolprotocol.CmdDrain}, 0)
	if rsp := r.take(r.c.Ports.Control); rsp.RspTo != did || !rsp.Payload.(memcontrolprotocol.Rsp).Success {
		t.Fatalf("drain failed: %+v", rsp)
	}
	fid := r.send(r.c.Ports.Control, memcontrolprotocol.Req{Command: memcontrolprotocol.CmdFlush}, 0)
	wb := r.take(r.c.Ports.Bottom)
	wreq, ok := wb.Payload.(memprotocol.WriteReq)
	if !ok || wreq.Address != 0x400 || !bytes.Equal(wreq.Data, full) {
		t.Fatalf("unexpected flush writeback: %+v", wb.Payload)
	}
	r.send(r.c.Ports.Bottom, memprotocol.WriteDoneRsp{}, wb.ID)
	if rsp := r.take(r.c.Ports.Control); rsp.RspTo != fid || !rsp.Payload.(memcontrolprotocol.Rsp).Success {
		t.Fatalf("flush ack failed: %+v", rsp)
	}
}

func TestCheckpointRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "wnacache.zip")
	r1 := newRig(t, nil)
	full := bytes.Repeat([]byte{0x33}, 128)
	r1.send(r1.c.Ports.Top, memprotocol.WriteReq{PID: 1, Address: 0x100, Data: full}, 0)
	r1.take(r1.c.Ports.Top)
	if err := r1.s.SaveCheckpoint(path); err != nil {
		t.Fatalf("SaveCheckpoint: %v", err)
	}

	r2 := newRig(t, nil)
	if err := r2.s.LoadCheckpoint(path); err != nil {
		t.Fatalf("LoadCheckpoint: %v", err)
	}
	rid := r2.send(r2.c.Ports.Top, memprotocol.ReadReq{PID: 1, Address: 0x100, AccessByteSize: 16}, 0)
	rsp := r2.take(r2.c.Ports.Top)
	if rsp.RspTo != rid || !bytes.Equal(rsp.Payload.(memprotocol.DataReadyRsp).Data, full[:16]) {
		t.Fatalf("post-checkpoint read hit mismatch")
	}
}

func sublineTestSpec(s *Spec) {
	s.SublineWriteAllocate = true
	s.WriteNoAllocatePartial = false
	s.NumSets = 1
	s.NumWays = 2
}

func makeSublinePattern(n int) ([]byte, []bool) {
	data := make([]byte, 128)
	mask := make([]bool, 128)
	for i := range n {
		data[i] = byte(0x40 + i)
		mask[i] = true
	}
	return data, mask
}

func TestSublineWriteAllocateZeroRFOAndCoherentReadUpgrade(t *testing.T) {
	r := newRig(t, sublineTestSpec)

	// 1. Cold 32 B partial write allocates in-cache with ZERO bottom traffic.
	data1, mask1 := makeSublinePattern(32)
	w1 := r.send(r.c.Ports.Top, memprotocol.WriteReq{PID: 1, Address: 0x0, Data: data1, DirtyMask: mask1}, 0)
	if rsp := r.take(r.c.Ports.Top); rsp.RspTo != w1 {
		t.Fatalf("w1 rsp mismatch")
	}
	if msg, ok := r.c.Ports.Bottom.PeekOutgoing(); ok {
		t.Fatalf("subline write-allocate sent %T to Bottom; want zero RFO/write", msg.Payload)
	}

	// 2. Reading already-written bytes [0:32) hits immediately with zero Bottom traffic.
	rHit := r.send(r.c.Ports.Top, memprotocol.ReadReq{PID: 1, Address: 0x0, AccessByteSize: 32}, 0)
	rspHit := r.take(r.c.Ports.Top)
	if rspHit.RspTo != rHit || !bytes.Equal(rspHit.Payload.(memprotocol.DataReadyRsp).Data, data1[:32]) {
		t.Fatalf("valid subline read hit mismatch")
	}
	if msg, ok := r.c.Ports.Bottom.PeekOutgoing(); ok {
		t.Fatalf("valid subline read hit should not touch Bottom, saw %T", msg.Payload)
	}

	// 3. Checkpoint while partially valid, then read full 128 B line (coherent upgrade).
	cpPath := filepath.Join(t.TempDir(), "subline.zip")
	if err := r.s.SaveCheckpoint(cpPath); err != nil {
		t.Fatalf("SaveCheckpoint: %v", err)
	}
	r2 := newRig(t, sublineTestSpec)
	if err := r2.s.LoadCheckpoint(cpPath); err != nil {
		t.Fatalf("LoadCheckpoint: %v", err)
	}
	rFull := r2.send(r2.c.Ports.Top, memprotocol.ReadReq{PID: 1, Address: 0x0, AccessByteSize: 128}, 0)
	fetch := r2.take(r2.c.Ports.Bottom)
	if _, ok := fetch.Payload.(memprotocol.ReadReq); !ok {
		t.Fatalf("expected upgrade ReadReq, got %T", fetch.Payload)
	}
	lower := bytes.Repeat([]byte{0xEE}, 128)
	r2.send(r2.c.Ports.Bottom, memprotocol.DataReadyRsp{Data: lower}, fetch.ID)
	rspFull := r2.take(r2.c.Ports.Top)
	got := rspFull.Payload.(memprotocol.DataReadyRsp).Data
	if rspFull.RspTo != rFull || !bytes.Equal(got[:32], data1[:32]) || !bytes.Equal(got[32:], lower[32:]) {
		t.Fatalf("coherent subline upgrade read data mismatch")
	}

	// 4. Evict a dirty partial line: Bottom must receive a byte-masked WriteReq.
	r2.send(r2.c.Ports.Top, memprotocol.WriteReq{PID: 1, Address: 0x80, Data: data1, DirtyMask: mask1}, 0)
	r2.take(r2.c.Ports.Top)
	r2.send(r2.c.Ports.Top, memprotocol.WriteReq{PID: 1, Address: 0x100, Data: bytes.Repeat([]byte{0x77}, 128)}, 0)
	r2.take(r2.c.Ports.Top)
	ev := r2.take(r2.c.Ports.Bottom)
	wEv, ok := ev.Payload.(memprotocol.WriteReq)
	if !ok || wEv.Address != 0x0 || !bytes.Equal(wEv.Data[:32], data1[:32]) {
		t.Fatalf("unexpected dirty eviction: %+v", ev.Payload)
	}
	r2.send(r2.c.Ports.Bottom, memprotocol.WriteDoneRsp{}, ev.ID)
	r2.step(2)
}

func TestMSHRCoalescingNonTemporalLRUAndControlReset(t *testing.T) {
	r := newRig(t, func(s *Spec) {
		s.InsertNonTemporalAtLRU = true
		s.NumSets = 1
		s.NumWays = 2
	})
	// Two reads to the same cold line must coalesce into 1 Bottom ReadReq.
	id1 := r.send(r.c.Ports.Top, memprotocol.ReadReq{PID: 1, Address: 0x0, AccessByteSize: 16}, 0)
	id2 := r.send(r.c.Ports.Top, memprotocol.ReadReq{PID: 1, Address: 0x10, AccessByteSize: 16}, 0)
	fetch := r.take(r.c.Ports.Bottom)
	r.step(4)
	if msg, ok := r.c.Ports.Bottom.PeekOutgoing(); ok {
		t.Fatalf("MSHR did not coalesce duplicate miss, saw %T", msg.Payload)
	}
	line := make([]byte, 128)
	for i := range line {
		line[i] = byte(i)
	}
	r.send(r.c.Ports.Bottom, memprotocol.DataReadyRsp{Data: line}, fetch.ID)
	rsp1 := r.take(r.c.Ports.Top)
	rsp2 := r.take(r.c.Ports.Top)
	if rsp1.RspTo != id1 || rsp2.RspTo != id2 {
		t.Fatalf("unexpected MSHR responses: %d, %d", rsp1.RspTo, rsp2.RspTo)
	}

	// Non-temporal fill inserts at LRU so the next fill evicts it rather than 0x0.
	rNT := r.send(r.c.Ports.Top, memprotocol.ReadReq{PID: 1, Address: 0x80, AccessByteSize: 16, NonTemporal: true}, 0)
	fNT := r.take(r.c.Ports.Bottom)
	r.send(r.c.Ports.Bottom, memprotocol.DataReadyRsp{Data: line}, fNT.ID)
	if rsp := r.take(r.c.Ports.Top); rsp.RspTo != rNT {
		t.Fatalf("NT read mismatch")
	}
	r3 := r.send(r.c.Ports.Top, memprotocol.ReadReq{PID: 1, Address: 0x100, AccessByteSize: 16}, 0)
	f3 := r.take(r.c.Ports.Bottom)
	r.send(r.c.Ports.Bottom, memprotocol.DataReadyRsp{Data: line}, f3.ID)
	if rsp := r.take(r.c.Ports.Top); rsp.RspTo != r3 {
		t.Fatalf("third read mismatch")
	}
	// Line 0x0 must still be resident (hit with no Bottom fetch).
	rCheck := r.send(r.c.Ports.Top, memprotocol.ReadReq{PID: 1, Address: 0x0, AccessByteSize: 16}, 0)
	if rsp := r.take(r.c.Ports.Top); rsp.RspTo != rCheck {
		t.Fatalf("line 0x0 should still hit after NT fill eviction")
	}
	if _, ok := r.c.Ports.Bottom.PeekOutgoing(); ok {
		t.Fatalf("NT line should have been evicted instead of temporal line 0x0")
	}

	// CmdPause -> CmdInvalidate -> CmdEnable -> CmdReset lifecycle.
	for _, cmd := range []memcontrolprotocol.Command{
		memcontrolprotocol.CmdPause,
		memcontrolprotocol.CmdInvalidate,
		memcontrolprotocol.CmdEnable,
		memcontrolprotocol.CmdReset,
	} {
		cid := r.send(r.c.Ports.Control, memcontrolprotocol.Req{Command: cmd}, 0)
		rsp := r.take(r.c.Ports.Control)
		if rsp.RspTo != cid || !rsp.Payload.(memcontrolprotocol.Rsp).Success {
			t.Fatalf("control command %v failed: %+v", cmd, rsp.Payload)
		}
	}
}
