package fairconn

import (
	"bytes"
	"fmt"
	"slices"
	"testing"

	"github.com/sarchlab/akita/v5/mem/memprotocol"
	"github.com/sarchlab/akita/v5/sim"
	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/akita/v5/sim/messaging/twowaybuffered"
	"github.com/sarchlab/akita/v5/sim/timing"
)

type dummyOwner struct {
	name string
}

func (o *dummyOwner) Name() string                    { return o.name }
func (o *dummyOwner) BindPort(string, messaging.Port) {}
func (o *dummyOwner) NotifyRecv(messaging.Port)       {}
func (o *dummyOwner) NotifyPortFree(messaging.Port)   {}

func makePort(s *sim.Simulation, owner string, cap int) messaging.Port {
	p := twowaybuffered.MakeBuilder().
		WithSimulation(s).
		WithSpec(twowaybuffered.Spec{IncomingCapacity: cap, OutgoingCapacity: cap}).
		Build()
	p.BindOwner(&dummyOwner{name: owner}, owner+".Port")
	return p
}

func sendRead(s *sim.Simulation, src, dst messaging.Port, addr uint64) {
	src.Send(messaging.Msg{
		ID:      s.NewID(),
		Src:     src.AsRemote(),
		Dst:     dst.AsRemote(),
		Payload: memprotocol.ReadReq{Address: addr},
	})
}

func TestFairConnEqualGrantsUnderCongestion(t *testing.T) {
	s := sim.MakeBuilder().Build()
	t.Cleanup(func() {
		if err := s.Terminate(); err != nil {
			t.Error(err)
		}
	})
	conn := NewConnection("FairXbar", s, timing.GHz)

	// 10 senders + 4 receivers (same 10:4 geometry as gfx1151 SA L0->GL1).
	const numSenders, numReceivers, msgsPerSender, rounds = 10, 4, 20, 50
	senders := make([]messaging.Port, numSenders)
	receivers := make([]messaging.Port, numReceivers)
	for i := range numSenders {
		senders[i] = makePort(s, fmt.Sprintf("S%d", i), 64)
		conn.BindPort(senders[i])
		if i < numReceivers {
			receivers[i] = makePort(s, fmt.Sprintf("R%d", i), 1)
			conn.BindPort(receivers[i])
		}
	}
	if err := s.Initialize(); err != nil {
		t.Fatal(err)
	}
	for i := range numSenders {
		for m := range msgsPerSender {
			sendRead(s, senders[i], receivers[0], uint64(i*1000+m))
		}
	}

	eng := s.Engine().(*timing.SerialEngine)
	counts := make([]int, numSenders)
	total := 0
	for r := 1; r <= rounds; r++ {
		if err := eng.RunUntil(timing.VTimeInPicoSec(r) * timing.GHz.Period()); err != nil {
			t.Fatal(err)
		}
		if msg, ok := receivers[0].RetrieveIncoming(); ok {
			counts[int(msg.Payload.(memprotocol.ReadReq).Address)/1000]++
			total++
		}
	}
	if total != rounds {
		t.Fatalf("delivered %d messages, want %d", total, rounds)
	}
	if slices.Max(counts)-slices.Min(counts) > 1 {
		t.Fatalf("unfair grant distribution %v", counts)
	}
}

func TestFairConnCheckpointRoundTrip(t *testing.T) {
	s1 := sim.MakeBuilder().Build()
	t.Cleanup(func() {
		if err := s1.Terminate(); err != nil {
			t.Error(err)
		}
	})
	c1 := NewConnection("FairXbar", s1, timing.GHz)
	pA := makePort(s1, "A", 4)
	pB := makePort(s1, "B", 1)
	c1.BindPort(pA)
	c1.BindPort(pB)
	if err := s1.Initialize(); err != nil {
		t.Fatal(err)
	}
	sendRead(s1, pA, pB, 1)
	if err := s1.Engine().(*timing.SerialEngine).RunUntil(timing.GHz.Period()); err != nil {
		t.Fatal(err)
	}

	var buf bytes.Buffer
	if err := c1.SaveCheckpoint(&buf); err != nil {
		t.Fatal(err)
	}

	s2 := sim.MakeBuilder().Build()
	t.Cleanup(func() {
		if err := s2.Terminate(); err != nil {
			t.Error(err)
		}
	})
	c2 := NewConnection("FairXbar", s2, timing.GHz)
	c2.BindPort(makePort(s2, "A", 4))
	c2.BindPort(makePort(s2, "B", 1))
	if err := s2.Initialize(); err != nil {
		t.Fatal(err)
	}
	if err := c2.LoadCheckpoint(&buf); err != nil {
		t.Fatal(err)
	}
	if len(c2.State.NextSrc) != len(c1.State.NextSrc) || c2.State.NextSrc[1] != c1.State.NextSrc[1] {
		t.Fatalf("restored NextSrc=%v, want %v", c2.State.NextSrc, c1.State.NextSrc)
	}
}

func TestFairConnIndependentDestinationsNonInterference(t *testing.T) {
	s := sim.MakeBuilder().Build()
	t.Cleanup(func() {
		if err := s.Terminate(); err != nil {
			t.Error(err)
		}
	})
	conn := NewConnection("FairXbar", s, timing.GHz)
	s0 := makePort(s, "S0", 16)
	s1 := makePort(s, "S1", 16)
	rBlocked := makePort(s, "RBlocked", 1)
	rFree := makePort(s, "RFree", 16)
	for _, p := range []messaging.Port{s0, s1, rBlocked, rFree} {
		conn.BindPort(p)
	}
	if err := s.Initialize(); err != nil {
		t.Fatal(err)
	}
	// Saturate rBlocked (cap=1, never drained) from S0, while S1 sends 5
	// messages to rFree: S1->rFree must deliver 1 msg/cycle with zero stall.
	for i := range 4 {
		sendRead(s, s0, rBlocked, uint64(i))
	}
	for i := range 5 {
		sendRead(s, s1, rFree, uint64(100+i))
	}
	eng := s.Engine().(*timing.SerialEngine)
	if err := eng.RunUntil(6 * timing.GHz.Period()); err != nil {
		t.Fatal(err)
	}
	got := 0
	for {
		if _, ok := rFree.RetrieveIncoming(); !ok {
			break
		}
		got++
	}
	if got != 5 {
		t.Fatalf("rFree received %d messages while rBlocked was full, want 5", got)
	}
}
