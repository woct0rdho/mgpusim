package lineadapter

import (
	"bytes"
	"path/filepath"
	"testing"

	"github.com/onsi/gomega"
	"github.com/sarchlab/akita/v5/mem/memprotocol"
	"github.com/sarchlab/akita/v5/sim"
	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/akita/v5/sim/messaging/direct"
	"github.com/sarchlab/akita/v5/sim/messaging/twowaybuffered"
	"github.com/sarchlab/akita/v5/sim/modeling"
	"github.com/sarchlab/akita/v5/sim/modeling/modelingtest"
	"github.com/sarchlab/akita/v5/sim/modeling/ticking"
	"github.com/sarchlab/akita/v5/sim/timing"
)

type sinkSpec struct {
	Freq timing.Freq
}
type sinkPorts struct {
	Top messaging.Port `akita:"role=github.com/sarchlab/akita/v5/mem/memprotocol.requester"`
}
type sinkComp = ticking.Component[sinkSpec, struct{}, struct{}, sinkPorts, struct{}]

func newDelayedHarness(t *testing.T, spec Spec) (*sim.Simulation, *Comp, *sinkComp) {
	t.Helper()
	g := gomega.NewWithT(t)
	s := sim.MakeBuilder().Build()
	t.Cleanup(func() { g.Expect(s.Terminate()).To(gomega.Succeed()) })

	a := modeling.MakeBuilder[*Comp](spec).WithSimulation(s).Build("Adapter")
	sink := modeling.MakeBuilder[*sinkComp](sinkSpec{Freq: spec.Freq}).WithSimulation(s).Build("Upper")
	conn := direct.NewConnection("Link", s, spec.Freq)

	for _, name := range []string{"Top", "Bottom"} {
		p := twowaybuffered.MakeBuilder().WithSimulation(s).
			WithSpec(twowaybuffered.Spec{IncomingCapacity: 8, OutgoingCapacity: 8}).Build()
		a.BindPort(name, p)
		conn.BindPort(p)
	}
	up := twowaybuffered.MakeBuilder().WithSimulation(s).
		WithSpec(twowaybuffered.Spec{IncomingCapacity: 8, OutgoingCapacity: 8}).Build()
	sink.BindPort("Top", up)
	conn.BindPort(up)

	g.Expect(s.Initialize()).To(gomega.Succeed())
	return s, a, sink
}

func TestLatencyDelaysResponsesAndCheckpoints(t *testing.T) {
	g := gomega.NewWithT(t)
	spec := DefaultSpec()
	spec.LowerLineBytes = 128
	spec.Width = 2
	spec.Destination = "Lower.Top"
	spec.Latency = 5

	s, a, upper := newDelayedHarness(t, spec)
	readID := a.NewID()
	writeID := a.NewID()
	a.Ports.Top.Deliver(messaging.Msg{
		ID: readID, Src: upper.Ports.Top.AsRemote(),
		Payload: memprotocol.ReadReq{Address: 128, AccessByteSize: 128, PID: 1},
	})
	a.Ports.Top.Deliver(messaging.Msg{
		ID: writeID, Src: upper.Ports.Top.AsRemote(),
		Payload: memprotocol.WriteReq{Address: 256, Data: make([]byte, 128), PID: 1},
	})
	g.Expect(modelingtest.Tick(a)).To(gomega.BeTrue())

	rFrag, ok := a.Ports.Bottom.RetrieveOutgoing()
	g.Expect(ok).To(gomega.BeTrue())
	wFrag, ok := a.Ports.Bottom.RetrieveOutgoing()
	g.Expect(ok).To(gomega.BeTrue())

	payload := bytes.Repeat([]byte{0x5a}, 128)
	a.Ports.Bottom.Deliver(messaging.Msg{
		ID: a.NewID(), RspTo: rFrag.ID, Payload: memprotocol.DataReadyRsp{Data: payload},
	})
	a.Ports.Bottom.Deliver(messaging.Msg{
		ID: a.NewID(), RspTo: wFrag.ID, Payload: memprotocol.WriteDoneRsp{},
	})
	g.Expect(modelingtest.Tick(a)).To(gomega.BeTrue())

	// Responses must remain buffered inside DelayedResponses until cycle 5.
	_, ok = a.Ports.Top.PeekOutgoing()
	g.Expect(ok).To(gomega.BeFalse())
	g.Expect(a.State.DelayedResponses).To(gomega.HaveLen(2))
	g.Expect(a.State.DelayedResponses[0].ReadyCycle).To(gomega.Equal(uint64(5)))

	path := filepath.Join(t.TempDir(), "delayed.zip")
	g.Expect(s.SaveCheckpoint(path)).To(gomega.Succeed())

	replay, b, replayUpper := newDelayedHarness(t, spec)
	g.Expect(replay.LoadCheckpoint(path)).To(gomega.Succeed())
	g.Expect(b.State.DelayedResponses).To(gomega.HaveLen(2))

	// Scheduled TickAt(5 cycles) must survive checkpoint and deliver both
	// responses to Upper.Top once cycle 5 arrives.
	g.Expect(replay.Run()).To(gomega.Succeed())
	g.Expect(spec.Freq.Cycle(b.CurrentTime())).To(gomega.BeNumerically(">=", uint64(5)))
	g.Expect(b.State.DelayedResponses).To(gomega.BeEmpty())

	rsp1, ok := replayUpper.Ports.Top.RetrieveIncoming()
	g.Expect(ok).To(gomega.BeTrue())
	g.Expect(rsp1.RspTo).To(gomega.Equal(readID))
	g.Expect(rsp1.Payload).To(gomega.Equal(memprotocol.DataReadyRsp{Data: payload}))

	rsp2, ok := replayUpper.Ports.Top.RetrieveIncoming()
	g.Expect(ok).To(gomega.BeTrue())
	g.Expect(rsp2.RspTo).To(gomega.Equal(writeID))
	g.Expect(rsp2.Payload).To(gomega.Equal(memprotocol.WriteDoneRsp{}))
}

func TestWriteWidthCapsWritesBelowReadWidth(t *testing.T) {
	g := gomega.NewWithT(t)
	spec := DefaultSpec()
	spec.LowerLineBytes = 128
	spec.Width = 2
	spec.WriteWidth = 1
	spec.Destination = "GL2.Top"

	_, a := newAdapterWithSpec(t, false, spec, nil)

	// Two 128 B writes: WriteWidth=1 must cap issuance to 1 write/cycle.
	for _, addr := range []uint64{0, 128} {
		a.Ports.Top.Deliver(messaging.Msg{
			ID: a.NewID(), Src: "GL1.Bottom",
			Payload: memprotocol.WriteReq{Address: addr, Data: make([]byte, 128)},
		})
	}
	g.Expect(modelingtest.Tick(a)).To(gomega.BeTrue())
	w1, ok := a.Ports.Bottom.RetrieveOutgoing()
	g.Expect(ok).To(gomega.BeTrue())
	g.Expect(w1.Payload.(memprotocol.WriteReq).Address).To(gomega.Equal(uint64(0)))
	_, ok = a.Ports.Bottom.PeekOutgoing()
	g.Expect(ok).To(gomega.BeFalse())

	g.Expect(modelingtest.Tick(a)).To(gomega.BeTrue())
	w2, ok := a.Ports.Bottom.RetrieveOutgoing()
	g.Expect(ok).To(gomega.BeTrue())
	g.Expect(w2.Payload.(memprotocol.WriteReq).Address).To(gomega.Equal(uint64(128)))

	// Two 128 B reads: Width=2 must still issue both in a single cycle.
	for _, addr := range []uint64{256, 384} {
		a.Ports.Top.Deliver(messaging.Msg{
			ID: a.NewID(), Src: "GL1.Bottom",
			Payload: memprotocol.ReadReq{Address: addr, AccessByteSize: 128},
		})
	}
	g.Expect(modelingtest.Tick(a)).To(gomega.BeTrue())
	r1, ok := a.Ports.Bottom.RetrieveOutgoing()
	g.Expect(ok).To(gomega.BeTrue())
	r2, ok := a.Ports.Bottom.RetrieveOutgoing()
	g.Expect(ok).To(gomega.BeTrue())
	g.Expect(r1.Payload.(memprotocol.ReadReq).Address).To(gomega.Equal(uint64(256)))
	g.Expect(r2.Payload.(memprotocol.ReadReq).Address).To(gomega.Equal(uint64(384)))
}

func TestForceNonTemporal(t *testing.T) {
	g := gomega.NewWithT(t)
	spec := DefaultSpec()
	spec.LowerLineBytes = 64
	spec.Width = 4
	spec.Destination = "MALL.Top"
	spec.ForceNonTemporal = true

	_, a := newAdapterWithSpec(t, false, spec, nil)
	a.Ports.Top.Deliver(messaging.Msg{
		ID: a.NewID(), Src: "AT.Bottom",
		Payload: memprotocol.ReadReq{Address: 192, AccessByteSize: 64, NonTemporal: false},
	})
	g.Expect(modelingtest.Tick(a)).To(gomega.BeTrue())
	forced, ok := a.Ports.Bottom.RetrieveOutgoing()
	g.Expect(ok).To(gomega.BeTrue())
	g.Expect(forced.Dst).To(gomega.Equal(messaging.RemotePort("MALL.Top")))
	g.Expect(forced.Payload.(memprotocol.ReadReq).NonTemporal).To(gomega.BeTrue())
}

func independentChannelSpec() Spec {
	spec := DefaultSpec()
	spec.LowerLineBytes = 64
	spec.Width = 2
	spec.ReadBeatBytes = 64
	spec.WriteBeatBytes = 64
	spec.WriteHeaderCycles = 1
	spec.SkipCleanWriteFragments = true
	spec.Destination = "MALL.Top"
	return spec
}

func drainBottomOutgoing(a *Comp) []messaging.Msg {
	var out []messaging.Msg
	for {
		msg, ok := a.Ports.Bottom.RetrieveOutgoing()
		if !ok {
			return out
		}
		out = append(out, msg)
	}
}

func TestIndependentChannelsSkipCleanAndCheckpoint(t *testing.T) {
	g := gomega.NewWithT(t)
	spec := independentChannelSpec()
	s, a, upper := newDelayedHarness(t, spec)

	// 128 B masked write with only upper 64 B dirty: lower clean 64 B must be
	// skipped, issuing only the upper 64 B fragment plus 1 header beat while a
	// concurrent read issues immediately on the independent read channel.
	mask := make([]bool, 128)
	for i := 64; i < 128; i++ {
		mask[i] = true
	}
	rid := a.NewID()
	a.Ports.Top.Deliver(messaging.Msg{
		ID: a.NewID(), Src: upper.Ports.Top.AsRemote(),
		Payload: memprotocol.WriteReq{Address: 0x200, Data: make([]byte, 128), DirtyMask: mask},
	})
	a.Ports.Top.Deliver(messaging.Msg{
		ID: rid, Src: upper.Ports.Top.AsRemote(),
		Payload: memprotocol.ReadReq{Address: 0x400, AccessByteSize: 128},
	})
	g.Expect(modelingtest.Tick(a)).To(gomega.BeTrue())
	g.Expect(a.State.WriteBeatsLeft).To(gomega.Equal(1))

	outMsgs := drainBottomOutgoing(a)
	g.Expect(outMsgs).To(gomega.HaveLen(2))
	var r1ID, wID uint64
	for _, msg := range outMsgs {
		switch p := msg.Payload.(type) {
		case memprotocol.ReadReq:
			g.Expect(p.Address).To(gomega.Equal(uint64(0x400)))
			r1ID = msg.ID
		case memprotocol.WriteReq:
			g.Expect(p.Address).To(gomega.Equal(uint64(0x240)))
			g.Expect(p.Data).To(gomega.HaveLen(64))
			wID = msg.ID
		}
	}
	g.Expect(r1ID).NotTo(gomega.BeZero())
	g.Expect(wID).NotTo(gomega.BeZero())

	// Checkpoint mid-transfer while WriteBeatsLeft=1 and ReadNextOffset=64.
	path := filepath.Join(t.TempDir(), "indep.zip")
	g.Expect(s.SaveCheckpoint(path)).To(gomega.Succeed())
	replay, b, replayUpper := newDelayedHarness(t, spec)
	g.Expect(replay.LoadCheckpoint(path)).To(gomega.Succeed())
	g.Expect(b.State.WriteBeatsLeft).To(gomega.Equal(1))
	g.Expect(b.State.ReadNextOffset).To(gomega.Equal(64))
	verifyReturnBeatsAfterCheckpoint(t, replay, b, replayUpper, spec, rid, r1ID)
}

func verifyReturnBeatsAfterCheckpoint(
	t *testing.T,
	replay *sim.Simulation,
	b *Comp,
	replayUpper *sinkComp,
	spec Spec,
	rid, r1ID uint64,
) {
	t.Helper()
	g := gomega.NewWithT(t)
	g.Expect(modelingtest.Tick(b)).To(gomega.BeTrue())
	r2Msg, ok := b.Ports.Bottom.RetrieveOutgoing()
	g.Expect(ok).To(gomega.BeTrue())
	g.Expect(r2Msg.Payload.(memprotocol.ReadReq).Address).To(gomega.Equal(uint64(0x440)))
	g.Expect(b.State.WriteBeatsLeft).To(gomega.Equal(0))

	b.Ports.Bottom.Deliver(messaging.Msg{
		ID: b.NewID(), RspTo: r1ID, Payload: memprotocol.DataReadyRsp{Data: bytes.Repeat([]byte{1}, 64)},
	})
	b.Ports.Bottom.Deliver(messaging.Msg{
		ID: b.NewID(), RspTo: r2Msg.ID, Payload: memprotocol.DataReadyRsp{Data: bytes.Repeat([]byte{2}, 64)},
	})
	g.Expect(modelingtest.Tick(b)).To(gomega.BeTrue())
	g.Expect(modelingtest.Tick(b)).To(gomega.BeTrue())
	g.Expect(b.State.DelayedResponses).To(gomega.HaveLen(1))
	g.Expect(b.State.DelayedResponses[0].ReadyCycle).To(gomega.Equal(uint64(1)))
	g.Expect(replay.Engine().(*timing.SerialEngine).RunUntil(spec.Freq.Period())).To(gomega.Succeed())
	g.Expect(b.State.ReturnBeatsLeft).To(gomega.Equal(1))
	g.Expect(b.State.DelayedResponses).To(gomega.BeEmpty())
	topRsp, ok := replayUpper.Ports.Top.RetrieveIncoming()
	g.Expect(ok).To(gomega.BeTrue())
	g.Expect(topRsp.RspTo).To(gomega.Equal(rid))
	g.Expect(topRsp.Payload.(memprotocol.DataReadyRsp).Data).To(gomega.HaveLen(128))
}

func TestDirtySectorWriteWidthAndBeatAccounting(t *testing.T) {
	g := gomega.NewWithT(t)
	// Per-SA GL1->GL2 link: WriteWidth=2 sectors of 64 B/cy (1 full 128 B
	// write/cy OR 2 partial 32 B single-sector writes/cy).
	spec := DefaultSpec()
	spec.LowerLineBytes = 128
	spec.Width = 2
	spec.WriteWidth = 2
	spec.WriteSectorBytes = 64
	spec.Destination = "GL2.Top"

	_, a := newAdapterWithSpec(t, false, spec, nil)
	partMask := make([]bool, 128)
	for i := 0; i < 32; i++ {
		partMask[i] = true
	}
	for _, addr := range []uint64{0, 128} {
		a.Ports.Top.Deliver(messaging.Msg{
			ID: a.NewID(), Src: "GL1.Bottom",
			Payload: memprotocol.WriteReq{Address: addr, Data: make([]byte, 128), DirtyMask: partMask},
		})
	}
	g.Expect(modelingtest.Tick(a)).To(gomega.BeTrue())
	// Both 32 B single-sector writes cost 1 sector each => both issue in 1 cy.
	_, ok1 := a.Ports.Bottom.RetrieveOutgoing()
	_, ok2 := a.Ports.Bottom.RetrieveOutgoing()
	g.Expect(ok1).To(gomega.BeTrue())
	g.Expect(ok2).To(gomega.BeTrue())

	// Full 128 B writes cost 2 sectors each => only 1 issues per cycle.
	for _, addr := range []uint64{256, 384} {
		a.Ports.Top.Deliver(messaging.Msg{
			ID: a.NewID(), Src: "GL1.Bottom",
			Payload: memprotocol.WriteReq{Address: addr, Data: make([]byte, 128)},
		})
	}
	g.Expect(modelingtest.Tick(a)).To(gomega.BeTrue())
	_, ok1 = a.Ports.Bottom.RetrieveOutgoing()
	_, ok2 = a.Ports.Bottom.RetrieveOutgoing()
	g.Expect(ok1).To(gomega.BeTrue())
	g.Expect(ok2).To(gomega.BeFalse())
}

func TestIndependentChannelWriteOnlyEmptyReadQueue(t *testing.T) {
	g := gomega.NewWithT(t)
	spec := independentChannelSpec()
	_, a, upper := newDelayedHarness(t, spec)
	a.Ports.Top.Deliver(messaging.Msg{
		ID: a.NewID(), Src: upper.Ports.Top.AsRemote(),
		Payload: memprotocol.WriteReq{Address: 0x100, Data: make([]byte, 64)},
	})
	g.Expect(modelingtest.Tick(a)).To(gomega.BeTrue())
	msg, ok := a.Ports.Bottom.RetrieveOutgoing()
	g.Expect(ok).To(gomega.BeTrue())
	g.Expect(msg.Payload.(memprotocol.WriteReq).Address).To(gomega.Equal(uint64(0x100)))
}

func TestMinWriteCyclesPacesWritesWithoutBlockingReads(t *testing.T) {
	g := gomega.NewWithT(t)
	spec := DefaultSpec()
	spec.LowerLineBytes = 128
	spec.Width = 4
	spec.WriteWidth = 1
	spec.MinWriteCycles = 2
	spec.Destination = "GL2Link.Top"

	_, a := newAdapterWithSpec(t, false, spec, nil)
	partMask := make([]bool, 128)
	for i := 0; i < 32; i++ {
		partMask[i] = true
	}
	a.Ports.Top.Deliver(messaging.Msg{
		ID: a.NewID(), Src: "GL1.Bottom",
		Payload: memprotocol.WriteReq{Address: 0x000, Data: make([]byte, 128), DirtyMask: partMask},
	})
	a.Ports.Top.Deliver(messaging.Msg{
		ID: a.NewID(), Src: "GL1.Bottom",
		Payload: memprotocol.WriteReq{Address: 0x100, Data: make([]byte, 128), DirtyMask: partMask},
	})

	// Tick 0: first partial write issues and arms 1 cooldown cycle.
	g.Expect(modelingtest.Tick(a)).To(gomega.BeTrue())
	m0, ok0 := a.Ports.Bottom.RetrieveOutgoing()
	g.Expect(ok0).To(gomega.BeTrue())
	g.Expect(m0.Payload.(memprotocol.WriteReq).Address).To(gomega.Equal(uint64(0x000)))
	_, extra := a.Ports.Bottom.RetrieveOutgoing()
	g.Expect(extra).To(gomega.BeFalse())

	// Tick 1: cooldown blocks second write even when Width=4.
	g.Expect(modelingtest.Tick(a)).To(gomega.BeTrue())
	_, ok1 := a.Ports.Bottom.RetrieveOutgoing()
	g.Expect(ok1).To(gomega.BeFalse())

	// Tick 2: second partial write issues at exact 2-cycle cadence.
	g.Expect(modelingtest.Tick(a)).To(gomega.BeTrue())
	m2, ok2 := a.Ports.Bottom.RetrieveOutgoing()
	g.Expect(ok2).To(gomega.BeTrue())
	g.Expect(m2.Payload.(memprotocol.WriteReq).Address).To(gomega.Equal(uint64(0x100)))
}

func TestPairPrefetchHitAndCheckpoint(t *testing.T) {
	g := gomega.NewWithT(t)
	spec := DefaultSpec()
	spec.Freq = timing.GHz
	spec.Width = 8
	spec.LowerLineBytes = 128
	spec.Latency = 36
	spec.PairPrefetchHitLatency = 16
	spec.Destination = "GL2.Top"

	s, a, upper := newDelayedHarness(t, spec)
	evenID := a.NewID()
	a.Ports.Top.Deliver(messaging.Msg{
		ID: evenID, Src: upper.Ports.Top.AsRemote(),
		Payload: memprotocol.ReadReq{Address: 0x200, AccessByteSize: 128},
	})
	g.Expect(modelingtest.Tick(a)).To(gomega.BeTrue())

	out := drainBottomOutgoing(a)
	g.Expect(out).To(gomega.HaveLen(2))
	var evenOutID, oddOutID uint64
	for _, msg := range out {
		r := msg.Payload.(memprotocol.ReadReq)
		if r.Address == 0x200 {
			evenOutID = msg.ID
		} else if r.Address == 0x280 {
			oddOutID = msg.ID
		}
	}
	g.Expect(evenOutID).NotTo(gomega.BeZero())
	g.Expect(oddOutID).NotTo(gomega.BeZero())

	// Deliver both lower replies, then checkpoint before the odd demand read arrives.
	a.Ports.Bottom.Deliver(messaging.Msg{
		ID: a.NewID(), RspTo: evenOutID, Payload: memprotocol.DataReadyRsp{Data: bytes.Repeat([]byte{0xAA}, 128)},
	})
	a.Ports.Bottom.Deliver(messaging.Msg{
		ID: a.NewID(), RspTo: oddOutID, Payload: memprotocol.DataReadyRsp{Data: bytes.Repeat([]byte{0xBB}, 128)},
	})
	g.Expect(modelingtest.Tick(a)).To(gomega.BeTrue())
	g.Expect(a.State.PairPrefetchLines).To(gomega.HaveLen(1))

	path := filepath.Join(t.TempDir(), "pairprefetch.zip")
	g.Expect(s.SaveCheckpoint(path)).To(gomega.Succeed())
	s2, b, replayUpper := newDelayedHarness(t, spec)
	g.Expect(s2.LoadCheckpoint(path)).To(gomega.Succeed())
	g.Expect(b.State.PairPrefetchLines).To(gomega.HaveLen(1))

	// Odd demand read hits the restored pair-prefetch buffer without hitting Bottom.
	oddID := b.NewID()
	b.Ports.Top.Deliver(messaging.Msg{
		ID: oddID, Src: replayUpper.Ports.Top.AsRemote(),
		Payload: memprotocol.ReadReq{Address: 0x280, AccessByteSize: 128},
	})
	g.Expect(modelingtest.Tick(b)).To(gomega.BeTrue())
	_, bottomSent := b.Ports.Bottom.RetrieveOutgoing()
	g.Expect(bottomSent).To(gomega.BeFalse())
	g.Expect(b.State.DelayedResponses).To(gomega.HaveLen(2))
}
