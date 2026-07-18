package cu

import (
	"testing"

	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/kernels"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

func TestWavefrontStateTrackerClassifiesReadyStates(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		wf   *wavefront.Wavefront
		want string
	}{
		{
			name: "fetch wait",
			wf: func() *wavefront.Wavefront {
				wf := newTestTrackedWavefront()
				wf.IsFetching = true
				return wf
			}(),
			want: "fetch_wait",
		},
		{
			name: "decode wait",
			wf: func() *wavefront.Wavefront {
				wf := newTestTrackedWavefront()
				wf.SetPC(0x100)
				wf.InstBufferStartPC = 0x100
				wf.InstBuffer = []byte{0, 0, 0, 0}
				return wf
			}(),
			want: "decode_wait",
		},
		{
			name: "issue wait valu",
			wf: func() *wavefront.Wavefront {
				wf := newTestTrackedWavefront()
				wf.InstToIssue = newTrackedInst("v_add_f32", insts.ExeUnitVALU)
				return wf
			}(),
			want: "issue_wait_valu",
		},
	}

	tracker := NewWavefrontStateTracker(&ComputeUnit{})
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tracker.classify(tt.wf); got != tt.want {
				t.Fatalf("classify() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestWavefrontStateTrackerClassifiesRunningStates(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		wf   *wavefront.Wavefront
		want string
	}{
		{
			name: "waitcnt",
			wf: func() *wavefront.Wavefront {
				wf := newTestTrackedWavefront()
				wf.State = wavefront.WfRunning
				wf.SetDynamicInst(newTrackedInst("s_waitcnt", insts.ExeUnitSpecial))
				return wf
			}(),
			want: "waitcnt",
		},
		{
			name: "vmem wait",
			wf: func() *wavefront.Wavefront {
				wf := newTestTrackedWavefront()
				wf.State = wavefront.WfRunning
				wf.OutstandingVectorMemAccess = 1
				wf.SetDynamicInst(newTrackedInst("flat_load_b128", insts.ExeUnitVMem))
				return wf
			}(),
			want: "vmem_wait",
		},
		{
			name: "smem wait",
			wf: func() *wavefront.Wavefront {
				wf := newTestTrackedWavefront()
				wf.State = wavefront.WfRunning
				wf.OutstandingScalarMemAccess = 1
				inst := newTrackedInst("s_load_dwordx2", insts.ExeUnitScalar)
				inst.FormatType = insts.SMEM
				wf.SetDynamicInst(inst)
				return wf
			}(),
			want: "smem_wait",
		},
		{
			name: "special clause",
			wf: func() *wavefront.Wavefront {
				wf := newTestTrackedWavefront()
				wf.State = wavefront.WfRunning
				wf.SetDynamicInst(newTrackedInst("s_clause", insts.ExeUnitSpecial))
				return wf
			}(),
			want: "special_clause",
		},
	}

	tracker := NewWavefrontStateTracker(&ComputeUnit{})
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tracker.classify(tt.wf); got != tt.want {
				t.Fatalf("classify() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestWavefrontStateTrackerCountsWaveCycles(t *testing.T) {
	t.Parallel()

	cu := &ComputeUnit{}
	pool := NewWavefrontPool(16)
	cu.WfPools = []*WavefrontPool{pool}

	fetching := newTestTrackedWavefront()
	fetching.IsFetching = true
	pool.AddWf(fetching)

	issuing := newTestTrackedWavefront()
	issuing.InstToIssue = newTrackedInst("v_add_f32", insts.ExeUnitVALU)
	pool.AddWf(issuing)

	running := newTestTrackedWavefront()
	running.State = wavefront.WfRunning
	running.SetDynamicInst(newTrackedInst("s_waitcnt", insts.ExeUnitSpecial))
	pool.AddWf(running)

	tracker := NewWavefrontStateTracker(cu)
	tracker.Tick()

	if got, want := tracker.TotalSamples(), uint64(3); got != want {
		t.Fatalf("TotalSamples() = %d, want %d", got, want)
	}

	counts := tracker.StateCounts()
	if got, want := counts["fetch_wait"], uint64(1); got != want {
		t.Fatalf("fetch_wait count = %d, want %d", got, want)
	}

	if got, want := counts["issue_wait_valu"], uint64(1); got != want {
		t.Fatalf("issue_wait_valu count = %d, want %d", got, want)
	}

	if got, want := counts["waitcnt"], uint64(1); got != want {
		t.Fatalf("waitcnt count = %d, want %d", got, want)
	}
}

func newTestTrackedWavefront() *wavefront.Wavefront {
	wf := wavefront.NewWavefront(kernels.NewWavefront())
	wf.State = wavefront.WfReady
	wf.SetPC(0)
	return wf
}

func newTrackedInst(name string, exeUnit insts.ExeUnit) *wavefront.Inst {
	inst := insts.NewInst()
	inst.InstName = name
	inst.ExeUnit = exeUnit
	inst.ByteSize = 4
	return wavefront.NewInst(inst)
}
