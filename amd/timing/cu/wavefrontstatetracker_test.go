package cu

import (
	"testing"

	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/kernels"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

//nolint:funlen // Table-driven coverage is clearer than splitting this classification matrix.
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
		{
			name: "issue wait wmma",
			wf: func() *wavefront.Wavefront {
				wf := newTestTrackedWavefront()
				wf.InstToIssue = newTrackedInst("v_wmma_f32_16x16x16_f16", insts.ExeUnitVALU)
				return wf
			}(),
			want: "issue_wait_wmma",
		},
		{
			name: "issue wait vopd",
			wf: func() *wavefront.Wavefront {
				wf := newTestTrackedWavefront()
				wf.InstToIssue = newTrackedInst("vopd", insts.ExeUnitVALU)
				return wf
			}(),
			want: "issue_wait_vopd",
		},
	}

	tracker := NewWavefrontStateTracker(&ComputeUnit{})
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			if got := tracker.classify(tt.wf); got != tt.want {
				t.Fatalf("classify() = %q, want %q", got, tt.want)
			}
		})
	}
}

//nolint:funlen // Table-driven coverage is clearer than splitting this classification matrix.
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
				inst := newTrackedInst("flat_load_b128", insts.ExeUnitVMem)
				inst.FormatType = insts.FLAT
				wf.SetDynamicInst(inst)
				return wf
			}(),
			want: "vmem_wait_global_load_b128",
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
		{
			name: "exec wmma",
			wf: func() *wavefront.Wavefront {
				wf := newTestTrackedWavefront()
				wf.State = wavefront.WfRunning
				wf.SetDynamicInst(newTrackedInst("v_wmma_f32_16x16x16_f16", insts.ExeUnitVALU))
				return wf
			}(),
			want: "exec_wmma",
		},
		{
			name: "exec vopd",
			wf: func() *wavefront.Wavefront {
				wf := newTestTrackedWavefront()
				wf.State = wavefront.WfRunning
				wf.SetDynamicInst(newTrackedInst("vopd", insts.ExeUnitVALU))
				return wf
			}(),
			want: "exec_vopd",
		},
	}

	tracker := NewWavefrontStateTracker(&ComputeUnit{})
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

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

func TestWavefrontStateTrackerClassifiesGlobalVMemIssue(t *testing.T) {
	t.Parallel()

	wf := newTestTrackedWavefront()
	wf.InstToIssue = newTrackedInst("flat_load_ushort", insts.ExeUnitVMem)
	wf.InstToIssue.FormatType = insts.FLAT

	tracker := NewWavefrontStateTracker(&ComputeUnit{})
	if got, want := tracker.classify(wf), "issue_wait_global_load_u16"; got != want {
		t.Fatalf("classify() = %q, want %q", got, want)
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
