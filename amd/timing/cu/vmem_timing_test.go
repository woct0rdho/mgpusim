package cu

import (
	"testing"

	"github.com/sarchlab/akita/v5/mem/memprotocol"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/kernels"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

func TestVMemMetricName(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		inst *insts.Inst
		want string
	}{
		{
			name: "global load b128",
			inst: newVMemTimingInst("flat_load_b128", 23),
			want: "global_load_b128",
		},
		{
			name: "global store b128",
			inst: newVMemTimingInst("flat_store_b128", 29),
			want: "global_store_b128",
		},
		{
			name: "global load u16",
			inst: newVMemTimingInst("flat_load_ushort", 18),
			want: "global_load_u16",
		},
		{
			name: "scratch load stays generic",
			inst: func() *insts.Inst {
				inst := newVMemTimingInst("flat_load_b128", 23)
				inst.Segment = 1
				return inst
			}(),
			want: "vmem",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			if got := vmemMetricName(tt.inst); got != tt.want {
				t.Fatalf("vmemMetricName() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestComputeVMemTransactionPenalty(t *testing.T) {
	t.Parallel()

	loadTxn := VectorMemAccessInfo{
		Read: &memprotocol.ReadReq{
			Address:        0x1000,
			AccessByteSize: vmemCacheLineBytes,
		},
		Inst:         wavefront.NewInst(newVMemTimingInst("flat_load_b128", 23)),
		Wavefront:    wavefront.NewWavefront(kernels.NewWavefront(32)),
		ApplyPenalty: true,
		laneInfo: []vectorMemAccessLaneInfo{
			{byteSize: 16},
			{byteSize: 16},
			{byteSize: 16},
			{byteSize: 16},
		},
	}

	if got, want := computeVMemTransactionPenalty(loadTxn, 0), wave32GlobalLoadB128Penalty; got != want {
		t.Fatalf("computeVMemTransactionPenalty(load) = %d, want %d", got, want)
	}

	storeReq := &memprotocol.WriteReq{
		Address:   0x1000,
		Data:      make([]byte, vmemCacheLineBytes),
		DirtyMask: make([]bool, vmemCacheLineBytes),
	}
	for i := 0; i < 16; i++ {
		storeReq.DirtyMask[i] = true
	}

	storeTxn := VectorMemAccessInfo{
		Write:        storeReq,
		Inst:         wavefront.NewInst(newVMemTimingInst("flat_store_b128", 29)),
		ApplyPenalty: true,
	}

	if got, want := computeVMemTransactionPenalty(storeTxn, 0), 5; got != want {
		t.Fatalf("computeVMemTransactionPenalty(store) = %d, want %d", got, want)
	}
}

func TestVMemResultReadyLatency(t *testing.T) {
	t.Parallel()

	if got, want := vmemResultReadyLatency(
		32,
		newVMemTimingInst("flat_load_b128", 23),
	), wave32GlobalLoadB128ResultReadyLatency; got != want {
		t.Fatalf("vmemResultReadyLatency(load_b128) = %d, want %d", got, want)
	}

	if got := vmemResultReadyLatency(64, newVMemTimingInst("flat_load_b128", 23)); got != 0 {
		t.Fatalf("vmemResultReadyLatency(wave64 load_b128) = %d, want 0", got)
	}

	if got := vmemResultReadyLatency(32, newVMemTimingInst("flat_store_b128", 29)); got != 0 {
		t.Fatalf("vmemResultReadyLatency(store_b128) = %d, want 0", got)
	}
}

func TestVMemCompletionLatency(t *testing.T) {
	t.Parallel()

	if got, want := vmemCompletionLatency(
		32,
		newVMemTimingInst("flat_load_b128", 23),
	), wave32GlobalLoadB128CompletionLatency; got != want {
		t.Fatalf("vmemCompletionLatency(load_b128) = %d, want %d", got, want)
	}

	if got := vmemCompletionLatency(64, newVMemTimingInst("flat_load_b128", 23)); got != 0 {
		t.Fatalf("vmemCompletionLatency(wave64 load_b128) = %d, want 0", got)
	}

	if got := vmemCompletionLatency(32, newVMemTimingInst("flat_store_b128", 29)); got != 0 {
		t.Fatalf("vmemCompletionLatency(store_b128) = %d, want 0", got)
	}
}

func newVMemTimingInst(name string, opcode insts.Opcode) *insts.Inst {
	inst := insts.NewInst()
	inst.InstName = name
	inst.Opcode = opcode
	inst.ExeUnit = insts.ExeUnitVMem
	inst.FormatType = insts.FLAT
	inst.Segment = 0
	return inst
}
