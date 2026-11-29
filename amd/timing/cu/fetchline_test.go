package cu

import (
	"testing"

	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

func TestRDNA35FetchLineIs128Bytes(t *testing.T) {
	spec := SpecForArchitecture(arch.RDNA35)
	if spec.InstFetchByteSize != 128 {
		t.Fatalf("RDNA35 fetch line is %d bytes, want 128", spec.InstFetchByteSize)
	}
	if spec.Log2CachelineSize != 7 {
		t.Fatalf("RDNA35 instruction line is 2^%d bytes, want 2^7",
			spec.Log2CachelineSize)
	}

	def := DefaultSpec()
	if def.InstFetchByteSize != InstFetchByteSize {
		t.Fatalf("default fetch line is %d bytes, want %d",
			def.InstFetchByteSize, InstFetchByteSize)
	}
}

func TestNextFetchPCTracksConfiguredLineSize(t *testing.T) {
	state := &wavefront.ExecutionState{
		InstBufferStartPC: 0x1000,
		InstBuffer:        make([]byte, 64),
	}

	if got := nextFetchPCWithUnit(state, 64); got != 0x1040 {
		t.Fatalf("64-byte next fetch is %#x, want 0x1040", got)
	}
	if got := nextFetchPCWithUnit(state, 128); got != 0x1000 {
		t.Fatalf("128-byte next fetch is %#x, want 0x1000", got)
	}
}
