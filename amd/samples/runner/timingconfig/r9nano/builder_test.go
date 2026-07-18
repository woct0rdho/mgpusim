package r9nano

import (
	"testing"

	"github.com/sarchlab/mgpusim/v5/amd/arch"
)

func TestBuilderUsesArchitectureTopologyDefaults(t *testing.T) {
	t.Parallel()

	cfg := arch.RDNA35Config
	b := MakeBuilder().WithArchitecture(cfg.Type)

	if got, want := b.archType, cfg.Type; got != want {
		t.Fatalf("architecture = %v, want %v", got, want)
	}

	if got, want := b.numCUPerShaderArray, cfg.TimingNumCUPerShaderArray; got != want {
		t.Fatalf("CUs per shader array = %d, want %d", got, want)
	}

	if got, want := b.numShaderArray, cfg.TimingNumShaderArrays; got != want {
		t.Fatalf("shader arrays = %d, want %d", got, want)
	}
}
