package shaderarray

import (
	"testing"

	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/timing/cu"
)

func TestCUSpecUsesArchitectureTimingProfile(t *testing.T) {
	t.Parallel()

	builder := MakeBuilder().WithArchitecture(arch.RDNA35)
	spec := builder.cuSpec()
	if got, want := spec.ArchitectureType, arch.RDNA35; got != want {
		t.Fatalf("architecture = %v, want %v", got, want)
	}
	if !spec.Timing.Scoreboard.Enabled {
		t.Fatal("RDNA35 CU spec should enable scoreboarding")
	}
	if !spec.Timing.VectorMemory.EnableGlobalLoadB128PeerModel {
		t.Fatal("RDNA35 CU spec should enable the migrated peer-load model")
	}
}

func TestCUSpecAcceptsCompleteTimingOverride(t *testing.T) {
	t.Parallel()

	timingSpec := cu.TimingSpecForArchitecture(arch.CDNA3)
	timingSpec.Scoreboard.Enabled = true
	timingSpec.VectorMemory.TransactionPipelineWidth = 8

	builder := MakeBuilder().
		WithArchitecture(arch.CDNA3).
		WithCUTimingSpec(timingSpec)
	spec := builder.cuSpec()

	if got, want := spec.Timing, timingSpec; got != want {
		t.Fatalf("timing spec = %+v, want %+v", got, want)
	}
}
