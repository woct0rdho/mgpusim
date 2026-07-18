package r9nano

import (
	"testing"

	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/timing/cu"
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

	spec := cu.SpecForArchitecture(b.archType)
	if got, want := spec.SGPRAllocationGranularity, cfg.TimingSGPRAllocationGranularity; got != want {
		t.Fatalf("CP SGPR granularity = %d, want %d", got, want)
	}

	if got, want := spec.VGPRAllocationGranularity, cfg.TimingVGPRAllocationGranularity; got != want {
		t.Fatalf("CP VGPR granularity = %d, want %d", got, want)
	}

	if got, want := spec.LDSAllocationGranularity, cfg.TimingLDSAllocationGranularity; got != want {
		t.Fatalf("CP LDS granularity = %d, want %d", got, want)
	}

	if got, want := spec.MaxLDSPerWorkGroup, cfg.TimingMaxLDSPerWorkGroup; got != want {
		t.Fatalf("CP max LDS per work-group = %d, want %d", got, want)
	}

	if got, want := spec.MaxBarrierWorkGroups, cfg.TimingMaxBarrierWorkGroups; got != want {
		t.Fatalf("CP max barrier work-groups = %d, want %d", got, want)
	}

	if got, want := spec.SingleWaveWGBypassBarrier, cfg.TimingSingleWaveWGBypassBarrier; got != want {
		t.Fatalf("CP single-wave barrier bypass = %t, want %t", got, want)
	}
}

func TestRDNA35EnablesRegisterScoreboard(t *testing.T) {
	t.Parallel()

	if !MakeBuilder().WithArchitecture(arch.RDNA35).shouldEnableRegisterScoreboard() {
		t.Fatal("RDNA35 timing builder should enable register scoreboarding")
	}

	if MakeBuilder().WithArchitecture(arch.GCN3).shouldEnableRegisterScoreboard() {
		t.Fatal("GCN3 timing builder should not enable register scoreboarding by default")
	}
}
