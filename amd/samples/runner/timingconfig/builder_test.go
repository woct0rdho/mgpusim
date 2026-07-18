package timingconfig

import (
	"reflect"
	"testing"

	"github.com/sarchlab/akita/v5/simulation"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/timing/cu"
)

// buildPlatform assembles a platform of the given GPU type and count. The
// assembly exercises the port naming, the port assignment, and the mapper
// snapshotting of all the components, all of which panic on error.
func buildPlatform(t *testing.T, gpuType string, numGPUs int) {
	t.Helper()

	s := simulation.MakeBuilder().
		WithoutMonitoring().
		WithOutputFileName(t.TempDir() + "/sim").
		Build()
	defer s.Terminate()

	gpuDriver := MakeBuilder().
		WithSimulation(s).
		WithNumGPUs(numGPUs).
		WithGPUType(gpuType).
		Build()

	if gpuDriver == nil {
		t.Fatal("driver must not be nil")
	}

	if len(gpuDriver.GPUs) != numGPUs {
		t.Fatalf("expected %d GPUs, got %d", numGPUs, len(gpuDriver.GPUs))
	}

	if s.GetComponentByName("Driver") == nil {
		t.Fatal("driver must be registered with the simulation")
	}

	cpName := "GPU[1].CommandProcessor"
	if s.GetComponentByName(cpName) == nil {
		t.Fatalf("component %s must be registered", cpName)
	}
}

func TestBuildR9NanoPlatform(t *testing.T) {
	buildPlatform(t, "r9nano", 1)
}

func TestBuildR9NanoMultiGPUPlatform(t *testing.T) {
	buildPlatform(t, "r9nano", 2)
}

func TestBuildMI300XPlatform(t *testing.T) {
	buildPlatform(t, "mi300x", 1)
}

func TestRDNA35TimingProfile(t *testing.T) {
	t.Parallel()

	if got, want := arch.RDNA35Config.TimingSGPRCountPerCU, 6784; got != want {
		t.Fatalf("RDNA35 timing SGPR count = %d, want %d", got, want)
	}

	if got, want := arch.RDNA35Config.TimingVGPRCountPerSIMD, 49152; got != want {
		t.Fatalf("RDNA35 timing VGPR count = %d, want %d", got, want)
	}

	if got, want := arch.RDNA35Config.TimingNumCUPerShaderArray, 1; got != want {
		t.Fatalf("RDNA35 timing logical CUs per shader array = %d, want %d", got, want)
	}

	if got, want := arch.RDNA35Config.TimingSIMDCountPerCU, 4; got != want {
		t.Fatalf("RDNA35 timing SIMD count = %d, want %d", got, want)
	}

	if got, want := arch.RDNA35Config.LDSSize, 128*1024; got != want {
		t.Fatalf("RDNA35 timing LDS size = %d, want %d", got, want)
	}

	if got, want := arch.RDNA35Config.TimingSGPRAllocationGranularity, 8; got != want {
		t.Fatalf("RDNA35 timing SGPR granularity = %d, want %d", got, want)
	}

	if got, want := arch.RDNA35Config.TimingVGPRAllocationGranularity, 24; got != want {
		t.Fatalf("RDNA35 timing VGPR granularity = %d, want %d", got, want)
	}

	if got, want := arch.RDNA35Config.TimingLDSAllocationGranularity, 1024; got != want {
		t.Fatalf("RDNA35 timing LDS granularity = %d, want %d", got, want)
	}

	if got, want := arch.RDNA35Config.TimingMaxLDSPerWorkGroup, 64*1024; got != want {
		t.Fatalf("RDNA35 max LDS per work-group = %d, want %d", got, want)
	}

	if got, want := arch.RDNA35Config.TimingMaxBarrierWorkGroups, 32; got != want {
		t.Fatalf("RDNA35 max barrier work-groups = %d, want %d", got, want)
	}

	if got, want := arch.RDNA35Config.TimingSingleWaveWGBypassBarrier, true; got != want {
		t.Fatalf("RDNA35 single-wave barrier bypass = %t, want %t", got, want)
	}
}

func TestTimingCUSpecUsesArchitectureProfile(t *testing.T) {
	t.Parallel()

	cfg := arch.RDNA35Config
	spec := cu.SpecForArchitecture(cfg.Type)

	if got, want := spec.SIMDCount, cfg.TimingSIMDCountPerCU; got != want {
		t.Fatalf("SIMD count = %d, want %d", got, want)
	}

	if got, want := spec.WfPoolSize, cfg.TimingWfPoolSize; got != want {
		t.Fatalf("wavefront pool size = %d, want %d", got, want)
	}

	if got, want := spec.VGPRCounts, cfg.TimingVRegCounts(); !reflect.DeepEqual(got, want) {
		t.Fatalf("VGPR counts = %v, want %v", got, want)
	}

	if got, want := spec.SGPRCount, cfg.TimingSGPRCountPerCU; got != want {
		t.Fatalf("SGPR count = %d, want %d", got, want)
	}

	if got, want := spec.LDSBytes, cfg.LDSSize; got != want {
		t.Fatalf("LDS size = %d, want %d", got, want)
	}

	if got, want := spec.WavefrontSize, cfg.WavefrontSize; got != want {
		t.Fatalf("wavefront size = %d, want %d", got, want)
	}
}
