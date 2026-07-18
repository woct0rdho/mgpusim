package mi300x

import "testing"

func TestMI300XCUTimingSpec(t *testing.T) {
	t.Parallel()

	spec := mi300xCUTimingSpec()
	if !spec.Scoreboard.Enabled {
		t.Fatal("MI300X timing profile should enable scoreboarding")
	}

	vmem := spec.VectorMemory
	if got, want := vmem.InstructionPipelineStages, 2; got != want {
		t.Fatalf("VMEM instruction stages = %d, want %d", got, want)
	}
	if got, want := vmem.TransactionPipelineStages, 4; got != want {
		t.Fatalf("VMEM transaction stages = %d, want %d", got, want)
	}
	if got, want := vmem.TransactionPipelineWidth, 8; got != want {
		t.Fatalf("VMEM transaction width = %d, want %d", got, want)
	}
	if got, want := vmem.PostTransactionBufferSize, 64; got != want {
		t.Fatalf("VMEM transaction buffer size = %d, want %d", got, want)
	}
	if got, want := vmem.UnderutilizationPenalty, 3; got != want {
		t.Fatalf("VMEM underutilization penalty = %d, want %d", got, want)
	}

	if vmem.EnableGlobalLoadB128HotReload || vmem.EnableGlobalLoadB128PeerModel {
		t.Fatal("MI300X must not inherit gfx1151 global-load timing behavior")
	}
}
