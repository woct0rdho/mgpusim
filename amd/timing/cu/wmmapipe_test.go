package cu

import "testing"

func TestWMMAPipeFIFOBackpressure(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	u := NewSIMDUnit(cu, "CU.SIMD0", nil)
	u.index = 0

	completions := make([]uint64, 0, wmmaPipeDepth)
	for now := uint64(0); now < wmmaPipeDepth; now++ {
		completion, ok := u.reserveWMMA(now, 1)
		if !ok {
			t.Fatalf("WMMA %d rejected with an empty pipe", now)
		}
		completions = append(completions, completion)
	}

	for i, completion := range completions {
		if completion <= uint64(i) {
			t.Fatalf("completion %d = %d is not in the future", i, completion)
		}
		if i > 0 && completion <= completions[i-1] {
			t.Fatalf("completion %d = %d does not follow %d", i, completion, completions[i-1])
		}
	}

	if u.canAcceptWMMA(wmmaPipeDepth) {
		t.Fatal("the pipe accepted a fifth WMMA before the first completed")
	}

	completion, ok := u.reserveWMMA(completions[0], 1)
	if !ok {
		t.Fatal("the pipe did not free its first entry at its completion cycle")
	}
	if completion <= completions[len(completions)-1] {
		t.Fatalf("completion after the first slot freed = %d, want later than %d",
			completion, completions[len(completions)-1])
	}
}
