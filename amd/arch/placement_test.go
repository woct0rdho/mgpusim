package arch

import "testing"

func TestWavePlacementHWID1(t *testing.T) {
	placement := WavePlacement{
		WaveID:         3,
		SIMDID:         2,
		WGPID:          9,
		ShaderArrayID:  1,
		ShaderEngineID: 5,
	}
	want := uint32(3 | 2<<8 | 9<<10 | 1<<16 | 5<<18)
	if got := placement.HWID1(); got != want {
		t.Fatalf("HWID1 = %#x, want %#x", got, want)
	}
	if got := placement.HWID2(); got != 0 {
		t.Fatalf("HWID2 = %#x, want 0", got)
	}
}

func TestWaveSIMDForIndex(t *testing.T) {
	cases := []struct {
		archType  Type
		waveIndex int
		simdCount int
		want      int
	}{
		{RDNA35, 0, 4, 0},
		{RDNA35, 1, 4, 2},
		{RDNA35, 2, 4, 1},
		{RDNA35, 3, 4, 3},
		{RDNA35, 4, 4, 0},
		{GCN3, 1, 4, 1},
		{GCN3, 2, 2, 0},
	}

	for _, tc := range cases {
		if got := WaveSIMDForIndex(tc.archType, tc.waveIndex, tc.simdCount); got != tc.want {
			t.Errorf("WaveSIMDForIndex(%v, %d, %d) = %d, want %d",
				tc.archType, tc.waveIndex, tc.simdCount, got, tc.want)
		}
	}
}

func TestWaveSIMDAndSlotForIndex(t *testing.T) {
	cases := []struct {
		archType  Type
		waveIndex int
		simdCount int
		cuMode    bool
		wantSIMD  int
		wantSlot  int
	}{
		{RDNA35, 0, 4, false, 0, 0},
		{RDNA35, 1, 4, false, 2, 0},
		{RDNA35, 2, 4, false, 1, 0},
		{RDNA35, 4, 4, false, 0, 1},
		{RDNA35, 0, 4, true, 0, 0},
		{RDNA35, 1, 4, true, 2, 0},
		{RDNA35, 2, 4, true, 0, 1},
		{RDNA35, 3, 4, true, 2, 1},
		{RDNA35, 7, 4, true, 2, 3},
		{GCN3, 5, 4, true, 1, 1},
	}
	for _, tc := range cases {
		simd, slot := WaveSIMDAndSlotForIndex(
			tc.archType, tc.waveIndex, tc.simdCount, tc.cuMode)
		if simd != tc.wantSIMD || slot != tc.wantSlot {
			t.Errorf("WaveSIMDAndSlotForIndex(%v, %d, %d, %v) = (%d, %d), want (%d, %d)",
				tc.archType, tc.waveIndex, tc.simdCount, tc.cuMode,
				simd, slot, tc.wantSIMD, tc.wantSlot)
		}
	}
}
