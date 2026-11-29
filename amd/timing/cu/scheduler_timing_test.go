package cu

import (
	"testing"

	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

func TestDelayALUInstructionOffset(t *testing.T) {
	cases := map[int]int{
		0: 0, // SAME: the next instruction
		1: 1, // NEXT: the second instruction
		2: 2, // SKIP_1: the third
		5: 5, // SKIP_4
		6: 5, // reserved values clamp to SKIP_4
		7: 5,
	}

	for instSkip, want := range cases {
		if got := delayALUInstructionOffset(instSkip); got != want {
			t.Fatalf("instskip %d targets offset %d, want %d", instSkip, got, want)
		}
	}
}

func TestScoreboardCReuseBypassesTiedAccumulator(t *testing.T) {
	inst := insts.NewInst()
	inst.Src2 = insts.NewVRegOperand(0, 0, 8)
	inst.Dst = insts.NewVRegOperand(0, 0, 8)

	sb := NewScoreboard()
	sb.MarkBusy(inst, 10)

	if !sb.HasHazard(inst) {
		t.Fatal("the tied accumulator should be a normal register hazard")
	}
	if sb.HasHazardWithCReuse(inst, true) {
		t.Fatal("a C-reuse edge should bypass the tied accumulator hazard")
	}
}

func TestZeroCycleSpecialDoesNotBreakWMMACReuse(t *testing.T) {
	delay := insts.NewInst()
	delay.ExeUnit = insts.ExeUnitSpecial
	delay.InstName = "s_delay_alu"
	if !isZeroCycleSpecial(delay) {
		t.Fatal("s_delay_alu should be a zero-cycle special")
	}

	add := insts.NewInst()
	add.ExeUnit = insts.ExeUnitVALU
	add.InstName = "v_add_f32"
	if isZeroCycleSpecial(add) {
		t.Fatal("a VALU instruction must break C-reuse")
	}
}
