package cu

import (
	"testing"

	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/kernels"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

func TestAdditionalOutstandingLoadDependentIntAddLatency(t *testing.T) {
	t.Parallel()

	wf := wavefront.NewWavefront(&kernels.Wavefront{WavefrontSize: 32})
	wf.OutstandingVectorMemAccess = 1

	inst := insts.NewInst()
	inst.InstName = "v_add_nc_u32_e32"
	inst.ExeUnit = insts.ExeUnitVALU
	inst.Dst = insts.NewVRegOperand(0, 4, 1)
	inst.Src0 = insts.NewIntOperand(128, 1)
	inst.Src1 = insts.NewVRegOperand(1, 4, 1)

	want := []int{2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3, -2, -1, -2, -1, -1, 0, -1, 0}
	for i, wantLatency := range want {
		if got := additionalOutstandingLoadDependentIntAddLatency(
			TimingSpecForArchitecture(arch.RDNA35).VALU, wf, inst); got != wantLatency {
			t.Fatalf("issue %d latency = %d, want %d", i, got, wantLatency)
		}
	}
}

func TestAdditionalOutstandingLoadDependentIntAddLatencyLaterWindows(t *testing.T) {
	t.Parallel()

	wf := wavefront.NewWavefront(&kernels.Wavefront{WavefrontSize: 32})
	wf.OutstandingVectorMemAccess = 1

	inst := insts.NewInst()
	inst.InstName = "v_add_nc_u32_e32"
	inst.ExeUnit = insts.ExeUnitVALU
	inst.Dst = insts.NewVRegOperand(0, 4, 1)
	inst.Src0 = insts.NewIntOperand(128, 1)
	inst.Src1 = insts.NewVRegOperand(1, 4, 1)

	for i := 0; i < 24; i++ {
		_ = additionalOutstandingLoadDependentIntAddLatency(
			TimingSpecForArchitecture(arch.RDNA35).VALU, wf, inst)
	}

	want := []int{-1, 1, -1, 1, -1, 1, -1, 1, 1, 1, 0, 1, 1, 1}
	for i, wantLatency := range want {
		if got := additionalOutstandingLoadDependentIntAddLatency(
			TimingSpecForArchitecture(arch.RDNA35).VALU, wf, inst); got != wantLatency {
			t.Fatalf("later issue %d latency = %d, want %d", i+25, got, wantLatency)
		}
	}

	for i := 0; i < 10; i++ {
		_ = additionalOutstandingLoadDependentIntAddLatency(
			TimingSpecForArchitecture(arch.RDNA35).VALU, wf, inst)
	}

	if got := additionalOutstandingLoadDependentIntAddLatency(
		TimingSpecForArchitecture(arch.RDNA35).VALU, wf, inst); got != 1 {
		t.Fatalf("issue 49 latency = %d, want 1", got)
	}

	for i := 0; i < 7; i++ {
		_ = additionalOutstandingLoadDependentIntAddLatency(
			TimingSpecForArchitecture(arch.RDNA35).VALU, wf, inst)
	}

	if got := additionalOutstandingLoadDependentIntAddLatency(
		TimingSpecForArchitecture(arch.RDNA35).VALU, wf, inst); got != 1 {
		t.Fatalf("issue 57 latency = %d, want 1", got)
	}
}

func TestAdditionalOutstandingLoadDependentIntAddLatencyReset(t *testing.T) {
	t.Parallel()

	wf := wavefront.NewWavefront(&kernels.Wavefront{WavefrontSize: 32})
	wf.OutstandingVectorMemAccess = 1

	inst := insts.NewInst()
	inst.InstName = "v_add_nc_u32_e32"
	inst.ExeUnit = insts.ExeUnitVALU
	inst.Dst = insts.NewVRegOperand(0, 4, 1)
	inst.Src0 = insts.NewIntOperand(128, 1)
	inst.Src1 = insts.NewVRegOperand(1, 4, 1)

	_ = additionalOutstandingLoadDependentIntAddLatency(
		TimingSpecForArchitecture(arch.RDNA35).VALU, wf, inst)
	_ = additionalOutstandingLoadDependentIntAddLatency(
		TimingSpecForArchitecture(arch.RDNA35).VALU, wf, inst)

	wf.OutstandingVectorMemAccess = 0
	if got := additionalOutstandingLoadDependentIntAddLatency(
		TimingSpecForArchitecture(arch.RDNA35).VALU, wf, inst); got != 0 {
		t.Fatalf("latency after reset = %d, want 0", got)
	}

	wf.OutstandingVectorMemAccess = 1
	if got := additionalOutstandingLoadDependentIntAddLatency(
		TimingSpecForArchitecture(arch.RDNA35).VALU, wf, inst); got != 2 {
		t.Fatalf("latency after restart = %d, want 2", got)
	}
}

func TestAdditionalOutstandingLoadDependentIntAddLatencyIgnoresIndependentAdd(t *testing.T) {
	t.Parallel()

	wf := wavefront.NewWavefront(&kernels.Wavefront{WavefrontSize: 32})
	wf.OutstandingVectorMemAccess = 1

	inst := insts.NewInst()
	inst.InstName = "v_add_nc_u32_e32"
	inst.ExeUnit = insts.ExeUnitVALU
	inst.Dst = insts.NewVRegOperand(0, 4, 1)
	inst.Src0 = insts.NewIntOperand(128, 1)
	inst.Src1 = insts.NewVRegOperand(1, 7, 1)

	for i := 0; i < 4; i++ {
		if got := additionalOutstandingLoadDependentIntAddLatency(
			TimingSpecForArchitecture(arch.RDNA35).VALU, wf, inst); got != 0 {
			t.Fatalf("issue %d latency = %d, want 0", i, got)
		}
	}
}

func TestAdditionalPostDepCtrLoadConsumerExecAdjustment(t *testing.T) {
	t.Parallel()

	wf := wavefront.NewWavefront(&kernels.Wavefront{WavefrontSize: 32})
	wf.HasLastVectorLoadDst = true
	wf.LastVectorLoadDstBase = 20
	wf.LastVectorLoadDstCount = 4
	wf.PostDepCtrLoadConsumerBonusCount = 2

	inst := insts.NewInst()
	inst.InstName = "v_add_nc_u32_e32"
	inst.ExeUnit = insts.ExeUnitVALU
	inst.Dst = insts.NewVRegOperand(0, 13, 1)
	inst.Src0 = insts.NewVRegOperand(1, 20, 1)
	inst.Src1 = insts.NewVRegOperand(2, 13, 1)

	if got := additionalPostDepCtrLoadConsumerExecAdjustment(wf, inst); got != -1 {
		t.Fatalf("first adjustment = %d, want -1", got)
	}
	if got := additionalPostDepCtrLoadConsumerExecAdjustment(wf, inst); got != -1 {
		t.Fatalf("second adjustment = %d, want -1", got)
	}
	if got := additionalPostDepCtrLoadConsumerExecAdjustment(wf, inst); got != 0 {
		t.Fatalf("third adjustment = %d, want 0", got)
	}
}

func TestAdditionalPostDepCtrLoadConsumerExecAdjustmentIgnoresOtherRegs(t *testing.T) {
	t.Parallel()

	wf := wavefront.NewWavefront(&kernels.Wavefront{WavefrontSize: 32})
	wf.HasLastVectorLoadDst = true
	wf.LastVectorLoadDstBase = 20
	wf.LastVectorLoadDstCount = 4
	wf.PostDepCtrLoadConsumerBonusCount = 1

	inst := insts.NewInst()
	inst.InstName = "v_add_nc_u32_e32"
	inst.ExeUnit = insts.ExeUnitVALU
	inst.Dst = insts.NewVRegOperand(0, 13, 1)
	inst.Src0 = insts.NewVRegOperand(1, 8, 1)
	inst.Src1 = insts.NewVRegOperand(2, 13, 1)

	if got := additionalPostDepCtrLoadConsumerExecAdjustment(wf, inst); got != 0 {
		t.Fatalf("adjustment = %d, want 0", got)
	}
	if wf.PostDepCtrLoadConsumerBonusCount != 1 {
		t.Fatalf("bonus count = %d, want 1", wf.PostDepCtrLoadConsumerBonusCount)
	}
}

func TestAdditionalPostDepCtrLoadConsumerExecAdjustmentExpiresOnFirstOtherVALU(t *testing.T) {
	t.Parallel()

	wf := wavefront.NewWavefront(&kernels.Wavefront{WavefrontSize: 32})
	wf.HasLastVectorLoadDst = true
	wf.LastVectorLoadDstBase = 20
	wf.LastVectorLoadDstCount = 4
	wf.PostDepCtrLoadConsumerBonusCount = 1

	other := insts.NewInst()
	other.InstName = "v_add_nc_u32_e32"
	other.ExeUnit = insts.ExeUnitVALU
	other.Dst = insts.NewVRegOperand(0, 13, 1)
	other.Src0 = insts.NewVRegOperand(1, 8, 1)
	other.Src1 = insts.NewVRegOperand(2, 13, 1)

	if got := additionalPostDepCtrLoadConsumerExecAdjustment(wf, other); got != 0 {
		t.Fatalf("other-valu adjustment = %d, want 0", got)
	}
	if wf.PostDepCtrLoadConsumerBonusCount != 1 {
		t.Fatalf("bonus count after other valu = %d, want 1", wf.PostDepCtrLoadConsumerBonusCount)
	}
}
