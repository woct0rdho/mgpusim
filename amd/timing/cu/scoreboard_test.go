package cu

import (
	"testing"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/sarchlab/akita/v5/sim/timing"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

// markRegBusy keeps the registers of op busy for latency cycles, the way an
// instruction writing them would. Tests use it rather than writing counters
// directly, which would leave Scoreboard.MaxBusy stale.
func markRegBusy(sb *Scoreboard, op *insts.Operand, latency int) {
	inst := insts.NewInst()
	inst.Dst = op
	sb.MarkBusy(inst, latency)
}

func vReg(index int) *insts.Operand {
	return insts.NewVRegOperand(0, index, 1)
}

func sReg(index int) *insts.Operand {
	return insts.NewSRegOperand(0, index, 1)
}

func sccReg() *insts.Operand {
	return insts.NewRegOperand(0, insts.SCC, 1)
}

func vccReg() *insts.Operand {
	return insts.NewRegOperand(0, insts.VCC, 1)
}

func execReg() *insts.Operand {
	return insts.NewRegOperand(0, insts.EXEC, 1)
}

var _ = Describe("Scoreboard", func() {
	var sb *Scoreboard

	BeforeEach(func() {
		sb = NewScoreboard()
	})

	Describe("Tick", func() {
		It("should decrement all non-zero counters by 1", func() {
			markRegBusy(sb, vReg(0), 5)
			markRegBusy(sb, vReg(10), 1)
			markRegBusy(sb, sReg(3), 3)
			markRegBusy(sb, sccReg(), 2)
			markRegBusy(sb, vccReg(), 4)
			markRegBusy(sb, execReg(), 1)

			sb.Tick()

			Expect(sb.VGPRBusyUntil[0]).To(Equal(4))
			Expect(sb.VGPRBusyUntil[10]).To(Equal(0))
			Expect(sb.SGPRBusyUntil[3]).To(Equal(2))
			Expect(sb.SCCBusyUntil).To(Equal(1))
			Expect(sb.VCCBusyUntil).To(Equal(3))
			Expect(sb.EXECBusyUntil).To(Equal(0))
		})

		It("should not decrement counters below zero", func() {
			sb.Tick()

			Expect(sb.VGPRBusyUntil[0]).To(Equal(0))
			Expect(sb.SCCBusyUntil).To(Equal(0))
			Expect(sb.MaxBusy).To(Equal(0))
		})

		It("should keep MaxBusy equal to the largest counter", func() {
			markRegBusy(sb, vReg(0), 5)
			markRegBusy(sb, sReg(3), 3)
			Expect(sb.MaxBusy).To(Equal(5))

			sb.Tick()

			Expect(sb.MaxBusy).To(Equal(4))
			Expect(sb.VGPRBusyUntil[0]).To(Equal(4))
			Expect(sb.SGPRBusyUntil[3]).To(Equal(2))
		})

		It("should be idle after exactly the largest latency", func() {
			markRegBusy(sb, vReg(7), 4)
			markRegBusy(sb, sReg(2), 2)
			markRegBusy(sb, execReg(), 3)

			for i := 0; i < 3; i++ {
				sb.Tick()
				Expect(sb.AnyBusy()).To(BeTrue())
			}
			Expect(sb.SGPRBusyUntil[2]).To(Equal(0))
			Expect(sb.EXECBusyUntil).To(Equal(0))
			Expect(sb.VGPRBusyUntil[7]).To(Equal(1))

			sb.Tick()

			Expect(sb.AnyBusy()).To(BeFalse())
			Expect(sb.MaxBusy).To(Equal(0))
			Expect(*sb).To(Equal(Scoreboard{}))
		})

		It("should follow a register marked busy while others drain", func() {
			markRegBusy(sb, vReg(1), 4)
			sb.Tick()
			sb.Tick()
			sb.Tick()

			// One cycle is left on v1; a shorter and a longer latency arrive.
			markRegBusy(sb, sReg(4), 1)
			Expect(sb.MaxBusy).To(Equal(1))
			markRegBusy(sb, vReg(2), 8)
			Expect(sb.MaxBusy).To(Equal(8))

			sb.Tick()
			Expect(sb.VGPRBusyUntil[1]).To(Equal(0))
			Expect(sb.SGPRBusyUntil[4]).To(Equal(0))
			Expect(sb.AnyBusy()).To(BeTrue())

			for i := 0; i < 7; i++ {
				Expect(sb.AnyBusy()).To(BeTrue())
				sb.Tick()
			}
			Expect(sb.AnyBusy()).To(BeFalse())
			Expect(*sb).To(Equal(Scoreboard{}))
		})

		It("should not shorten a register that is already busy for longer", func() {
			markRegBusy(sb, vReg(1), 8)
			markRegBusy(sb, vReg(1), 4)

			Expect(sb.VGPRBusyUntil[1]).To(Equal(8))
			Expect(sb.MaxBusy).To(Equal(8))
		})
	})

	Describe("MarkBusy", func() {
		It("should mark VGPR destination busy", func() {
			inst := insts.NewInst()
			inst.ExeUnit = insts.ExeUnitVALU
			inst.Dst = insts.NewVRegOperand(0, 5, 1)

			sb.MarkBusy(inst, 4)

			Expect(sb.VGPRBusyUntil[5]).To(Equal(4))
		})

		It("should mark multi-register VGPR destination busy", func() {
			inst := insts.NewInst()
			inst.ExeUnit = insts.ExeUnitVALU
			inst.Dst = insts.NewVRegOperand(0, 2, 4)

			sb.MarkBusy(inst, 4)

			Expect(sb.VGPRBusyUntil[2]).To(Equal(4))
			Expect(sb.VGPRBusyUntil[3]).To(Equal(4))
			Expect(sb.VGPRBusyUntil[4]).To(Equal(4))
			Expect(sb.VGPRBusyUntil[5]).To(Equal(4))
			Expect(sb.VGPRBusyUntil[6]).To(Equal(0))
		})

		It("should mark SGPR destination busy", func() {
			inst := insts.NewInst()
			inst.ExeUnit = insts.ExeUnitScalar
			inst.Dst = insts.NewSRegOperand(0, 10, 2)

			sb.MarkBusy(inst, 4)

			Expect(sb.SGPRBusyUntil[10]).To(Equal(4))
			Expect(sb.SGPRBusyUntil[11]).To(Equal(4))
			// Scalar ALU implicitly writes SCC
			Expect(sb.SCCBusyUntil).To(Equal(4))
		})

		It("should mark VCC busy for VOPC instructions", func() {
			inst := insts.NewInst()
			inst.ExeUnit = insts.ExeUnitVALU
			inst.FormatType = insts.VOPC
			inst.Src0 = insts.NewVRegOperand(0, 0, 1)
			inst.Src1 = insts.NewVRegOperand(1, 1, 1)

			sb.MarkBusy(inst, 4)

			Expect(sb.VCCBusyUntil).To(Equal(4))
		})

		It("should not mark anything for zero latency", func() {
			inst := insts.NewInst()
			inst.ExeUnit = insts.ExeUnitVMem
			inst.Dst = insts.NewVRegOperand(0, 0, 1)

			sb.MarkBusy(inst, 0)

			Expect(sb.VGPRBusyUntil[0]).To(Equal(0))
			Expect(sb.AnyBusy()).To(BeFalse())
		})

		It("should stay idle when the instruction writes no register", func() {
			inst := insts.NewInst()
			inst.ExeUnit = insts.ExeUnitBranch
			inst.FormatType = insts.SOPP
			inst.Src0 = insts.NewVRegOperand(0, 1, 1)

			sb.MarkBusy(inst, 3)

			Expect(sb.MaxBusy).To(Equal(0))
			Expect(sb.AnyBusy()).To(BeFalse())
			Expect(*sb).To(Equal(Scoreboard{}))
		})

		It("should stay idle when the destination is not a register", func() {
			inst := insts.NewInst()
			inst.ExeUnit = insts.ExeUnitVALU
			inst.FormatType = insts.VOP2
			inst.Dst = insts.NewIntOperand(0, 1)
			inst.SDst = insts.NewRegOperand(0, insts.PC, 1)

			sb.MarkBusy(inst, 4)

			Expect(sb.MaxBusy).To(Equal(0))
			Expect(sb.AnyBusy()).To(BeFalse())
		})

		It("should not count registers beyond the tracked range", func() {
			inst := insts.NewInst()
			inst.ExeUnit = insts.ExeUnitVALU
			inst.FormatType = insts.VOP2
			inst.Dst = insts.NewVRegOperand(0, 254, 4)
			inst.SDst = insts.NewSRegOperand(0, 101, 2)

			sb.MarkBusy(inst, 4)

			Expect(sb.VGPRBusyUntil[254]).To(Equal(4))
			Expect(sb.VGPRBusyUntil[255]).To(Equal(4))
			Expect(sb.SGPRBusyUntil[101]).To(Equal(4))
			Expect(sb.MaxBusy).To(Equal(4))

			// The registers past v255 and s101 are not tracked: nothing else
			// is written, and the scoreboard drains in exactly 4 ticks.
			want := Scoreboard{MaxBusy: 4}
			want.VGPRBusyUntil[254], want.VGPRBusyUntil[255] = 4, 4
			want.VGPRFromVALU[254], want.VGPRFromVALU[255] = true, true
			want.SGPRBusyUntil[101] = 4
			want.SGPRFromVALU[101] = true
			Expect(*sb).To(Equal(want))
			for i := 0; i < 4; i++ {
				sb.Tick()
			}
			Expect(*sb).To(Equal(Scoreboard{}))
		})

		It("should mark SDst busy", func() {
			inst := insts.NewInst()
			inst.ExeUnit = insts.ExeUnitVALU
			inst.SDst = insts.NewSRegOperand(0, 0, 1)

			sb.MarkBusy(inst, 4)

			Expect(sb.SGPRBusyUntil[0]).To(Equal(4))
		})
	})

	Describe("HasHazard", func() {
		It("should return true when src reads a busy VGPR", func() {
			markRegBusy(sb, vReg(3), 10)

			inst := insts.NewInst()
			inst.Src0 = insts.NewVRegOperand(0, 3, 1)

			Expect(sb.HasHazard(inst)).To(BeTrue())
		})

		It("should return false when no dependency", func() {
			markRegBusy(sb, vReg(3), 10)

			inst := insts.NewInst()
			inst.Src0 = insts.NewVRegOperand(0, 5, 1)

			Expect(sb.HasHazard(inst)).To(BeFalse())
		})

		It("should check multi-register source operands", func() {
			markRegBusy(sb, vReg(4), 5)

			inst := insts.NewInst()
			inst.Src0 = insts.NewVRegOperand(0, 2, 4)

			Expect(sb.HasHazard(inst)).To(BeTrue())
		})

		It("should check SGPR source operands", func() {
			markRegBusy(sb, sReg(7), 3)

			inst := insts.NewInst()
			inst.Src0 = insts.NewSRegOperand(0, 7, 1)

			Expect(sb.HasHazard(inst)).To(BeTrue())
		})

		It("should check SCC hazard", func() {
			markRegBusy(sb, sccReg(), 2)

			inst := insts.NewInst()
			inst.Src0 = insts.NewRegOperand(253, insts.SCC, 1)

			Expect(sb.HasHazard(inst)).To(BeTrue())
		})

		It("should check VCC hazard", func() {
			markRegBusy(sb, vccReg(), 2)

			inst := insts.NewInst()
			inst.Src0 = insts.NewRegOperand(106, insts.VCCLO, 1)

			Expect(sb.HasHazard(inst)).To(BeTrue())
		})

		It("should check EXEC hazard", func() {
			markRegBusy(sb, execReg(), 2)

			inst := insts.NewInst()
			inst.Src0 = insts.NewRegOperand(126, insts.EXECLO, 1)

			Expect(sb.HasHazard(inst)).To(BeTrue())
		})

		It("should return false when all counters are zero", func() {
			inst := insts.NewInst()
			inst.Src0 = insts.NewVRegOperand(0, 0, 1)
			inst.Src1 = insts.NewSRegOperand(0, 0, 1)

			Expect(sb.HasHazard(inst)).To(BeFalse())
		})

		It("should check Addr operand", func() {
			markRegBusy(sb, vReg(10), 3)

			inst := insts.NewInst()
			inst.Addr = insts.NewVRegOperand(0, 10, 1)

			Expect(sb.HasHazard(inst)).To(BeTrue())
		})

		It("should check Data operand", func() {
			markRegBusy(sb, vReg(20), 3)

			inst := insts.NewInst()
			inst.Data = insts.NewVRegOperand(0, 20, 1)

			Expect(sb.HasHazard(inst)).To(BeTrue())
		})
	})

	Describe("Clear", func() {
		It("should reset all counters to 0", func() {
			markRegBusy(sb, vReg(0), 10)
			markRegBusy(sb, vReg(100), 5)
			markRegBusy(sb, sReg(50), 3)
			markRegBusy(sb, sccReg(), 7)
			markRegBusy(sb, vccReg(), 2)
			markRegBusy(sb, execReg(), 1)

			sb.Clear()

			Expect(sb.VGPRBusyUntil[0]).To(Equal(0))
			Expect(sb.VGPRBusyUntil[100]).To(Equal(0))
			Expect(sb.SGPRBusyUntil[50]).To(Equal(0))
			Expect(sb.SCCBusyUntil).To(Equal(0))
			Expect(sb.VCCBusyUntil).To(Equal(0))
			Expect(sb.EXECBusyUntil).To(Equal(0))
			Expect(sb.MaxBusy).To(Equal(0))
			Expect(sb.AnyBusy()).To(BeFalse())
		})

		It("should leave an idle scoreboard that can be marked busy again", func() {
			markRegBusy(sb, vReg(0), 10)
			sb.Clear()
			sb.Tick()
			Expect(*sb).To(Equal(Scoreboard{}))

			markRegBusy(sb, vReg(0), 2)
			Expect(sb.AnyBusy()).To(BeTrue())
			sb.Tick()
			sb.Tick()
			Expect(sb.AnyBusy()).To(BeFalse())
		})
	})

	Describe("AnyBusy", func() {
		It("should return false when all counters are zero", func() {
			Expect(sb.AnyBusy()).To(BeFalse())
		})

		It("should return true when a VGPR is busy", func() {
			markRegBusy(sb, vReg(5), 3)
			Expect(sb.AnyBusy()).To(BeTrue())
		})

		It("should return true when an SGPR is busy", func() {
			markRegBusy(sb, sReg(2), 1)
			Expect(sb.AnyBusy()).To(BeTrue())
		})

		It("should return true when SCC is busy", func() {
			markRegBusy(sb, sccReg(), 1)
			Expect(sb.AnyBusy()).To(BeTrue())
		})

		It("should return true when VCC is busy", func() {
			markRegBusy(sb, vccReg(), 1)
			Expect(sb.AnyBusy()).To(BeTrue())
		})

		It("should return true when EXEC is busy", func() {
			markRegBusy(sb, execReg(), 1)
			Expect(sb.AnyBusy()).To(BeTrue())
		})
	})

	Describe("scoreboardLatency", func() {
		It("should return the WMMA pipe interval as its result latency", func() {
			inst := insts.NewInst()
			inst.ExeUnit = insts.ExeUnitVALU
			inst.InstName = "v_wmma_f32_16x16x16_f16"

			Expect(scoreboardLatency(inst, false)).To(Equal(wmmaPipeInterval))
		})

		It("should return the VOPD execution latency", func() {
			inst := insts.NewInst()
			inst.FormatType = insts.VOPD

			Expect(scoreboardLatency(inst, false)).To(Equal(vopdExecutionCycles))
		})

		It("should return 4 for VALU FP32", func() {
			inst := insts.NewInst()
			inst.ExeUnit = insts.ExeUnitVALU
			inst.InstName = "v_add_f32"

			Expect(scoreboardLatency(inst, false)).To(Equal(4))
		})

		It("should return 8 for VALU FP64", func() {
			inst := insts.NewInst()
			inst.ExeUnit = insts.ExeUnitVALU
			inst.InstName = "v_add_f64"

			Expect(scoreboardLatency(inst, false)).To(Equal(8))
		})

		It("should return 4 for VALU FP64 with uniform VALU cycles", func() {
			inst := insts.NewInst()
			inst.ExeUnit = insts.ExeUnitVALU
			inst.InstName = "v_add_f64"

			Expect(scoreboardLatency(inst, true)).To(Equal(4))
		})

		It("should return 2 for scalar", func() {
			inst := insts.NewInst()
			inst.ExeUnit = insts.ExeUnitScalar

			Expect(scoreboardLatency(inst, false)).To(Equal(2))
		})

		It("should return 3 for branch", func() {
			inst := insts.NewInst()
			inst.ExeUnit = insts.ExeUnitBranch

			Expect(scoreboardLatency(inst, false)).To(Equal(3))
		})

		It("should give RDNA3.5 VALU a five-cycle result latency", func() {
			inst := insts.NewInst()
			inst.ExeUnit = insts.ExeUnitVALU
			inst.InstName = "v_add_f32"

			Expect(rdna35ScoreboardLatency(inst)).To(Equal(valuDelayLatency))
		})

		It("should give RDNA3.5 SALU a one-cycle result latency", func() {
			inst := insts.NewInst()
			inst.ExeUnit = insts.ExeUnitScalar

			Expect(rdna35ScoreboardLatency(inst)).To(Equal(saluResultLatency))
		})

		It("should return 0 for VMem", func() {
			inst := insts.NewInst()
			inst.ExeUnit = insts.ExeUnitVMem

			Expect(scoreboardLatency(inst, false)).To(Equal(0))
		})

		It("should return 0 for LDS", func() {
			inst := insts.NewInst()
			inst.ExeUnit = insts.ExeUnitLDS

			Expect(scoreboardLatency(inst, false)).To(Equal(0))
		})
	})
})

func TestFP64FMACWaitsForAccumulatorPair(t *testing.T) {
	d := insts.NewDisassembler()
	d.IsCDNA3 = true
	inst, err := d.Decode([]byte{0x08, 0x21, 0x00, 0x08})
	if err != nil {
		t.Fatal(err)
	}

	for _, reg := range []int{0, 1} {
		scoreboard := NewScoreboard()
		markRegBusy(scoreboard, vReg(reg), 1)
		if !scoreboard.HasHazard(inst) {
			t.Fatalf("FMAC did not wait for incoming accumulator register v%d", reg)
		}
		scoreboard.Tick()
		if scoreboard.HasHazard(inst) {
			t.Fatalf("FMAC still blocked after v%d became available", reg)
		}
	}
}

func TestCDNA3VOP2WaitsForFP32Accumulator(t *testing.T) {
	cases := []struct {
		name string
		word []byte
	}{
		{"v_mac_f32_e32", []byte{0x03, 0x21, 0x0e, 0x2c}},
		{"v_fmac_f32_e32", []byte{0x03, 0x21, 0x0e, 0x76}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			d := insts.NewDisassembler()
			scoreboard := NewScoreboard()
			markRegBusy(scoreboard, vReg(7), 1)

			legacy, err := d.Decode(tc.word)
			if err != nil {
				t.Fatal(err)
			}
			if scoreboard.HasHazard(legacy) {
				t.Fatal("legacy decoder changed its hazard behavior")
			}

			d.IsCDNA3 = true
			inst, err := d.Decode(tc.word)
			if err != nil {
				t.Fatal(err)
			}
			if !scoreboard.HasHazard(inst) {
				t.Fatal("CDNA3 accumulator should wait for v7")
			}
			scoreboard.Tick()
			if scoreboard.HasHazard(inst) {
				t.Fatal("CDNA3 accumulator still blocked after v7 became available")
			}
		})
	}
}

func TestRDNA35ScoreboardFlatSAddrAndVOP3bCarry(t *testing.T) {
	// 1. SALU -> VMEM SAddr pair hazard (both SGPRBusyUntil and SGPRVALUUntil).
	sb := NewScoreboard()
	salu := newTestScalarInst(insts.SOP2, "s_addc_u32", insts.NewSRegOperand(11, 11, 1), nil)
	sb.MarkSGPRVALUHazard(salu, 8)
	gld := insts.NewInst()
	gld.Format = insts.FormatTable[insts.FLAT]
	gld.FormatType = insts.FLAT
	gld.ExeUnit = insts.ExeUnitVMem
	gld.Opcode = 23 // global_load_b128
	gld.Addr = insts.NewVRegOperand(0, 0, 1)
	gld.SAddr = insts.NewIntOperand(10, 10) // s[10:11]
	if !sb.HasHazard(gld) {
		t.Fatal("global_load reading SAddr s[10:11] did not detect SALU->VMEM hazard on s11")
	}
	gld.SAddr = insts.NewIntOperand(12, 12) // s[12:13]
	if sb.HasHazard(gld) {
		t.Fatal("global_load reading unrelated SAddr s[12:13] falsely reported hazard")
	}

	// 2. VOP3b SGPR-carry VALU->VALU forwarding via SGPRFromVALU.
	sb.Clear()
	addCo := insts.NewInst()
	addCo.Format = insts.FormatTable[insts.VOP3b]
	addCo.FormatType = insts.VOP3b
	addCo.ExeUnit = insts.ExeUnitVALU
	addCo.InstName = "v_add_co_u32"
	addCo.Dst = insts.NewVRegOperand(4, 4, 1)
	addCo.SDst = insts.NewSRegOperand(6, 6, 1)
	sb.MarkBusy(addCo, 5)
	addCi := insts.NewInst()
	addCi.Format = insts.FormatTable[insts.VOP3b]
	addCi.FormatType = insts.VOP3b
	addCi.ExeUnit = insts.ExeUnitVALU
	addCi.InstName = "v_add_co_ci_u32_e64"
	addCi.Dst = insts.NewVRegOperand(5, 5, 1)
	addCi.Src0 = insts.NewVRegOperand(5, 5, 1)
	addCi.Src2 = insts.NewSRegOperand(6, 6, 1)
	if !sb.HasHazard(addCi) {
		t.Fatal("v_add_co_ci_u32_e64 did not detect busy SGPR carry s6")
	}
	if !sb.hazardOnlyFromVALUVGPR(addCi) {
		t.Fatal("v_add_co_ci_u32_e64 carry written by VALU SDst should be eligible for VALU forwarding")
	}
}

//nolint:funlen
func TestRDNA35ScoreboardVCCAndVALUToSALUHoldoff(t *testing.T) {
	// SALU/VALU writing VCC does not stall unrelated SALUs (silicon Study 4A:
	// 1x v_cmp=22.1 cy, 1x v_add_co vcc=23.0 cy vs 1x v_add_co s20=38.0 cy);
	// VALU writing VCC holds SALU VCC readers via SetVCCBusy(17) and explicit
	// depctr_va_vcc(0), while VALU VOP3b targeting SGPR/null SDst holds
	// subsequent SALUs for 18 cycles (depCtrVaSdstCycles).
	sb := NewScoreboard()
	saluVCC := newTestScalarInst(
		insts.SOP2, "s_and_b32", insts.NewRegOperand(0, insts.VCCLO, 1), nil,
	)
	sb.MarkBusy(saluVCC, 2)
	unrelatedSALU := newTestScalarInst(
		insts.SOP2, "s_add_i32", insts.NewSRegOperand(3, 3, 1), insts.NewSRegOperand(3, 3, 1),
	)
	if sb.HasHazard(unrelatedSALU) {
		t.Fatal("unrelated SALU should not be blocked by pending VCC write")
	}

	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.Freq = 1 * timing.GHz
	cu.SIMDUnit = []SubComponent{NewSIMDUnit(cu, "CU.SIMD0", nil)}
	sched := NewScheduler(cu, nil, nil)
	wf := newTestWave()
	registerTestWave(cu, wf)

	vCmpx := insts.NewInst()
	vCmpx.Format = insts.FormatTable[insts.VOPC]
	vCmpx.FormatType = insts.VOPC
	vCmpx.ExeUnit = insts.ExeUnitVALU
	vCmpx.InstName = "v_cmpx_eq_u32_e32"
	sched.recordIssueBookkeeping(wf, vCmpx, 0, 0, 0)
	if wf.execution().VALUToScalarNotBefore != 0 {
		t.Fatalf("v_cmpx_* should not set VALUToScalarNotBefore, got %d", wf.execution().VALUToScalarNotBefore)
	}

	vCmp := insts.NewInst()
	vCmp.Format = insts.FormatTable[insts.VOPC]
	vCmp.FormatType = insts.VOPC
	vCmp.ExeUnit = insts.ExeUnitVALU
	vCmp.InstName = "v_cmp_eq_u32_e32"
	sched.recordIssueBookkeeping(wf, vCmp, 0, 0, 0)
	if wf.execution().VALUToScalarNotBefore != 0 {
		t.Fatalf("VALU->VCC should not hold unrelated SALUs, got %d", wf.execution().VALUToScalarNotBefore)
	}
	sched.noteDepCtrProducer(wf, vCmp)
	if got := cu.comp.Spec.Freq.Cycle(wf.execution().DepCtrVaVccReady); got != depCtrVaVccCycles {
		t.Fatalf("DepCtrVaVccReady = %d, want %d", got, depCtrVaVccCycles)
	}

	addCo := insts.NewInst()
	addCo.Format = insts.FormatTable[insts.VOP3b]
	addCo.FormatType = insts.VOP3b
	addCo.ExeUnit = insts.ExeUnitVALU
	addCo.InstName = "v_add_co_u32"
	addCo.Dst = insts.NewVRegOperand(4, 4, 1)
	addCo.SDst = insts.NewSRegOperand(6, 6, 1)
	sched.recordIssueBookkeeping(wf, addCo, 0, 0, 0)
	if got := cu.comp.Spec.Freq.Cycle(wf.execution().VALUToScalarNotBefore); got != depCtrVaSdstCycles {
		t.Fatalf("VALU->SGPR holdoff = %d, want %d", got, depCtrVaSdstCycles)
	}
}

func TestRDNA35SCCBranchWaitsBranchOnly(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.Freq = 1 * timing.GHz
	wf := newTestWave()
	registerTestWave(cu, wf)

	// sccBranchWaits only stalls branch instructions, not scalar s_*_saveexec.
	wf.execution().SCCBranchNotBefore = cu.comp.Spec.Freq.NCyclesLater(9, 0)
	saveExec := newTestScalarInst(insts.SOP1, "s_and_saveexec_b32", insts.NewSRegOperand(2, 2, 1), nil)
	if cu.sccBranchWaits(wf, saveExec) {
		t.Fatal("sccBranchWaits should not stall non-branch s_and_saveexec_b32")
	}
	brExec := insts.NewInst()
	brExec.Format = insts.FormatTable[insts.SOPP]
	brExec.FormatType = insts.SOPP
	brExec.ExeUnit = insts.ExeUnitBranch
	brExec.InstName = "s_cbranch_execz"
	if !cu.sccBranchWaits(wf, brExec) {
		t.Fatal("sccBranchWaits should hold conditional branch s_cbranch_execz")
	}
}

//nolint:funlen
func TestRDNA35LEVInterlocksAndDeallocVGPRs(t *testing.T) {
	cu := newTestComputeUnit("CU", nil)
	cu.comp.Spec.ArchitectureType = arch.RDNA35
	cu.comp.Spec.Freq = 1 * timing.GHz
	cu.SIMDUnit = []SubComponent{NewSIMDUnit(cu, "CU.SIMD0", nil)}
	sched := NewScheduler(cu, nil, nil)
	arb := NewIssueArbiter(cu)
	wf := newTestWave()
	registerTestWave(cu, wf)
	wf.state().HasScoreboard = true

	// 1. VOP3b with null SDst (v_add_co_ci_u32_e64 null / v_mad_u64_u32 null)
	// arms VA_SDST (+18 cy), matching silicon probe_va_ssrc m9/m13/m15.
	ciNull := insts.NewInst()
	ciNull.Format = insts.FormatTable[insts.VOP3b]
	ciNull.FormatType = insts.VOP3b
	ciNull.ExeUnit = insts.ExeUnitVALU
	ciNull.InstName = "v_add_co_ci_u32_e64"
	ciNull.Dst = insts.NewVRegOperand(5, 5, 1)
	ciNull.Src2 = insts.NewRegOperand(0, insts.VCCLO, 1)
	sched.recordIssueBookkeeping(wf, ciNull, 0, 0, 0)
	if got := cu.comp.Spec.Freq.Cycle(wf.execution().VALUToScalarNotBefore); got != depCtrVaSdstCycles {
		t.Fatalf("VOP3b null SDst VA_SDST = %d, want %d", got, depCtrVaSdstCycles)
	}

	// 2. depctr_va_vdst(0) waits on VA_VDSTNotBefore when active, and takes
	// only its 1-cycle drain when VA_VDST has already drained.
	depCtr := insts.NewInst()
	depCtr.ExeUnit = insts.ExeUnitSpecial
	depCtr.FormatType = insts.SOPP
	depCtr.InstName = "s_waitcnt_depctr"
	depCtr.DepCtrHoldCnt = 1
	depCtr.DepCtrSaSdst = 1
	depCtr.DepCtrVaSdst = 7
	depCtr.DepCtrVaSsrc = 1
	depCtr.DepCtrVaVcc = 1
	depCtr.DepCtrVmVsrc = 7
	depCtr.DepCtrVaVdst = 0
	wf.setTestInst(testInst(cu.comp.NewID(), depCtr))
	wf.execution().State = wavefront.WfRunning
	wf.state().VA_VDSTNotBefore = 16
	if p, c := sched.evalSWaitCntDepCtr(wf); p || c {
		t.Fatal("depctr_va_vdst(0) did not wait for VA_VDSTNotBefore")
	}
	wf.state().VA_VDSTNotBefore = 0
	if p, c := sched.evalSWaitCntDepCtr(wf); p || c {
		t.Fatal("depctr_va_vdst(0) skipped its 1-cycle drain")
	}
	if p, c := sched.evalSWaitCntDepCtr(wf); !p || !c {
		t.Fatal("depctr_va_vdst(0) did not complete after VA_VDST drained")
	}

	// 3. s_getreg_b32 drains VA_VDST (+16) and SALU (+8 non-SCC / +10 SCC).
	wf.execution().GetregNotBefore = 0
	sAdd := newTestScalarInst(insts.SOP2, "s_add_u32", insts.NewSRegOperand(2, 2, 1), insts.NewSRegOperand(2, 2, 1))
	sched.recordIssueBookkeeping(wf, sAdd, 0, 0, 0)
	if got := cu.comp.Spec.Freq.Cycle(wf.execution().GetregNotBefore); got != getregDrainCycles+saluResultLatency {
		t.Fatalf("s_add_u32 GetregNotBefore = %d, want %d", got, getregDrainCycles+saluResultLatency)
	}
	getreg := insts.NewInst()
	getreg.ExeUnit = insts.ExeUnitScalar
	getreg.FormatType = insts.SOPK
	getreg.InstName = "s_getreg_b32"
	wf.execution().GetregNotBefore = 0
	wf.state().VA_VDSTNotBefore = 16
	if !arb.stage1Blocked(wf, getreg) {
		t.Fatal("s_getreg_b32 did not wait for VA_VDSTNotBefore")
	}
	wf.state().VA_VDSTNotBefore = 0

	// 4. VALU reading VCC waits on SA_SDST (SALUSMEMUntil) and SALU writing
	// EXEC arms EXECVALUUntil (+8 cy before VALU/VMEM/LDS).
	sb := wf.scoreboard()
	sb.Clear()
	sb.MarkSALUSMEMHazard(sAdd, 0)
	if got := rdna35VALUVCCHazardWait(wf, ciNull); got != 8 {
		t.Fatalf("SA_SDST->VCC carry wait = %d, want 8", got)
	}
	orExec := newTestScalarInst(insts.SOP2, "s_or_b32", insts.NewRegOperand(0, insts.EXECLO, 1), nil)
	sb.Clear()
	sb.MarkSGPRVALUHazard(orExec, 8)
	vadd := makeTestVAddInst(4, 4)
	if !sb.HasHazard(vadd) || sb.hazardOnlyFromVALUVGPR(vadd) {
		t.Fatal("SALU EXEC write should stall VALU via EXECVALUUntil without VALU bypass")
	}
	if sb.HasHazard(sAdd) {
		t.Fatal("EXECVALUUntil should not stall unrelated SALUs")
	}

	// 5. buffer_gl0_inv obeys VA_VDSTNotBefore and evalSEndPgm waits for vscnt,
	// whereas s_sendmsg(MSG_DEALLOC_VGPRS) completes while global stores remain
	// outstanding (OutstandingVectorMemAccess == OutstandingVectorMemStore).
	gl0Inv := insts.NewInst()
	gl0Inv.ExeUnit = insts.ExeUnitSpecial
	gl0Inv.FormatType = insts.MUBUF
	gl0Inv.InstName = "buffer_gl0_inv"
	wf.state().VA_VDSTNotBefore = 16
	if !arb.stage1Blocked(wf, gl0Inv) {
		t.Fatal("buffer_gl0_inv did not wait for VA_VDSTNotBefore")
	}
	wf.state().VA_VDSTNotBefore = 0

	wf.execution().OutstandingVectorMemAccess = 4
	wf.execution().OutstandingVectorMemStore = 4
	endInst := insts.NewInst()
	endInst.ExeUnit = insts.ExeUnitSpecial
	endInst.InstName = "s_endpgm"
	wf.setTestInst(testInst(cu.comp.NewID(), endInst))
	if p, c, _ := sched.evalSEndPgm(wf); p || c {
		t.Fatal("s_endpgm completed while global stores (vscnt) were outstanding")
	}

	sendMsg := insts.NewInst()
	sendMsg.ExeUnit = insts.ExeUnitSpecial
	sendMsg.FormatType = insts.SOPP
	sendMsg.InstName = "s_sendmsg"
	sendMsg.SImm16 = &insts.Operand{OperandType: insts.IntOperand, IntValue: rdna35MsgDeallocVGPRs}
	wf.group().state().Raw.CodeObject = insts.CodeObjectMetadata{Present: true, HasMeta: true}
	wf.setTestInst(testInst(cu.comp.NewID(), sendMsg))
	wf.execution().State = wavefront.WfRunning
	if p, c := sched.evalSSendMsg(wf); !p || !c || !wf.execution().VGPRDeallocated {
		t.Fatalf("MSG_DEALLOC_VGPRS failed with pending stores: p=%v c=%v dealloc=%v",
			p, c, wf.execution().VGPRDeallocated)
	}
}

func TestRDNA35SALUSFPUSCCExecAndHalfRateClassification(t *testing.T) {
	// 1. writesSCC: multiplies, SFPU, moves, and s_pack_* do NOT write SCC;
	// integer ALU, SOPC compares, and SOPK add/cmp DO.
	for _, tc := range []struct {
		fmt  insts.FormatType
		name string
		want bool
	}{
		{insts.SOP2, "s_mul_i32", false},
		{insts.SOP2, "s_mul_hi_u32", false},
		{insts.SOP2, "s_mul_f32", false},
		{insts.SOP2, "s_add_f32", false},
		{insts.SOP1, "s_cvt_f32_u32", false},
		{insts.SOP2, "s_pack_hl_b32_b16", false},
		{insts.SOP1, "s_mov_b32", false},
		{insts.SOP1, "s_abs_i32", true},
		{insts.SOP2, "s_add_u32", true},
		{insts.SOPC, "s_cmp_lg_u32", true},
		{insts.SOPK, "s_addk_i32", true},
	} {
		inst := newTestScalarInst(tc.fmt, tc.name, insts.NewSRegOperand(2, 2, 1), insts.NewSRegOperand(3, 3, 1))
		if got := writesSCC(inst); got != tc.want {
			t.Fatalf("writesSCC(%s) = %v, want %v", tc.name, got, tc.want)
		}
	}

	// 2. Half-rate SALU (2 cy/op, 3 cy RAW) and WriteSFPU (1 cy/op, 4 cy RAW).
	for _, name := range []string{"s_mul_i32", "s_mul_hi_u32"} {
		inst := newTestScalarInst(insts.SOP2, name, insts.NewSRegOperand(2, 2, 1), nil)
		if !isHalfRateSALU(inst) || isSFPUInst(inst) {
			t.Fatalf("%s classification mismatch: halfRate=%v sfpu=%v", name, isHalfRateSALU(inst), isSFPUInst(inst))
		}
	}
	for _, name := range []string{"s_mul_f32", "s_add_f32", "s_cvt_f32_u32", "s_cvt_u32_f32"} {
		inst := newTestScalarInst(insts.SOP2, name, insts.NewSRegOperand(2, 2, 1), nil)
		if !isSFPUInst(inst) || isHalfRateSALU(inst) {
			t.Fatalf("%s classification mismatch: halfRate=%v sfpu=%v", name, isHalfRateSALU(inst), isSFPUInst(inst))
		}
	}

	// 3. Half-rate 64-bit VALU compare.
	cmp64 := insts.NewInst()
	cmp64.ExeUnit = insts.ExeUnitVALU
	cmp64.FormatType = insts.VOP3a
	cmp64.InstName = "v_cmp_gt_i64_e64"
	if !isHalfRateVALU(cmp64) {
		t.Fatal("v_cmp_gt_i64_e64 must be classified as half-rate VALU")
	}
}

func TestRDNA35EXECWriteAndVCmpxScoreboard(t *testing.T) {
	// s_cbranch_execz must NOT write EXEC; s_and_saveexec_b32 and
	// v_cmpx_lt_u32_e32 MUST write EXEC (and v_cmpx_* must NOT write VCC).
	brExec := insts.NewInst()
	brExec.ExeUnit = insts.ExeUnitBranch
	brExec.FormatType = insts.SOPP
	brExec.InstName = "s_cbranch_execz"
	if instWritesEXEC(brExec) {
		t.Fatal("s_cbranch_execz must not be treated as writing EXEC")
	}
	saveExec := newTestScalarInst(insts.SOP1, "s_and_saveexec_b32", insts.NewSRegOperand(4, 4, 1), nil)
	if !instWritesEXEC(saveExec) {
		t.Fatal("s_and_saveexec_b32 must be treated as writing EXEC")
	}
	vcmpx := insts.NewInst()
	vcmpx.ExeUnit = insts.ExeUnitVALU
	vcmpx.FormatType = insts.VOPC
	vcmpx.InstName = "v_cmpx_lt_u32_e32"
	if !isVCmpxInst(vcmpx) || !instWritesEXEC(vcmpx) {
		t.Fatal("v_cmpx_lt_u32_e32 must be recognized as v_cmpx writing EXEC")
	}
	sb := NewScoreboard()
	sb.MarkBusy(vcmpx, valuResultLatency)
	sb.MarkEXECVALUHazard(valuDelayLatency)
	sb.SetEXECBusy(depCtrVaSdstCycles)
	if sb.VCCBusyUntil != 0 {
		t.Fatalf("v_cmpx_lt_u32_e32 dirtied VCCBusyUntil=%d, want 0", sb.VCCBusyUntil)
	}
	if sb.EXECVALUUntil != valuDelayLatency || sb.EXECBusyUntil != depCtrVaSdstCycles {
		t.Fatalf("v_cmpx EXEC timers = (valu:%d, busy:%d), want (%d, %d)",
			sb.EXECVALUUntil, sb.EXECBusyUntil, valuDelayLatency, depCtrVaSdstCycles)
	}
}
