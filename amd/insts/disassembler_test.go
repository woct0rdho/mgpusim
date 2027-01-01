package insts_test

import (
	"bytes"
	"debug/elf"
	"errors"
	"fmt"
	"os"
	"strings"
	"testing"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

func TestDisassembler(t *testing.T) {
	RegisterFailHandler(Fail)
	RunSpecs(t, "GCN3 Disassembler")
}

var _ = Describe("GCN3 Disassembler", func() {

	var (
		disassembler *insts.Disassembler
		printer      *insts.InstPrinter
	)

	BeforeEach(func() {
		disassembler = insts.NewDisassembler()
		printer = insts.NewInstPrinter(nil)
	})

	It("should decode BF8C0F70", func() {
		buf := []byte{0x70, 0x0f, 0x8c, 0xbf}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("s_waitcnt vmcnt(0)"))
	})

	It("should decode the scalar source 0 of a gfx9 SDWA instruction", func() {
		// v_and_b32_sdwa v2, s2, v6 with DWORD selects: bit 23 of the SDWA
		// word marks source 0 as a scalar register, bit 31 source 1.
		disassembler.IsCDNA3 = true
		scalarSrc0 := []byte{0xf9, 0x0c, 0x04, 0x26, 0x02, 0x06, 0x86, 0x06}

		inst, err := disassembler.Decode(scalarSrc0)

		Expect(err).To(BeNil())
		Expect(inst.IsSdwa).To(BeTrue())
		Expect(inst.Src0.Register).To(Equal(insts.Regs[insts.S2]))
		Expect(inst.Src1.Register).To(Equal(insts.Regs[insts.V6]))
		Expect(inst.Dst.Register).To(Equal(insts.Regs[insts.V2]))

		// The same with source 1 scalar instead: v_and_b32_sdwa v2, v2, s6.
		scalarSrc1 := []byte{0xf9, 0x0c, 0x04, 0x26, 0x02, 0x06, 0x06, 0x86}

		inst, err = disassembler.Decode(scalarSrc1)

		Expect(err).To(BeNil())
		Expect(inst.Src0.Register).To(Equal(insts.Regs[insts.V2]))
		Expect(inst.Src1.Register).To(Equal(insts.Regs[insts.S6]))
	})

	It("should decode special scalar registers as gfx9 SDWA sources", func() {
		disassembler.IsCDNA3 = true
		// v_and_b32_sdwa v2, exec_lo, v6: scalar source 0 with operand code 126.
		execSrc0 := []byte{0xf9, 0x0c, 0x04, 0x26, 0x7e, 0x06, 0x86, 0x06}

		inst, err := disassembler.Decode(execSrc0)

		Expect(err).To(BeNil())
		Expect(inst.Src0.Register).To(Equal(insts.Regs[insts.EXECLO]))
		Expect(inst.Src1.Register).To(Equal(insts.Regs[insts.V6]))

		// v_and_b32_sdwa v2, v2, vcc_lo: scalar source 1 with operand code 106.
		vccSrc1 := []byte{0xf9, 0xd4, 0x04, 0x26, 0x02, 0x06, 0x06, 0x86}

		inst, err = disassembler.Decode(vccSrc1)

		Expect(err).To(BeNil())
		Expect(inst.Src0.Register).To(Equal(insts.Regs[insts.V2]))
		Expect(inst.Src1.Register).To(Equal(insts.Regs[insts.VCCLO]))
	})

	It("should decode m0 as a gfx9 SDWA source", func() {
		disassembler.IsCDNA3 = true
		// v_and_b32_sdwa v2, m0, v6: scalar source 0 with operand code 124.
		inst, err := disassembler.Decode([]byte{0xf9, 0x0c, 0x04, 0x26, 0x7c, 0x06, 0x86, 0x06})

		Expect(err).To(BeNil())
		Expect(inst.Src0.Register).To(Equal(insts.Regs[insts.M0]))
	})

	DescribeTable("should reject a gfx9 SDWA scalar source that it does not support",
		func(code byte) {
			disassembler.IsCDNA3 = true
			// v_and_b32_sdwa v2, <code>, v6 with the scalar flag of source 0.
			_, err := disassembler.Decode([]byte{0xf9, 0x0c, 0x04, 0x26, code, 0x06, 0x86, 0x06})
			Expect(err).To(MatchError(fmt.Sprintf("unsupported SDWA scalar source %d", code)))

			// v_and_b32_sdwa v2, v2, <code> with the scalar flag of source 1.
			word := uint32(0x260400f9) | uint32(code)<<9
			_, err = disassembler.Decode([]byte{byte(word), byte(word >> 8), byte(word >> 16), byte(word >> 24),
				0x02, 0x06, 0x06, 0x86})
			Expect(err).To(MatchError(fmt.Sprintf("unsupported SDWA scalar source %d", code)))
		},
		Entry("vcc_hi", byte(107)),
		Entry("ttmp0, tba_lo in the operand table", byte(108)),
		Entry("an unassigned code", byte(125)),
		Entry("exec_hi", byte(127)),
		Entry("the inline integer constant 1", byte(129)),
		Entry("the inline float constant 1/(2*pi)", byte(248)),
		Entry("a 32-bit literal", byte(255)),
	)

	It("should report an unsupported instruction with its size", func() {
		disassembler.IsCDNA3 = true
		// v_and_b32_sdwa v2, 1, v6: scalar-flagged constant source 0.
		_, err := disassembler.Decode([]byte{0xf9, 0x0c, 0x04, 0x26, 0x81, 0x06, 0x86, 0x06})

		var unsupported *insts.UnsupportedInstError
		Expect(errors.As(err, &unsupported)).To(BeTrue())
		Expect(unsupported.ByteSize).To(Equal(8))

		// With only its first word the instruction is incomplete, which is
		// not the same error.
		_, err = disassembler.Decode([]byte{0xf9, 0x0c, 0x04, 0x26})

		Expect(err).To(HaveOccurred())
		Expect(errors.As(err, &unsupported)).To(BeFalse())
	})

	It("should stay aligned after an unsupported instruction when disassembling", func() {
		disassembler.IsCDNA3 = true
		hsaco, err := os.ReadFile("../benchmarks/microbench/fp16throughput/kernels_gfx942.hsaco")
		Expect(err).To(BeNil())
		disassemble := func(image []byte) []string {
			file, err := elf.NewFile(bytes.NewReader(image))
			Expect(err).To(BeNil())
			var out bytes.Buffer
			disassembler.Disassemble(file, "kernels.hsaco", &out)
			return strings.Split(out.String(), "\n")
		}
		original := disassemble(hsaco)

		// Overwrite the 8-byte v_fma_f32 at offset 0x18 of .text with
		// v_and_b32_sdwa v2, 1, v6, which the decoder does not support.
		file, err := elf.NewFile(bytes.NewReader(hsaco))
		Expect(err).To(BeNil())
		at := file.Section(".text").Offset + 0x18
		Expect(hsaco[at : at+8]).To(Equal([]byte{0x04, 0x00, 0xcb, 0xd1, 0x02, 0x09, 0xc8, 0x03}))
		patched := bytes.Clone(hsaco)
		copy(patched[at:], []byte{0xf9, 0x0c, 0x04, 0x26, 0x81, 0x06, 0x86, 0x06})
		got := disassemble(patched)

		// Only that instruction's line differs: every later instruction
		// still decodes at its own address.
		Expect(got).To(HaveLen(len(original)))
		differing := 0
		for i := range got {
			if got[i] != original[i] {
				differing++
				Expect(original[i]).To(ContainSubstring("000000000018: D1CB0004 03C80902"))
				Expect(got[i]).To(ContainSubstring("<unsupported SDWA scalar source 129>"))
				Expect(got[i]).To(ContainSubstring("000000000018: 26040CF9 06860681"))
			}
		}
		Expect(differing).To(Equal(1))
	})

	It("should decode BE801D04 without a destination", func() {
		// s_setpc_b64 as it closes a long loop in code_fetch_latency.
		buf := []byte{0x04, 0x1d, 0x80, 0xbe}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.Dst).To(BeNil())
		Expect(inst.Src0.Register).To(Equal(insts.Regs[insts.S4]))
		Expect(inst.Src0.RegCount).To(Equal(2))
		Expect(inst.AssignsPC()).To(BeTrue())
		Expect(printer.Print(inst)).To(Equal("s_setpc_b64 s[4:5]"))
	})

	It("should decode BE841C00 with a destination", func() {
		// s_getpc_b64, the instruction before it in that sequence.
		buf := []byte{0x00, 0x1c, 0x84, 0xbe}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.Dst.Register).To(Equal(insts.Regs[insts.S4]))
		Expect(inst.Dst.RegCount).To(Equal(2))
		Expect(inst.AssignsPC()).To(BeFalse())
	})

	It("should decode BF8C0171", func() {
		buf := []byte{0x71, 0x01, 0x8c, 0xbf}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("s_waitcnt vmcnt(1) lgkmcnt(1)"))
	})

	It("should decode RDNA35 s_waitcnt_depctr depctr_va_vdst(0)", func() {
		disassembler.SetArchitecture(arch.RDNA35)
		buf := []byte{0x9f, 0x0f, 0x88, 0xbf}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.InstName).To(Equal("s_waitcnt_depctr"))
		Expect(inst.DepCtrVaVdst).To(Equal(0))
		Expect(inst.DepCtrSaSdst).To(Equal(1))
		Expect(inst.DepCtrVaSdst).To(Equal(7))
		Expect(inst.DepCtrVaSsrc).To(Equal(1))
		Expect(inst.DepCtrVaVcc).To(Equal(1))
		Expect(inst.DepCtrVmVsrc).To(Equal(7))
		Expect(inst.DepCtrHoldCnt).To(Equal(1))
	})

	It("should decode D81A0004 00000210", func() {
		buf := []byte{0x04, 0x00, 0x1A, 0xd8, 0x10, 0x02, 0x00, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("ds_write_b32 v16, v2 offset:4"))
	})

	It("should decode D86C0008 01000010", func() {
		buf := []byte{0x08, 0x00, 0x6c, 0xd8, 0x10, 0x00, 0x00, 0x01}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("ds_read_b32 v1, v16 offset:8"))
	})

	It("should decode D2850001 00000503", func() {
		buf := []byte{0x01, 0x00, 0x85, 0xd2, 0x03, 0x05, 0x00, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_mul_lo_u32 v1, v3, s2"))
	})

	It("should decode D2860004 00000503", func() {
		buf := []byte{0x04, 0x00, 0x86, 0xd2, 0x03, 0x05, 0x00, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_mul_hi_u32 v4, v3, s2"))
	})

	It("should decode 041C0D0E", func() {
		buf := []byte{0x0e, 0x0d, 0x1c, 0x04}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_sub_f32_e32 v14, v14, v6"))
	})

	It("should decode 7E224911", func() {
		buf := []byte{0x11, 0x49, 0x22, 0x7e}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_rsq_f32_e32 v17, v17"))
	})

	It("should decode 7E540900", func() {
		buf := []byte{0x00, 0x09, 0x54, 0x7e}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_cvt_f64_i32_e32 v[42:43], v0"))
	})

	It("should decode 7E221F0F", func() {
		buf := []byte{0x0f, 0x1f, 0x22, 0x7e}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_cvt_f32_f64_e32 v17, v[15:16]"))
	})

	It("should decode D281000F 0000012A", func() {
		buf := []byte{0x0f, 0x00, 0x81, 0xd2, 0x2a, 0x01, 0x00, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).
			To(Equal("v_mul_f64 v[15:16], v[42:43], s[0:1]"))
	})

	It("should decode D04E0100 00000111", func() {
		buf := []byte{0x00, 0x01, 0x4e, 0xd0, 0x11, 0x01, 0x00, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).
			To(Equal("v_cmp_nlt_f32_e64 s[0:1], |v17|, s0"))
	})

	It("should decode 309E9F16 BE2AAA9D", func() {
		buf := []byte{0x16, 0x9f, 0x9e, 0x30, 0x9d, 0xaa, 0x2a, 0xbe}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).
			To(Equal("v_madak_f32 v79, v22, v79, 0xbe2aaa9d"))
	})

	It("should decode D81C4200 002E1411", func() {
		buf := []byte{0x00, 0x42, 0x1c, 0xd8, 0x11, 0x14, 0x2e, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).
			To(Equal("ds_write2_b32 v17, v20, v46 offset1:66"))
	})

	It("should decode D81E4200 002E1411", func() {
		buf := []byte{0x00, 0x42, 0x1e, 0xd8, 0x11, 0x14, 0x2e, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).
			To(Equal("ds_write2st64_b32 v17, v20, v46 offset1:66"))
		// Regression: opcode 15 previously had SRC0Width/SRC1Width 0 in the decode
		// table, so both data operands were left nil and the LDS execution handler
		// (runDSWRITE2ST64B32) nil-paniced when a kernel used this instruction.
		Expect(inst.Data).NotTo(BeNil())
		Expect(inst.Data1).NotTo(BeNil())
	})

	It("should decode D81A03C0 0000211F", func() {
		buf := []byte{0xC0, 0x03, 0x1a, 0xd8, 0x1F, 0x21, 0x00, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).
			To(Equal("ds_write_b32 v31, v33 offset:960"))
	})

	It("should decode D11B0006 0002060D", func() {
		buf := []byte{0x06, 0x00, 0x1b, 0xd1, 0x0d, 0x06, 0x02, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).
			To(Equal("v_subrev_u32_e64 v6, s[0:1], s13, v3"))
	})

	It("should decode D11A0222 00020081", func() {
		buf := []byte{0x22, 0x02, 0x1a, 0xd1, 0x81, 0x00, 0x02, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).
			To(Equal("v_sub_u32_e64 v34, s[2:3], 1, v0"))
	})

	It("should decode D1CC0002 041A0504", func() {
		buf := []byte{0x02, 0x00, 0xcc, 0xd1, 0x04, 0x05, 0x1a, 0x04}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).
			To(Equal("v_fma_f64 v[2:3], v[4:5], v[2:3], v[6:7]"))
	})

	It("should decode 7E0C2106", func() {
		buf := []byte{0x06, 0x21, 0x0c, 0x7e}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).
			To(Equal("v_cvt_f64_f32_e32 v[6:7], v6"))
	})

	It("should decode D2800004 00000104", func() {
		buf := []byte{0x04, 0x00, 0x80, 0xd2, 0x04, 0x01, 0x00, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).
			To(Equal("v_add_f64 v[4:5], v[4:5], s[0:1]"))
	})

	It("should decode D1E10008 03CE0904", func() {
		buf := []byte{0x08, 0x00, 0xe1, 0xd1, 0x04, 0x09, 0xce, 0x03}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).
			To(Equal("v_div_scale_f64 v[8:9], s[0:1], v[4:5], v[4:5], -1.0"))
	})

	It("should devoce 7E144B08", func() {
		buf := []byte{0x08, 0x4b, 0x14, 0x7e}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).
			To(Equal("v_rcp_f64_e32 v[10:11], v[8:9]"))
	})

	It("should decode D1E30008 043A1508", func() {
		buf := []byte{0x08, 0x00, 0xe3, 0xd1, 0x08, 0x15, 0x3a, 0x04}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).
			To(Equal("v_div_fmas_f64 v[8:9], v[8:9], v[10:11], v[14:15]"))
	})

	It("should decode D1DF0002 03CE0D08", func() {
		buf := []byte{0x02, 0x00, 0xdf, 0xd1, 0x08, 0x0d, 0xce, 0x03}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).
			To(Equal("v_div_fixup_f64 v[2:3], v[8:9], v[6:7], -1.0"))
	})

	It("should decode D9BE0000 00000D09", func() {
		buf := []byte{0x00, 0x00, 0xbe, 0xd9, 0x09, 0x0d, 0x00, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).
			To(Equal("ds_write_b128 v9, v[13:16]"))
	})

	It("should decode D9FE0080 11000001", func() {
		buf := []byte{0x80, 0x00, 0xfe, 0xd9, 0x01, 0x00, 0x00, 0x11}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).
			To(Equal("ds_read_b128 v[17:20], v1 offset:128"))
	})
})

var _ = Describe("RDNA35 Disassembler", func() {
	var (
		disassembler *insts.Disassembler
		printer      *insts.InstPrinter
	)

	BeforeEach(func() {
		disassembler = insts.NewDisassembler()
		disassembler.SetArchitecture(arch.RDNA35)
		printer = insts.NewInstPrinter(nil)
	})

	It("should decode RDNA35 s_clause", func() {
		buf := []byte{0x01, 0x00, 0x85, 0xbf}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.InstName).To(Equal("s_clause"))
		Expect(printer.Print(inst)).To(Equal("s_clause 1"))
	})

	It("should decode RDNA35 s_sleep, s_wakeup, and s_code_end", func() {
		cases := []struct {
			buf  []byte
			name string
		}{
			{[]byte{0x01, 0x00, 0x83, 0xbf}, "s_sleep"},
			{[]byte{0x00, 0x00, 0xb4, 0xbf}, "s_wakeup"},
			{[]byte{0x00, 0x00, 0x9f, 0xbf}, "s_code_end"},
		}
		for _, tc := range cases {
			inst, err := disassembler.Decode(tc.buf)
			Expect(err).To(BeNil())
			Expect(inst.InstName).To(Equal(tc.name))
		}
	})

	It("should decode RDNA35 s_set_inst_prefetch_distance", func() {
		buf := []byte{0x01, 0x00, 0x84, 0xbf}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.InstName).To(Equal("s_set_inst_prefetch_distance"))
		Expect(printer.Print(inst)).To(Equal("s_set_inst_prefetch_distance 1"))
	})

	It("should decode RDNA35 s_mov_b64", func() {
		buf := []byte{0x10, 0x01, 0x92, 0xbe}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.InstName).To(Equal("s_mov_b64"))
		Expect(printer.Print(inst)).To(Equal("s_mov_b64 s[18:19], s[16:17]"))
	})

	It("should decode RDNA35 s_delay_alu", func() {
		buf := []byte{0x01, 0x00, 0x87, 0xbf}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.InstName).To(Equal("s_delay_alu"))
	})

	It("should decode RDNA35 shared s_nop", func() {
		buf := []byte{0x00, 0x00, 0x80, 0xbf}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("s_nop 0"))
	})

	It("should decode RDNA35 s_waitcnt", func() {
		buf := []byte{0xf7, 0x03, 0x89, 0xbf}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.InstName).To(Equal("s_waitcnt"))
		Expect(inst.VMCNT).To(Equal(0))
		Expect(inst.LKGMCNT).To(Equal(63))
	})

	It("should decode RDNA35 SOPK wait variants", func() {
		cases := []struct {
			name  string
			buf   []byte
			check func(*insts.Inst)
		}{
			{"s_waitcnt_vscnt", []byte{0x03, 0x00, 0x00, 0xbc}, func(i *insts.Inst) {
				Expect(i.VSCNT).To(Equal(3))
			}},
			{"s_waitcnt_vmcnt", []byte{0x05, 0x00, 0x80, 0xbc}, func(i *insts.Inst) {
				Expect(i.VMCNT).To(Equal(5))
			}},
			{"s_waitcnt_expcnt", []byte{0x02, 0x00, 0x00, 0xbd}, func(i *insts.Inst) {
				Expect(i.EXPCNT).To(Equal(2))
			}},
			{"s_waitcnt_lgkmcnt", []byte{0x07, 0x00, 0x80, 0xbd}, func(i *insts.Inst) {
				Expect(i.LKGMCNT).To(Equal(7))
			}},
		}
		for _, tc := range cases {
			inst, err := disassembler.Decode(tc.buf)
			Expect(err).To(BeNil())
			Expect(inst.InstName).To(Equal(tc.name))
			tc.check(inst)
		}
	})

	It("should decode RDNA35 v_nop", func() {
		buf := []byte{0x00, 0x00, 0x00, 0x7e}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.InstName).To(Equal("v_nop"))
		Expect(inst.ExeUnit).To(Equal(insts.ExeUnitVALU))
	})

	It("should decode RDNA35 s_setprio", func() {
		buf := []byte{0x01, 0x00, 0xb5, 0xbf}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.InstName).To(Equal("s_setprio"))
	})

	It("should decode RDNA35 s_sendmsg", func() {
		buf := []byte{0x03, 0x00, 0xb6, 0xbf}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.InstName).To(Equal("s_sendmsg"))
	})

	It("should decode RDNA35 branch opcodes", func() {
		buf := []byte{0x23, 0x00, 0xa5, 0xbf}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.InstName).To(Equal("s_cbranch_execz"))
		Expect(inst.SImm16.IntValue).To(Equal(int64(0x23)))
	})

	It("should decode RDNA35 s_barrier and s_endpgm", func() {
		barrierBuf := []byte{0x00, 0x00, 0xbd, 0xbf}
		endpgmBuf := []byte{0x00, 0x00, 0xb0, 0xbf}

		barrierInst, barrierErr := disassembler.Decode(barrierBuf)
		endpgmInst, endpgmErr := disassembler.Decode(endpgmBuf)

		Expect(barrierErr).To(BeNil())
		Expect(endpgmErr).To(BeNil())
		Expect(barrierInst.InstName).To(Equal("s_barrier"))
		Expect(endpgmInst.InstName).To(Equal("s_endpgm"))
	})

	It("should reject legacy SOPP opcode aliases on RDNA35", func() {
		buf := []byte{0x00, 0x00, 0x81, 0xbf}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(MatchError("rdna35 instruction format sopp, opcode 1 is not explicitly supported"))
		Expect(inst).To(BeNil())
	})

	It("should reject legacy SOP2 opcode aliases on RDNA35", func() {
		buf := []byte{0x00, 0x00, 0x80, 0x8b}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(MatchError("rdna35 instruction format sop2, opcode 23 is not explicitly supported"))
		Expect(inst).To(BeNil())
	})

	It("should decode RDNA35 buffer_gl0_inv", func() {
		buf := []byte{0x00, 0x00, 0xac, 0xe0, 0x00, 0x00, 0x00, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.InstName).To(Equal("buffer_gl0_inv"))
		Expect(printer.Print(inst)).To(Equal("buffer_gl0_inv"))
	})

	It("should decode RDNA35 s_load_b256", func() {
		buf := []byte{0x00, 0x02, 0x0c, 0xf4, 0x00, 0x00, 0x00, 0xf8}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.InstName).To(Equal("s_load_b256"))
		Expect(inst.Data.RegCount).To(Equal(8))
		Expect(inst.Offset.IntValue).To(Equal(int64(0)))
	})

	It("should decode RDNA35 sop2 subset", func() {
		lshlBuf := []byte{0x03, 0x84, 0x05, 0x84}
		ashrBuf := []byte{0x05, 0x9f, 0x03, 0x86}
		bfeBuf := []byte{0x00, 0x00, 0x00, 0x93}
		orBuf := []byte{0x7e, 0x04, 0x7e, 0x8c}
		cselectBuf := []byte{0xc1, 0x80, 0x00, 0x98}
		andNot1Buf := []byte{0x7e, 0x00, 0x6a, 0x91}
		orNot1Buf := []byte{0x12, 0x7e, 0x13, 0x92}

		lshlInst, lshlErr := disassembler.Decode(lshlBuf)
		ashrInst, ashrErr := disassembler.Decode(ashrBuf)
		bfeInst, bfeErr := disassembler.Decode(bfeBuf)
		orInst, orErr := disassembler.Decode(orBuf)
		cselectInst, cselectErr := disassembler.Decode(cselectBuf)
		andNot1Inst, andNot1Err := disassembler.Decode(andNot1Buf)
		orNot1Inst, orNot1Err := disassembler.Decode(orNot1Buf)

		Expect(lshlErr).To(BeNil())
		Expect(ashrErr).To(BeNil())
		Expect(bfeErr).To(BeNil())
		Expect(orErr).To(BeNil())
		Expect(cselectErr).To(BeNil())
		Expect(andNot1Err).To(BeNil())
		Expect(orNot1Err).To(BeNil())
		Expect(printer.Print(lshlInst)).To(Equal("s_lshl_b32 s5, s3, 4"))
		Expect(printer.Print(ashrInst)).To(Equal("s_ashr_i32 s3, s5, 31"))
		Expect(printer.Print(bfeInst)).To(Equal("s_bfe_i32 s0, s0, s0"))
		Expect(printer.Print(orInst)).To(Equal("s_or_b32 execlo, execlo, s4"))
		Expect(printer.Print(cselectInst)).To(Equal("s_cselect_b32 s0, -1, 0"))
		Expect(printer.Print(andNot1Inst)).To(Equal("s_and_not1_b32 vcclo, execlo, s0"))
		Expect(printer.Print(orNot1Inst)).To(Equal("s_or_not1_b32 s19, s18, execlo"))
	})

	It("should decode RDNA35 s_load_b128", func() {
		buf := []byte{0x00, 0x04, 0x08, 0xf4, 0x28, 0x00, 0x00, 0xf8}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.InstName).To(Equal("s_load_b128"))
		Expect(printer.Print(inst)).To(Equal("s_load_b128 s[16:19], s[0:1], 0x28"))
	})

	It("should decode RDNA35 wave32 saveexec ops as b32", func() {
		buf := []byte{0x05, 0x20, 0x8b, 0xbe}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.InstName).To(Equal("s_and_saveexec_b32"))
		Expect(printer.Print(inst)).To(Equal("s_and_saveexec_b32 s11, s5"))
	})

	It("should decode RDNA35 and-not1 saveexec op as b32", func() {
		buf := []byte{0x09, 0x30, 0x89, 0xbe}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.InstName).To(Equal("s_and_not1_saveexec_b32"))
		Expect(printer.Print(inst)).To(Equal("s_and_not1_saveexec_b32 s9, s9"))
	})

	It("should decode RDNA35 vop3a prefix", func() {
		buf := []byte{0x04, 0x00, 0x2c, 0xd7, 0x13, 0x04, 0x02, 0x02}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_mul_lo_u32 v4, s19, v2"))
	})

	It("should decode RDNA35 vop3b prefix", func() {
		buf := []byte{0x02, 0x03, 0x00, 0xd7, 0x08, 0x04, 0x02, 0x02}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_add_co_u32 v2, s3, s8, v2"))
	})

	It("should decode RDNA35 vop3a compare", func() {
		buf := []byte{0x02, 0x00, 0x4c, 0xd4, 0xc0, 0x00, 0x02, 0x02}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_cmp_gt_u32_e64 s2, 64, v0"))
	})

	It("should decode RDNA35 vop3a eq compare", func() {
		buf := []byte{0x03, 0x00, 0x4a, 0xd4, 0x80, 0x36, 0x02, 0x02}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_cmp_eq_u32_e64 s3, 0, v27"))
	})

	It("should decode RDNA35 vopcx remap", func() {
		buf := []byte{0x80, 0x36, 0x94, 0x7d}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_cmpx_eq_u32_e32 exec, 0, v27"))
	})

	It("should decode RDNA35 shared vopcx compares", func() {
		buf := []byte{0xc0, 0x00, 0x98, 0x7d}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_cmpx_gt_u32_e32 exec, 64, v0"))
	})

	It("should decode RDNA35 shared vopc compares", func() {
		eqBuf := []byte{0x80, 0x02, 0x94, 0x7c}
		gtBuf := []byte{0xc0, 0x00, 0x98, 0x7c}
		neBuf := []byte{0x81, 0x2e, 0x9a, 0x7c}

		eqInst, eqErr := disassembler.Decode(eqBuf)
		gtInst, gtErr := disassembler.Decode(gtBuf)
		neInst, neErr := disassembler.Decode(neBuf)

		Expect(eqErr).To(BeNil())
		Expect(gtErr).To(BeNil())
		Expect(neErr).To(BeNil())
		Expect(printer.Print(eqInst)).To(Equal("v_cmp_eq_u32_e32 vcc, 0, v1"))
		Expect(printer.Print(gtInst)).To(Equal("v_cmp_gt_u32_e32 vcc, 64, v0"))
		Expect(printer.Print(neInst)).To(Equal("v_cmp_ne_u32_e32 vcc, 1, v23"))
	})

	It("should decode RDNA35 vop2 lshrrev", func() {
		buf := []byte{0x84, 0x00, 0x02, 0x32}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_lshrrev_b32_e32 v1, 4, v0"))
	})

	It("should decode RDNA35 vop2 lshlrev", func() {
		buf := []byte{0x84, 0x02, 0x02, 0x30}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_lshlrev_b32_e32 v1, 4, v1"))
	})

	It("should decode RDNA35 vop2 add_nc with literal", func() {
		buf := []byte{0xff, 0x0a, 0x3a, 0x4a, 0x00, 0x04, 0x00, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_add_nc_u32_e32 v29, 0x400, v5"))
	})

	It("should decode RDNA35 vop2 mul_f32 remap", func() {
		buf := []byte{0x12, 0x03, 0x2e, 0x10}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_mul_f32_e32 v23, v18, v1"))
	})

	It("should decode RDNA35 vop2 mul_i32_i24 remap", func() {
		buf := []byte{0xce, 0x00, 0x26, 0x12}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_mul_i32_i24_e32 v19, -14, v0"))
	})

	It("should decode RDNA35 vop3a lshl_or", func() {
		buf := []byte{0x1a, 0x00, 0x56, 0xd6, 0x01, 0x11, 0x09, 0x04}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_lshl_or_b32 v26, v1, 8, v2"))
	})

	It("should decode RDNA35 vop3a or3", func() {
		buf := []byte{0x0a, 0x00, 0x58, 0xd6, 0x13, 0x25, 0x5e, 0x04}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_or3_b32 v10, v19, v18, v23"))
	})

	It("should decode RDNA35 vop3a mad_i32_i24", func() {
		buf := []byte{0x18, 0x00, 0x0a, 0xd6, 0x00, 0x9d, 0x59, 0x04}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.InstName).To(Equal("v_mad_i32_i24"))
	})

	It("should decode RDNA35 ds_store_b128", func() {
		buf := []byte{0x00, 0x00, 0x7c, 0xdb, 0x1a, 0x01, 0x00, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("ds_store_b128 v26, v[1:4]"))
	})

	It("should decode RDNA35 ds_load_b128", func() {
		buf := []byte{0x00, 0x00, 0xfc, 0xdb, 0x1f, 0x00, 0x00, 0x35}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("ds_load_b128 v[53:56], v31"))
	})

	It("should decode RDNA35 ds_store_b16_d16_hi", func() {
		buf := []byte{0x00, 0x00, 0x84, 0xda, 0x1a, 0x17, 0x00, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("ds_store_b16_d16_hi v26, v23"))
	})

	It("should decode RDNA35 vop3b null sdst", func() {
		buf := []byte{0x03, 0x7c, 0x20, 0xd5, 0x09, 0x06, 0x0e, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal(
			"v_add_co_ci_u32_e64 v3, null, s9, v3, s3",
		))
	})

	It("should decode RDNA35 vop3b literal constant", func() {
		buf := []byte{0xa1, 0x02, 0x00, 0xd7, 0xff, 0x02, 0x02, 0x02, 0x00, 0x02, 0x00, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.ByteSize).To(Equal(12))
		Expect(printer.Print(inst)).To(Equal(
			"v_add_co_u32 v161, s2, 0x200, v1",
		))
	})

	It("should decode RDNA35 null source operand", func() {
		buf := []byte{0x02, 0x7c, 0xfe, 0xd6, 0x12, 0x04, 0x02, 0x02}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal(
			"v_mad_u64_u32 v[2:3], null, s18, v2, 0",
		))
	})

	It("should decode RDNA35 global_load_b128 off form", func() {
		buf := []byte{0x00, 0x00, 0x5e, 0xdc, 0x05, 0x00, 0x7c, 0x01}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("global_load_b128 v[1:4], v[5:6], off"))
	})

	It("should decode RDNA35 global_store_b128 off form", func() {
		buf := []byte{0x00, 0x00, 0x76, 0xdc, 0x08, 0x15, 0x7c, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("global_store_b128 v[8:9], v[21:24], off"))
	})

	It("should decode RDNA35 vopd with literal", func() {
		buf := []byte{0x01, 0x01, 0x20, 0xca, 0xff, 0x38, 0x22, 0x03, 0x00, 0x0a, 0x00, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.FormatType).To(Equal(insts.VOPD))
		Expect(printer.Print(inst)).To(Equal(
			"v_dual_mov_b32 v3, v1 :: v_dual_add_nc_u32 v34, 0xa00, v28",
		))
		Expect(inst.ByteSize).To(Equal(12))
	})

	It("should decode RDNA35 vopd mov pair", func() {
		buf := []byte{0x09, 0x01, 0x10, 0xca, 0x0a, 0x01, 0x02, 0x01}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal(
			"v_dual_mov_b32 v1, v9 :: v_dual_mov_b32 v2, v10",
		))
	})

	It("should decode RDNA35 vopd lshl pair", func() {
		buf := []byte{0x01, 0x00, 0x22, 0xca, 0x81, 0x32, 0x10, 0x0a}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal(
			"v_dual_mov_b32 v10, s1 :: v_dual_lshlrev_b32 v17, 1, v25",
		))
	})

	It("should decode RDNA35 64-bit scalar comparison operands", func() {
		buf := []byte{0x0e, 0x02, 0x10, 0xbf}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.InstName).To(Equal("s_cmp_eq_u64"))
		Expect(inst.Src0.RegCount).To(Equal(2))
		Expect(inst.Src1.RegCount).To(Equal(2))
		Expect(printer.Print(inst)).To(Equal("s_cmp_eq_u64 s[14:15], s[2:3]"))
	})

	It("should decode RDNA35 wave32 signed 64-bit comparison destinations", func() {
		buf := []byte{0x02, 0x00, 0x54, 0xd4, 0x0e, 0x04, 0x00, 0x02}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.InstName).To(Equal("v_cmp_gt_i64_e64"))
		Expect(inst.Dst.RegCount).To(Equal(0))
		Expect(inst.Src0.RegCount).To(Equal(2))
		Expect(inst.Src1.RegCount).To(Equal(2))
		Expect(printer.Print(inst)).To(Equal("v_cmp_gt_i64_e64 s2, s[14:15], s[2:3]"))
	})

	It("should decode RDNA35 v_xor_b32 VOP2", func() {
		buf := []byte{0x15, 0x00, 0x00, 0x3a}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.FormatType).To(Equal(insts.VOP2))
		Expect(printer.Print(inst)).To(Equal("v_xor_b32_e32 v0, s21, v0"))
	})

	It("should decode RDNA35 v_sub_co_u32", func() {
		buf := []byte{0x12, 0x09, 0x01, 0xd7, 0x12, 0x03, 0x01, 0x02}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.FormatType).To(Equal(insts.VOP3b))
		Expect(inst.InstName).To(Equal("v_sub_co_u32"))
		Expect(printer.Print(inst)).To(Equal("v_sub_co_u32 v18, s9, v18, 1"))
	})

	It("should decode RDNA35 WMMA VOP3P", func() {
		buf := []byte{0x09, 0x40, 0x40, 0xcc, 0x35, 0x4b, 0x26, 0x1c}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.FormatType).To(Equal(insts.VOP3P))
		Expect(printer.Print(inst)).To(Equal(
			"v_wmma_f32_16x16x16_f16 v[9:16], v[53:60], v[37:44], v[9:16]",
		))
	})

	It("should decode RDNA35 packed add VOP3P", func() {
		buf := []byte{0x15, 0x40, 0x0f, 0xcc, 0x19, 0x2b, 0x02, 0x1a}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.FormatType).To(Equal(insts.VOP3P))
		Expect(printer.Print(inst)).To(Equal("v_pk_add_f16 v21, v25, v21"))
	})

	It("should decode RDNA35 mixed FMA half-output VOP3P instructions", func() {
		lo, err := disassembler.Decode(
			[]byte{0x0b, 0x00, 0x21, 0xcc, 0x00, 0x16, 0x02, 0x02},
		)
		Expect(err).To(BeNil())
		Expect(printer.Print(lo)).To(Equal("v_fma_mixlo_f16 v11, s0, v11, 0"))

		hi, err := disassembler.Decode(
			[]byte{0x0b, 0x00, 0x22, 0xcc, 0x00, 0x18, 0x02, 0x02},
		)
		Expect(err).To(BeNil())
		Expect(printer.Print(hi)).To(Equal("v_fma_mixhi_f16 v11, s0, v12, 0"))
	})

	It("should decode RDNA35 v_cndmask_b32_e64 remap", func() {
		buf := []byte{0x17, 0x00, 0x01, 0xd5, 0x80, 0x02, 0x05, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_cndmask_b32_e64 v23, 0, 1, s1"))
	})

	It("should decode RDNA35 v_and_or_b32", func() {
		buf := []byte{0x0a, 0x00, 0x57, 0xd6, 0xff, 0x36, 0x4a, 0x04, 0xe0, 0x00, 0x00, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.ByteSize).To(Equal(12))
		Expect(printer.Print(inst)).To(Equal("v_and_or_b32 v10, 0xe0, v27, v18"))
	})

	It("should decode RDNA35 v_mov_b16_e64", func() {
		buf := []byte{0x80, 0x00, 0x9c, 0xd5, 0x7f, 0x01, 0x01, 0x02}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_mov_b16_e64 v128.l, v127.l"))
	})

	It("should decode RDNA35 v_mov_b16_e64 op_sel", func() {
		buf := []byte{0x7f, 0x40, 0x9c, 0xd5, 0x84, 0x01, 0x01, 0x02}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal(
			"v_mov_b16_e64 v127.h, v132.l op_sel:[0,1]",
		))
	})

	It("should decode RDNA35 v_cvt_f16_f32 high-half destination", func() {
		buf := []byte{0x86, 0x40, 0x8a, 0xd5, 0x7a, 0x01, 0x01, 0x02}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.Src1).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_cvt_f16_f32 v134.h, v122"))
	})

	It("should print scratch segment loads without global alias", func() {
		inst := insts.NewInst()
		inst.FormatType = insts.FLAT
		inst.InstName = "flat_load_b32"
		inst.Segment = 1
		inst.Opcode = 20
		inst.Dst = insts.NewVRegOperand(257, 1, 1)
		inst.Addr = insts.NewVRegOperand(256, 0, 2)
		inst.SAddr = insts.NewIntOperand(0, 124)

		Expect(printer.Print(inst)).To(Equal("scratch_load_b32 v1, v[0:1]"))
	})

	It("should decode RDNA35 v_mov_b16_e32 with high destination", func() {
		buf := []byte{0x17, 0x39, 0x1e, 0x7f}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_mov_b16_e32 v15.h, v23.l"))
	})

	It("should decode RDNA35 v_mov_b16_e32 with high source", func() {
		buf := []byte{0x94, 0x39, 0x18, 0x7e}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_mov_b16_e32 v12.l, v20.h"))
	})

	It("should decode RDNA35 v_mov_b32_e32", func() {
		buf := []byte{0x80, 0x02, 0x02, 0x7e}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_mov_b32_e32 v1, 0"))
	})

	It("should decode RDNA35 v_add_f32_e32", func() {
		buf := []byte{0x0f, 0x21, 0x20, 0x06}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_add_f32_e32 v16, v15, v16"))
	})

	It("should decode V_CVT_F16_F32 high-half destination", func() {
		buf := []byte{0x0a, 0x15, 0x2a, 0x7f}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.FormatType).To(Equal(insts.VOP1))
		Expect(printer.Print(inst)).To(Equal("v_cvt_f16_f32 v21.h, v10"))
	})

	It("should decode RDNA35 v_readfirstlane_b32", func() {
		buf := []byte{0x00, 0x05, 0x06, 0x7e}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.FormatType).To(Equal(insts.VOP1))
		Expect(printer.Print(inst)).To(Equal("v_readfirstlane_b32 s3, v0"))
	})

	It("should decode RDNA35 v_cvt_f32_u32_e32", func() {
		buf := []byte{0x05, 0x0d, 0x0a, 0x7e}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(inst.FormatType).To(Equal(insts.VOP1))
		Expect(printer.Print(inst)).To(Equal("v_cvt_f32_u32_e32 v5, v5"))
	})

	It("should decode RDNA35 shared vopc e64 compare", func() {
		buf := []byte{0x00, 0x00, 0x4d, 0xd4, 0x81, 0x0a, 0x02, 0x02}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_cmp_ne_u32_e64 s0, 1, v5"))
	})
})

var _ = Describe("CDNA3 Disassembler", func() {
	var (
		disassembler *insts.Disassembler
		printer      *insts.InstPrinter
	)

	BeforeEach(func() {
		disassembler = insts.NewDisassembler()
		printer = insts.NewInstPrinter(nil)
	})

	It("should decode 68020203 as v_add_u32_e32", func() {
		// v_add_u32_e32 v1, s3, v1
		buf := []byte{0x03, 0x02, 0x02, 0x68}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_add_u32_e32 v1, s3, v1"))
	})

	It("should decode D1FF0000 04060002 as v_add3_u32", func() {
		// v_add3_u32 v0, s2, v0, v1
		buf := []byte{0x00, 0x00, 0xFF, 0xD1, 0x02, 0x00, 0x06, 0x04}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_add3_u32 v0, s2, v0, v1"))
	})

	It("should decode D2080002 04010002 as v_lshl_add_u64", func() {
		// v_lshl_add_u64 v[2:3], s[2:3], 0, v[0:1]
		buf := []byte{0x02, 0x00, 0x08, 0xD2, 0x02, 0x00, 0x01, 0x04}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("v_lshl_add_u64 v[2:3], s[2:3], 0, v[0:1]"))
	})

	It("should decode DC508000 067F0004 as global_load_dword", func() {
		disassembler.IsCDNA3 = true
		// global_load_dword v6, v[4:5], off
		buf := []byte{0x00, 0x80, 0x50, 0xDC, 0x04, 0x00, 0x7F, 0x06}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("global_load_dword v6, v[4:5], off"))
	})

	It("should decode DC708000 007F0200 as global_store_dword", func() {
		disassembler.IsCDNA3 = true
		// global_store_dword v[0:1], v2, off
		buf := []byte{0x00, 0x80, 0x70, 0xDC, 0x00, 0x02, 0x7F, 0x00}

		inst, err := disassembler.Decode(buf)

		Expect(err).To(BeNil())
		Expect(printer.Print(inst)).To(Equal("global_store_dword v[0:1], v2, off"))
	})
})

func TestCDNA3OverridesLegacyVOPEncodings(t *testing.T) {
	d := insts.NewDisassembler()
	cases := []struct {
		bytes     []byte
		cdna3Name string
		gcnName   string
	}{
		{[]byte{0x08, 0x21, 0x00, 0x08}, "v_fmac_f64_e32", "v_mul_legacy_f32"},
		{[]byte{0x12, 0x71, 0x00, 0x7e}, "v_mov_b64_e32", "v_movrelsd_b32"},
	}
	for _, tc := range cases {
		d.IsCDNA3 = false
		legacy, err := d.Decode(tc.bytes)
		if err != nil {
			t.Fatal(err)
		}
		if legacy.InstName != tc.gcnName || legacy.Dst.RegCount > 1 {
			t.Fatalf("unexpected legacy decode: %s %s", legacy.InstName, legacy.Dst)
		}

		d.IsCDNA3 = true
		native, err := d.Decode(tc.bytes)
		if err != nil {
			t.Fatal(err)
		}
		if native.InstName != tc.cdna3Name || native.Dst.RegCount != 2 || native.Src0.RegCount != 2 {
			t.Fatalf("unexpected CDNA3 decode: %s %s %s", native.InstName, native.Dst, native.Src0)
		}
		if native.FormatType == insts.VOP2 && (native.Src1.RegCount != 2 || native.Src2 != native.Dst) {
			t.Fatalf("invalid FMAC source operands: %s %s", native.Src1, native.Src2)
		}
	}
}
