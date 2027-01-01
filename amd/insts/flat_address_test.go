package insts_test

import (
	"encoding/binary"
	"testing"

	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

func TestCDNA3FlatAndGlobalAddressing(t *testing.T) {
	// AMD MI300 ISA, section 10.1: FLAT ignores SADDR and uses a 12-bit
	// unsigned offset; GLOBAL uses SADDR and a 13-bit signed offset.
	for _, tc := range []struct {
		name     string
		segment  uint32
		saddr    uint32
		offset   uint32
		wantRegs int
		wantBase int64
		wantOff  uint32
	}{
		{"flat_zero_saddr", 0, 0, 0, 2, 127, 0},
		{"flat_nonzero_saddr", 0, 6, 0, 2, 127, 0},
		{"flat_off", 0, 127, 0, 2, 127, 0},
		{"flat_unsigned_offset", 0, 0, 0x1ffc, 2, 127, 0xffc},
		{"global_s0", 2, 0, 4, 1, 0, 4},
		{"global_s6", 2, 6, 0, 1, 6, 0},
		{"global_off_negative_offset", 2, 127, 0x1ffc, 2, 127, 0xfffffffc},
	} {
		t.Run(tc.name, func(t *testing.T) {
			buf := make([]byte, 8)
			binary.LittleEndian.PutUint32(buf, 0xdc500000|tc.segment<<14|tc.offset)
			binary.LittleEndian.PutUint32(buf[4:], 0x02000002|tc.saddr<<16)
			d := insts.NewDisassembler()
			d.IsCDNA3 = true
			inst, err := d.Decode(buf)
			if err != nil {
				t.Fatal(err)
			}
			if inst.Addr.RegCount != tc.wantRegs || inst.SAddr.IntValue != tc.wantBase || inst.Offset0 != tc.wantOff {
				t.Fatalf("address regs=%d, scalar base=%d, offset=%#x; want %d, %d, %#x",
					inst.Addr.RegCount, inst.SAddr.IntValue, inst.Offset0, tc.wantRegs, tc.wantBase, tc.wantOff)
			}
		})
	}
}

func TestRDNA35GlobalSAddrZeroAddressing(t *testing.T) {
	// RDNA 3.5 GLOBAL encoding uses SADDR=0x7c (124) for NULL/OFF; SADDR=0
	// selects s[0:1] with a 32-bit VGPR offset (Addr.RegCount == 1).
	for _, tc := range []struct {
		name     string
		seg      uint32
		saddr    uint32
		wantRegs int
		wantBase int64
	}{
		{"global_s0", 2, 0, 1, 0},
		{"global_s16", 2, 16, 1, 16},
		{"global_null", 2, 0x7c, 2, 0x7c},
		{"flat_ignores_saddr_zero", 0, 0, 2, 0x7c},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// RDNA 3.5 FLAT word0: bits[31:26]=0x37 (0xdc000000), SEG=[17:16], OP=[24:18].
			// global_load_b128 is op=23.
			buf := make([]byte, 8)
			binary.LittleEndian.PutUint32(buf, 0xdc000000|(tc.seg<<16)|(23<<18))
			binary.LittleEndian.PutUint32(buf[4:], (4<<0)|(tc.saddr<<16)|(16<<24))
			d := insts.NewDisassembler()
			d.SetArchitecture(arch.RDNA35)
			inst, err := d.Decode(buf)
			if err != nil {
				t.Fatal(err)
			}
			if inst.Addr.RegCount != tc.wantRegs || inst.SAddr.IntValue != tc.wantBase {
				t.Fatalf("address regs=%d, scalar base=%d; want %d, %d",
					inst.Addr.RegCount, inst.SAddr.IntValue, tc.wantRegs, tc.wantBase)
			}
		})
	}
}

func TestRDNA35FlatCoherencyAndSVEDecoding(t *testing.T) {
	// RDNA 3.5 FLAT word0: DLC=[13], GLC=[14], SLC=[15], SEG=[17:16], OP=[24:18].
	// SCRATCH (SEG=1) word1: SVE=[23] (instruction bit 55).
	for _, tc := range []struct {
		name    string
		seg     uint32
		word0   uint32
		word1   uint32
		wantDLC bool
		wantGLC bool
		wantSLC bool
		wantSVE bool
	}{
		{"global_default", 2, 0, 0, false, false, false, false},
		{"global_dlc", 2, 1 << 13, 0, true, false, false, false},
		{"global_glc", 2, 1 << 14, 0, false, true, false, false},
		{"global_slc", 2, 1 << 15, 0, false, false, true, false},
		{"global_glc_dlc", 2, (1 << 14) | (1 << 13), 0, true, true, false, false},
		{"global_all", 2, (1 << 15) | (1 << 14) | (1 << 13), 0, true, true, true, false},
		{"scratch_sve0", 1, 0, 0, false, false, false, false},
		{"scratch_sve1", 1, 0, 1 << 23, false, false, false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			buf := make([]byte, 8)
			binary.LittleEndian.PutUint32(buf, 0xdc000000|(tc.seg<<16)|(23<<18)|tc.word0)
			binary.LittleEndian.PutUint32(buf[4:], (4<<0)|(0x7c<<16)|(16<<24)|tc.word1)
			d := insts.NewDisassembler()
			d.SetArchitecture(arch.RDNA35)
			inst, err := d.Decode(buf)
			if err != nil {
				t.Fatal(err)
			}
			if inst.DeviceLevelCoherent != tc.wantDLC ||
				inst.GlobalLevelCoherent != tc.wantGLC ||
				inst.SystemLevelCoherent != tc.wantSLC ||
				inst.ScratchVGPREnabled != tc.wantSVE {
				t.Fatalf("decoded (DLC=%v, GLC=%v, SLC=%v, SVE=%v); want (%v, %v, %v, %v)",
					inst.DeviceLevelCoherent, inst.GlobalLevelCoherent,
					inst.SystemLevelCoherent, inst.ScratchVGPREnabled,
					tc.wantDLC, tc.wantGLC, tc.wantSLC, tc.wantSVE)
			}
		})
	}
}
