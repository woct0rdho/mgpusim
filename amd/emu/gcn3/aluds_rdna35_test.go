package gcn3

import (
	"testing"

	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

func newDSState() (*ALU, *mockInstState) {
	alu := NewALU(nil)
	alu.lds = make([]byte, 4096)
	return alu, newMockInstState()
}

func TestRDNA35DSLoad2AddrB32(t *testing.T) {
	alu, state := newDSState()
	inst := insts.NewInst()
	inst.FormatType = insts.DS
	inst.InstName = "ds_load_2addr_b32"
	inst.Offset0 = 1
	inst.Offset1 = 3
	inst.Addr = insts.NewVRegOperand(0, 0, 1)
	inst.Dst = insts.NewVRegOperand(4, 4, 2)
	state.inst = inst
	state.exec = 1
	state.WriteReg(insts.VReg(0), 1, 0, insts.Uint32ToBytes(100))
	copy(alu.lds[104:], insts.Uint32ToBytes(11))
	copy(alu.lds[112:], insts.Uint32ToBytes(22))

	alu.Run(state)

	buf := state.ReadReg(insts.VReg(4), 2, 0)
	if insts.BytesToUint32(buf[0:4]) != 11 || insts.BytesToUint32(buf[4:8]) != 22 {
		t.Fatalf("2addr b32 load = %v", buf)
	}
}

func TestRDNA35DS2AddrStride64(t *testing.T) {
	alu, state := newDSState()
	store := insts.NewInst()
	store.FormatType = insts.DS
	store.InstName = "ds_store_2addr_stride64_b32"
	store.Offset0 = 1
	store.Offset1 = 2
	store.Addr = insts.NewVRegOperand(0, 0, 1)
	store.Data = insts.NewVRegOperand(4, 4, 1)
	store.Data1 = insts.NewVRegOperand(5, 5, 1)
	state.inst = store
	state.exec = 1
	state.WriteReg(insts.VReg(0), 1, 0, insts.Uint32ToBytes(100))
	state.WriteReg(insts.VReg(4), 1, 0, insts.Uint32ToBytes(7))
	state.WriteReg(insts.VReg(5), 1, 0, insts.Uint32ToBytes(9))
	alu.Run(state)

	// stride64 scales offsets by 4*64 = 256 bytes.
	if got := insts.BytesToUint32(alu.lds[100+1*256:]); got != 7 {
		t.Fatalf("stride64 store0 = %d", got)
	}
	if got := insts.BytesToUint32(alu.lds[100+2*256:]); got != 9 {
		t.Fatalf("stride64 store1 = %d", got)
	}

	load := insts.NewInst()
	load.FormatType = insts.DS
	load.InstName = "ds_load_2addr_stride64_b32"
	load.Offset0 = 1
	load.Offset1 = 2
	load.Addr = insts.NewVRegOperand(0, 0, 1)
	load.Dst = insts.NewVRegOperand(3, 3, 2)
	state.inst = load
	alu.Run(state)
	buf := state.ReadReg(insts.VReg(3), 2, 0)
	if insts.BytesToUint32(buf[0:4]) != 7 || insts.BytesToUint32(buf[4:8]) != 9 {
		t.Fatalf("stride64 load = %v", buf)
	}
}

func TestRDNA35DS96And128Widths(t *testing.T) {
	alu, state := newDSState()
	store := insts.NewInst()
	store.FormatType = insts.DS
	store.InstName = "ds_store_b96"
	store.Addr = insts.NewVRegOperand(0, 0, 1)
	store.Data = insts.NewVRegOperand(4, 4, 3)
	state.inst = store
	state.exec = 1
	state.WriteReg(insts.VReg(0), 1, 0, insts.Uint32ToBytes(64))
	state.WriteReg(insts.VReg(4), 3, 0, []byte{1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0})
	alu.Run(state)
	if got := insts.BytesToUint32(alu.lds[64:]); got != 1 {
		t.Fatalf("b96 store word0 = %d", got)
	}
	if got := insts.BytesToUint32(alu.lds[72:]); got != 3 {
		t.Fatalf("b96 store word2 = %d", got)
	}

	load := insts.NewInst()
	load.FormatType = insts.DS
	load.InstName = "ds_load_b96"
	load.Addr = insts.NewVRegOperand(0, 0, 1)
	load.Dst = insts.NewVRegOperand(8, 8, 3)
	state.inst = load
	alu.Run(state)
	buf := state.ReadReg(insts.VReg(8), 3, 0)
	if insts.BytesToUint32(buf[0:4]) != 1 || insts.BytesToUint32(buf[8:12]) != 3 {
		t.Fatalf("b96 load = %v", buf)
	}
}

func TestRDNA35DSSmallSignedAndD16Loads(t *testing.T) {
	alu, state := newDSState()
	alu.lds[40] = 0xfe // -2 as i8, 254 as u8
	alu.lds[41] = 0xff // high byte for 0xfffe u16/i16

	for _, tc := range []struct {
		name      string
		hiInitial uint32
		want      uint32
	}{
		{"ds_load_u8", 0, 0xfe},
		{"ds_load_i8", 0, 0xfffffffe},
		{"ds_load_u16", 0, 0x0000fffe},
		{"ds_load_i16", 0, 0xfffffffe},
		{"ds_load_u8_d16", 0x12345678, 0x123400fe},
		{"ds_load_u8_d16_hi", 0x12345678, 0x00fe5678},
		{"ds_load_i8_d16", 0x12345678, 0x1234fffe},
		{"ds_load_i8_d16_hi", 0x12345678, 0xfffe5678},
		{"ds_load_u16_d16", 0x12345678, 0x1234fffe},
		{"ds_load_u16_d16_hi", 0x12345678, 0xfffe5678},
		{"ds_load_i16_d16", 0x12345678, 0x1234fffe},
		{"ds_load_i16_d16_hi", 0x12345678, 0xfffe5678},
	} {
		inst := insts.NewInst()
		inst.FormatType = insts.DS
		inst.InstName = tc.name
		inst.Addr = insts.NewVRegOperand(0, 0, 1)
		inst.Dst = insts.NewVRegOperand(2, 2, 1)
		state.inst = inst
		state.exec = 1
		state.WriteReg(insts.VReg(0), 1, 0, insts.Uint32ToBytes(40))
		state.WriteReg(insts.VReg(2), 1, 0, insts.Uint32ToBytes(tc.hiInitial))
		alu.Run(state)
		got := insts.BytesToUint32(state.ReadReg(insts.VReg(2), 1, 0))
		if got != tc.want {
			t.Fatalf("%s = %#x, want %#x", tc.name, got, tc.want)
		}
	}
}

func TestRDNA35DSStoreD16HiSources(t *testing.T) {
	for _, tc := range []struct {
		name string
		want []byte
	}{
		{"ds_store_b8_d16_hi", []byte{0x34}},
		{"ds_store_b16_d16_hi", []byte{0x34, 0x12}},
	} {
		alu, state := newDSState()
		inst := insts.NewInst()
		inst.FormatType = insts.DS
		inst.InstName = tc.name
		inst.Addr = insts.NewVRegOperand(0, 0, 1)
		inst.Data = insts.NewVRegOperand(4, 4, 1)
		state.inst = inst
		state.exec = 1
		state.WriteReg(insts.VReg(0), 1, 0, insts.Uint32ToBytes(100))
		state.WriteReg(insts.VReg(4), 1, 0, insts.Uint32ToBytes(0x12345678))
		alu.Run(state)
		got := alu.lds[100 : 100+len(tc.want)]
		if string(got) != string(tc.want) {
			t.Fatalf("%s = %x, want %x", tc.name, got, tc.want)
		}
	}
}
