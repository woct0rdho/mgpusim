package gcn3

import (
	"log"

	"github.com/sarchlab/mgpusim/v5/amd/emu"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

// flatPrecomputeScalarBase reads the scalar base register once (lane-invariant).
// Returns (hasSAddr, scalarBase). If hasSAddr is false, scalarBase is unused.
// decodeFLAT encodes SAddr mode via Addr.RegCount == 1 (handling GCN3's
// SAddr == 0 OFF rule while allowing s[0:1] on CDNA3 and RDNA 3.5).
func (u *ALU) flatPrecomputeScalarBase(
	state emu.InstEmuState,
) (bool, uint64) {
	inst := state.Inst()
	if inst.Addr != nil && inst.Addr.RegCount == 1 &&
		inst.SAddr != nil &&
		inst.SAddr.IntValue != 0x7F &&
		inst.SAddr.IntValue != 124 {
		sAddrReg := int(inst.SAddr.IntValue)
		sAddrOperand := insts.NewSRegOperand(sAddrReg, sAddrReg, 2)
		scalarBase := state.ReadOperand(sAddrOperand, 0)
		return true, scalarBase
	}
	return false, 0
}

// flatAddr computes the effective address for a flat/global instruction
// for a given lane. It handles:
//   - SAddr mode (scalar base + VGPR offset) vs OFF mode (VGPR pair as 64-bit addr)
//   - Signed 13-bit immediate offset (Offset0)
//
// GCN3 rules: SAddr is OFF when value is 0x7F or 0.
func (u *ALU) flatAddr(state emu.InstEmuState, laneID int) uint64 {
	hasSAddr, scalarBase := u.flatPrecomputeScalarBase(state)
	return u.flatAddrWithScalar(state, laneID, hasSAddr, scalarBase)
}

// flatAddrWithScalar computes the effective address using a precomputed
// scalar base, avoiding redundant scalar register reads across lanes.
func (u *ALU) flatAddrWithScalar(
	state emu.InstEmuState, laneID int,
	hasSAddr bool, scalarBase uint64,
) uint64 {
	inst := state.Inst()

	// Read the VGPR address component
	addr := state.ReadOperand(inst.Addr, laneID)

	if hasSAddr {
		// SAddr mode: addr = scalar_base + zero_extend(VGPR_32) + offset
		addr = scalarBase + (addr & 0xFFFFFFFF)
	}

	// Add signed immediate offset
	if inst.Offset0 != 0 {
		addr += uint64(int64(int32(inst.Offset0)))
	}

	return addr
}

//nolint:gocyclo
//nolint:funlen
func (u *ALU) runFlat(state emu.InstEmuState) {
	inst := state.Inst()

	if inst.Segment == 1 {
		byteSize, ok := emu.ScratchOpcodeByteSize(int(inst.Opcode))
		if !ok {
			log.Panicf("Opcode %d for scratch FLAT format is not implemented", inst.Opcode)
		}

		if inst.Opcode >= 24 {
			u.runScratchStoreST(state, byteSize)
		} else {
			u.runScratchLoadST(state, byteSize)
		}
		return
	}

	switch flatInstName(inst) {
	case "flat_load_ubyte":
		u.runFlatLoadUByte(state)
	case "flat_load_sbyte":
		u.runFlatLoadSByte(state)
	case "flat_load_ushort":
		u.runFlatLoadUShort(state)
	case "flat_load_dword":
		u.runFlatLoadDWord(state)
	case "flat_load_dwordx2":
		u.runFlatLoadDWordX2(state)
	case "flat_load_dwordx4", "flat_load_b128":
		u.runFlatLoadDWordX4(state)
	case "flat_store_b8", "flat_store_byte":
		u.runFlatStoreSubDWord(state, 0, 1)
	case "flat_store_b16", "flat_store_short":
		u.runFlatStoreSubDWord(state, 0, 2)
	case "flat_store_d16_hi_b8", "global_store_d16_hi_b8":
		u.runFlatStoreSubDWord(state, 2, 1)
	case "flat_store_d16_hi_b16", "global_store_d16_hi_b16":
		u.runFlatStoreSubDWord(state, 2, 2)
	case "flat_store_b32", "flat_store_dword":
		u.runFlatStoreDWord(state)
	case "flat_store_b64", "flat_store_dwordx2":
		u.runFlatStoreDWordX2(state)
	case "flat_store_dwordx3":
		u.runFlatStoreDWordX3(state)
	case "flat_store_dwordx4", "flat_store_b128":
		u.runFlatStoreDWordX4(state)
	default:
		log.Panicf("Opcode %d for FLAT format is not implemented", inst.Opcode)
	}
}

var flatSemanticNames = map[insts.Opcode]string{
	16: "flat_load_ubyte",
	17: "flat_load_sbyte",
	18: "flat_load_ushort",
	20: "flat_load_dword",
	21: "flat_load_dwordx2",
	23: "flat_load_dwordx4",
	26: "flat_store_b32",
	28: "flat_store_dword",
	29: "flat_store_dwordx2",
	30: "flat_store_dwordx3",
	31: "flat_store_dwordx4",
}

func flatInstName(inst *insts.Inst) string {
	if inst.InstName != "" {
		return inst.InstName
	}

	return flatSemanticNames[inst.Opcode]
}

func scratchSTAddr(state emu.InstEmuState, laneID int, offset uint32) uint32 {
	wf, ok := state.(*emu.Wavefront)
	if !ok {
		log.Panicf("scratch access requires wavefront state")
	}

	perLaneBytes := len(wf.Scratch) / wf.LaneCount()
	if int(offset) >= perLaneBytes {
		log.Panicf(
			"scratch access out of range: lane=%d offset=%d per-lane=%d",
			laneID,
			offset,
			perLaneBytes,
		)
	}
	return uint32(laneID*perLaneBytes) + offset
}

func (u *ALU) runScratchStoreST(state emu.InstEmuState, byteSize int) {
	inst := state.Inst()
	if inst.ScratchVGPREnabled || inst.SAddr == nil || inst.SAddr.IntValue != 124 {
		log.Panicf("scratch store mode is not implemented")
	}

	wf, ok := state.(*emu.Wavefront)
	if !ok {
		log.Panicf("scratch store requires wavefront state")
	}

	offset := int32(inst.Offset0)
	if offset < 0 {
		log.Panicf("scratch store with negative offset is not implemented")
	}

	exec := state.EXEC()
	for i := 0; i < wf.LaneCount(); i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr := scratchSTAddr(state, i, uint32(offset))
		data := state.ReadOperandBytes(inst.Data, i, byteSize)
		copy(wf.Scratch[addr:addr+uint32(byteSize)], data)
	}
}

func (u *ALU) runScratchLoadST(state emu.InstEmuState, byteSize int) {
	inst := state.Inst()
	if inst.ScratchVGPREnabled || inst.SAddr == nil || inst.SAddr.IntValue != 124 {
		log.Panicf("scratch load mode is not implemented")
	}

	wf, ok := state.(*emu.Wavefront)
	if !ok {
		log.Panicf("scratch load requires wavefront state")
	}

	offset := int32(inst.Offset0)
	if offset < 0 {
		log.Panicf("scratch load with negative offset is not implemented")
	}

	exec := state.EXEC()
	for i := 0; i < wf.LaneCount(); i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr := scratchSTAddr(state, i, uint32(offset))
		state.WriteOperandBytes(inst.Dst, i, wf.Scratch[addr:addr+uint32(byteSize)])
	}
}

func (u *ALU) runFlatLoadUByte(state emu.InstEmuState) {
	inst := state.Inst()
	pid := state.PID()
	exec := state.EXEC()
	hasSAddr, scalarBase := u.flatPrecomputeScalarBase(state)
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr := u.flatAddrWithScalar(state, i, hasSAddr, scalarBase)
		buf := u.storageAccessor.Read(pid, addr, 4)
		buf[1] = 0
		buf[2] = 0
		buf[3] = 0

		state.WriteOperandBytes(inst.Dst, i, buf)
	}
}

func (u *ALU) runFlatLoadSByte(state emu.InstEmuState) {
	inst := state.Inst()
	pid := state.PID()
	exec := state.EXEC()
	hasSAddr, scalarBase := u.flatPrecomputeScalarBase(state)
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr := u.flatAddrWithScalar(state, i, hasSAddr, scalarBase)
		buf := u.storageAccessor.Read(pid, addr, 4)
		signedByte := int8(buf[0])
		extendedValue := int32(signedByte)
		result := insts.Uint32ToBytes(uint32(extendedValue))
		state.WriteOperandBytes(inst.Dst, i, result)
	}
}

func (u *ALU) runFlatLoadUShort(state emu.InstEmuState) {
	inst := state.Inst()
	pid := state.PID()
	exec := state.EXEC()
	hasSAddr, scalarBase := u.flatPrecomputeScalarBase(state)
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr := u.flatAddrWithScalar(state, i, hasSAddr, scalarBase)
		buf := u.storageAccessor.Read(pid, addr, 4)
		buf[2] = 0
		buf[3] = 0

		state.WriteOperandBytes(inst.Dst, i, buf)
	}
}

func (u *ALU) runFlatLoadDWord(state emu.InstEmuState) {
	inst := state.Inst()
	pid := state.PID()
	exec := state.EXEC()
	hasSAddr, scalarBase := u.flatPrecomputeScalarBase(state)
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr := u.flatAddrWithScalar(state, i, hasSAddr, scalarBase)
		buf := u.storageAccessor.Read(pid, addr, 4)
		state.WriteOperandBytes(inst.Dst, i, buf)
	}
}

func (u *ALU) runFlatLoadDWordX2(state emu.InstEmuState) {
	inst := state.Inst()
	pid := state.PID()
	exec := state.EXEC()
	hasSAddr, scalarBase := u.flatPrecomputeScalarBase(state)
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr := u.flatAddrWithScalar(state, i, hasSAddr, scalarBase)
		buf := u.storageAccessor.Read(pid, addr, 8)
		state.WriteOperandBytes(inst.Dst, i, buf)
	}
}

func (u *ALU) runFlatLoadDWordX4(state emu.InstEmuState) {
	inst := state.Inst()
	pid := state.PID()
	exec := state.EXEC()
	hasSAddr, scalarBase := u.flatPrecomputeScalarBase(state)
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr := u.flatAddrWithScalar(state, i, hasSAddr, scalarBase)
		buf := u.storageAccessor.Read(pid, addr, 16)
		state.WriteOperandBytes(inst.Dst, i, buf)
	}
}

func (u *ALU) runFlatStoreSubDWord(
	state emu.InstEmuState, byteOffset, byteSize int,
) {
	inst := state.Inst()
	pid := state.PID()
	exec := state.EXEC()
	hasSAddr, scalarBase := u.flatPrecomputeScalarBase(state)

	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr := u.flatAddrWithScalar(state, i, hasSAddr, scalarBase)
		data := state.ReadOperandBytes(inst.Data, i, 4)
		u.storageAccessor.Write(pid, addr, data[byteOffset:byteOffset+byteSize])
	}
}

func (u *ALU) runFlatStoreDWord(state emu.InstEmuState) {
	inst := state.Inst()
	pid := state.PID()
	exec := state.EXEC()
	hasSAddr, scalarBase := u.flatPrecomputeScalarBase(state)

	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr := u.flatAddrWithScalar(state, i, hasSAddr, scalarBase)
		data := state.ReadOperandBytes(inst.Data, i, 4)
		u.storageAccessor.Write(pid, addr, data)
	}
}

func (u *ALU) runFlatStoreDWordX2(state emu.InstEmuState) {
	inst := state.Inst()
	pid := state.PID()
	exec := state.EXEC()
	hasSAddr, scalarBase := u.flatPrecomputeScalarBase(state)
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr := u.flatAddrWithScalar(state, i, hasSAddr, scalarBase)
		data := state.ReadOperandBytes(inst.Data, i, 8)
		u.storageAccessor.Write(pid, addr, data)
	}
}

func (u *ALU) runFlatStoreDWordX3(state emu.InstEmuState) {
	inst := state.Inst()
	pid := state.PID()
	exec := state.EXEC()
	hasSAddr, scalarBase := u.flatPrecomputeScalarBase(state)
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr := u.flatAddrWithScalar(state, i, hasSAddr, scalarBase)
		data := state.ReadOperandBytes(inst.Data, i, 12)
		u.storageAccessor.Write(pid, addr, data)
	}
}

func (u *ALU) runFlatStoreDWordX4(state emu.InstEmuState) {
	inst := state.Inst()
	pid := state.PID()
	exec := state.EXEC()
	hasSAddr, scalarBase := u.flatPrecomputeScalarBase(state)
	for i := 0; i < 64; i++ {
		if exec&(1<<uint(i)) == 0 {
			continue
		}

		addr := u.flatAddrWithScalar(state, i, hasSAddr, scalarBase)
		data := state.ReadOperandBytes(inst.Data, i, 16)
		u.storageAccessor.Write(pid, addr, data)
	}
}
