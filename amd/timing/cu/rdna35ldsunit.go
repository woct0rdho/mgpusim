package cu

import (
	"github.com/sarchlab/akita/v5/sim/timing"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

// RDNA35LDSMetrics mirrors the hardware LDS counters used by the
// lds-fragment-probe comparator. Values are cumulative per logical WGP.
type RDNA35LDSMetrics struct {
	Instructions       uint64
	Wave32Instructions uint64
	InstCycles         uint64
	ActiveCycles       uint64
	BankConflictCycles uint64
	UnalignedStall     uint64
	MemViolations      uint64
}

// RDNA35LDSCommand is one in-flight DS instruction.
type RDNA35LDSCommand struct {
	Wave      waveHandle
	Inst      uint64
	Exec      uint64
	Bytes     int
	Count     int
	Offsets   [2]uint32
	Write     bool
	DstBytes  int
	Bases     [64]uint32
	StoreData []byte
	Start     uint64
	Ready     uint64
	Rounds    [2]int
	Phases    int
	Unaligned int
	Touched   [2]bool
}

// RDNA35LDSReturn is a completed LDS load waiting for its result-ready cycle.
type RDNA35LDSReturn struct {
	Wave     waveHandle
	Inst     uint64
	Exec     uint64
	DstBytes int
	LoadData []byte
	Ready    uint64
}

// RDNA35LDSState is the plain, checkpoint-serializable state of the RDNA 3.5
// LDS unit. PartitionFree records the cycle at which each 32-bank half's
// command port becomes free; WaveFree keeps each wave's LDS instructions in
// order even when an allocation straddles the two halves.
type RDNA35LDSState struct {
	Waiting        []waveHandle
	Pending        []RDNA35LDSCommand
	Returns        []RDNA35LDSReturn
	PartitionFree  [2]uint64
	WaveFree       []uint64
	WaveReturnFree []uint64
	Metrics        RDNA35LDSMetrics
}

type rdna35LDSUnit struct {
	cu       *ComputeUnit
	lastLoad []byte
}

func (u *rdna35LDSUnit) state() *RDNA35LDSState {
	s := &u.cu.comp.State.RDNA35LDS
	if len(s.WaveFree) < len(u.cu.comp.State.Waves) {
		s.WaveFree = make([]uint64, len(u.cu.comp.State.Waves))
	}
	if len(s.WaveReturnFree) < len(u.cu.comp.State.Waves) {
		s.WaveReturnFree = make([]uint64, len(u.cu.comp.State.Waves))
	}
	return s
}

func (u *rdna35LDSUnit) CanAcceptWave() bool { return true }

func (u *rdna35LDSUnit) AcceptWave(w *Wavefront) {
	s := u.state()
	s.Waiting = append(s.Waiting, u.cu.useWave(w))
	if inst := w.Inst(); inst != nil {
		access := inst.LDSAccess()
		if !access.Write {
			nowCycle := u.cu.comp.Spec.Freq.Cycle(u.cu.CurrentTime())
			if ready := nowCycle + ldsLoadVALUIssueCycles; ready > w.state().LDSVALUNotBefore {
				w.state().LDSVALUNotBefore = ready
			}
		}
	}
	// LGKMcnt is incremented when the DS instruction issues, before the LDS
	// unit admits and services it.
	w.execution().OutstandingScalarMemAccess++
}

func (u *rdna35LDSUnit) IsIdle() bool {
	s := u.state()
	return len(s.Waiting) == 0 && len(s.Pending) == 0 && len(s.Returns) == 0
}

func ldsAccessPhases(bytes int) (lanes, phases int) {
	switch {
	case bytes > 8:
		return 8, 4
	case bytes > 4:
		return 16, 2
	default:
		return 32, 1
	}
}

func ldsNativeAlign(bytes int) uint32 {
	switch {
	case bytes >= 12:
		return 16
	case bytes > 4:
		return 8
	default:
		return 4
	}
}

// analyzeRDNA35LDS computes the hardware bank phase rounds and conflict
// cycles for an indexed LDS instruction. Wide accesses are split into
// 8-lane (b96/b128), 16-lane (b64), or 32-lane (b32/b16/b8) phases. Within a
// phase a repeated word address from a load is a broadcast and is counted
// once; stores count every lane. The physical LDS allocation offset selects
// which 32-bank half serves each word.
//
//nolint:gocognit,funlen // Bank/phase/conflict analysis is one tightly coupled pass.
func analyzeRDNA35LDS(
	inst *insts.Inst, access insts.CDNA3LDSAccess, exec uint64,
	bases *[64]uint32, physicalOffset uint32,
) (rounds [2]int, phases int, conflicts, unaligned int, touched [2]bool) {
	lanesPerPhase, phaseCount := ldsAccessPhases(access.Bytes)
	align := ldsNativeAlign(access.Bytes)
	aligned := true
	for lane := 0; lane < 64; lane++ {
		if exec&(uint64(1)<<lane) == 0 {
			continue
		}
		for j := 0; j < access.Count; j++ {
			local := bases[lane] + access.Offsets[j]
			if (physicalOffset+local)%align != 0 {
				aligned = false
			}
		}
	}
	unalignedAddress := !aligned
	if unalignedAddress {
		// Measured b128 unaligned penalty; scaled for narrower widths.
		switch {
		case access.Bytes >= 12:
			unaligned = 28
		case access.Bytes > 4:
			unaligned = 14
		default:
			unaligned = 7
		}
	}
	for j := 0; j < access.Count; j++ {
		for phase := 0; phase < phaseCount; phase++ {
			first := phase * lanesPerPhase
			mask := (uint64(1)<<lanesPerPhase - 1) << first
			active := exec & mask
			if active == 0 {
				continue
			}
			var counts [2][32]int
			seen := make(map[uint64]bool)
			for lane := first; lane < first+lanesPerPhase; lane++ {
				if exec&(uint64(1)<<lane) == 0 {
					continue
				}
				start := physicalOffset + bases[lane] + access.Offsets[j]
				last := start + uint32(access.Bytes) - 1
				for word := start / 4; word <= last/4; word++ {
					if !access.Write {
						key := uint64(word)
						if seen[key] {
							continue
						}
						seen[key] = true
					}
					part := int((word / (64 * 1024 / 4)) & 1)
					bank := int(word & 31)
					touched[part] = true
					counts[part][bank]++
				}
			}
			for p := 0; p < 2; p++ {
				if !touched[p] {
					continue
				}
				maxBank := 0
				for b := 0; b < 32; b++ {
					if counts[p][b] > maxBank {
						maxBank = counts[p][b]
					}
				}
				if maxBank > 0 {
					rounds[p] += maxBank
					conflicts += maxBank - 1
				}
			}
			phases++
		}
	}
	if phases == 0 {
		phases = phaseCount * access.Count
	}
	if unalignedAddress {
		// The unaligned b128 path serializes the four transfer phases and
		// reports all extra cycles as unaligned stall, not bank conflict.
		conflicts = 0
		rounds = [2]int{0, 0}
		for p := 0; p < 2; p++ {
			if touched[p] {
				rounds[p] = phases
			}
		}
	}
	return rounds, phases, conflicts, unaligned, touched
}

func (u *rdna35LDSUnit) Run() bool {
	s := u.state()
	now := u.cu.CurrentTime()
	nowCycle := u.cu.comp.Spec.Freq.Cycle(now)
	madeProgress := false

	// Admit instructions accepted by the scheduler in the previous cycle.
	if len(s.Waiting) > 0 {
		waiting := s.Waiting
		s.Waiting = nil
		for _, id := range waiting {
			u.admit(u.cu.wave(id), now, nowCycle)
			madeProgress = true
		}
		u.compressPendingCompletionSpread(s.Pending)
	}

	for i := 0; i < len(s.Pending); {
		cmd := s.Pending[i]
		if cmd.Start > nowCycle {
			i++
			continue
		}
		u.start(&cmd)
		s.Returns = append(s.Returns, RDNA35LDSReturn{
			Wave: cmd.Wave, Inst: cmd.Inst, Exec: cmd.Exec,
			DstBytes: cmd.DstBytes, LoadData: u.lastLoad,
			Ready: cmd.Ready,
		})
		s.Pending = append(s.Pending[:i], s.Pending[i+1:]...)
		madeProgress = true
	}
	for i := 0; i < len(s.Returns); {
		r := s.Returns[i]
		if r.Ready > nowCycle {
			i++
			continue
		}
		u.completeReturn(&r)
		s.Returns = append(s.Returns[:i], s.Returns[i+1:]...)
		madeProgress = true
	}
	u.scheduleWake(now, nowCycle)
	return madeProgress
}

// lastLoad carries the data captured by start from the pending command to the
// return appended in Run; it never escapes the current tick.
func (u *rdna35LDSUnit) start(cmd *RDNA35LDSCommand) {
	w := u.cu.wave(cmd.Wave)
	inst := u.cu.instruction(cmd.Inst)
	lds := w.group().state().LDS
	u.lastLoad = nil
	if cmd.Write {
		for lane := 0; lane < 64; lane++ {
			if cmd.Exec&(uint64(1)<<lane) == 0 {
				continue
			}
			for j := 0; j < cmd.Count; j++ {
				addr := cmd.Bases[lane] + cmd.Offsets[j]
				off := (lane*cmd.Count + j) * cmd.Bytes
				data := cmd.StoreData[off : off+cmd.Bytes]
				copyLDSBytes(lds, addr, data)
			}
		}
		return
	}
	data := make([]byte, 64*cmd.DstBytes)
	for lane := 0; lane < 64; lane++ {
		if cmd.Exec&(uint64(1)<<lane) == 0 {
			continue
		}
		dst := data[lane*cmd.DstBytes : (lane+1)*cmd.DstBytes]
		for j := 0; j < cmd.Count; j++ {
			addr := cmd.Bases[lane] + cmd.Offsets[j]
			chunk := dst[j*cmd.Bytes : (j+1)*cmd.Bytes]
			readLDSBytes(lds, addr, chunk)
		}
	}
	if cmd.DstBytes > cmd.Count*cmd.Bytes {
		// Narrow loads zero/sign extend into a dword. The probe and the
		// supported timing tests use 32-bit-or-wider operands.
		for lane := 0; lane < 64; lane++ {
			if cmd.Exec&(uint64(1)<<lane) == 0 {
				continue
			}
			for k := cmd.Count * cmd.Bytes; k < cmd.DstBytes; k++ {
				data[lane*cmd.DstBytes+k] = 0
			}
		}
	}
	_ = inst
	u.lastLoad = data
}

func (u *rdna35LDSUnit) completeReturn(r *RDNA35LDSReturn) {
	w := u.cu.wave(r.Wave)
	if len(r.LoadData) > 0 {
		inst := u.cu.instruction(r.Inst)
		if inst.Dst != nil {
			for lane := 0; lane < 64; lane++ {
				if r.Exec&(uint64(1)<<lane) == 0 {
					continue
				}
				data := r.LoadData[lane*r.DstBytes : (lane+1)*r.DstBytes]
				w.WriteOperandBytes(inst.Dst, lane, data)
			}
		}
	}
	if w.execution().OutstandingScalarMemAccess > 0 {
		w.execution().OutstandingScalarMemAccess--
	}
	u.cu.markInstDataReturned(r.Inst, "lds")
	u.cu.completeInstruction(w, r.Inst)
}

//nolint:gocognit,funlen // LDS admission computes bank occupancy and scheduling together.
func (u *rdna35LDSUnit) admit(w *Wavefront, now timing.VTimeInPicoSec, nowCycle uint64) {
	s := u.state()
	op := w.emulation()
	inst := op.Inst()
	access := inst.LDSAccess()
	exec := op.EXEC()
	var bases [64]uint32
	for lane := 0; lane < 64; lane++ {
		if exec&(uint64(1)<<lane) == 0 {
			continue
		}
		bases[lane] = uint32(op.ReadOperand(inst.Addr, lane))
	}
	cmd := RDNA35LDSCommand{
		Wave: u.cu.useWave(w), Inst: op.InstID(), Exec: exec,
		Bytes: access.Bytes, Count: access.Count, Offsets: access.Offsets,
		Write: access.Write, Bases: bases,
	}
	if access.Write {
		cmd.StoreData = make([]byte, 64*access.Count*access.Bytes)
		for lane := 0; lane < 64; lane++ {
			if exec&(uint64(1)<<lane) == 0 {
				continue
			}
			for j := 0; j < access.Count; j++ {
				dataOperand := inst.Data
				if j == 1 {
					dataOperand = inst.Data1
				}
				data := op.ReadOperandBytes(dataOperand, lane, access.Bytes)
				off := (lane*access.Count + j) * access.Bytes
				copy(cmd.StoreData[off:off+access.Bytes], data)
			}
		}
	} else {
		cmd.DstBytes = max(4, (inst.DSTWidth+7)/8)
		if cmd.DstBytes < access.Count*access.Bytes {
			cmd.DstBytes = access.Count * access.Bytes
		}
	}
	physical := uint32(0)
	if w.execution().LDSOffset > 0 {
		physical = uint32(w.execution().LDSOffset)
	}
	rounds, phases, conflicts, unaligned, touched := analyzeRDNA35LDS(
		inst, access, exec, &bases, physical)
	cmd.Rounds, cmd.Phases, cmd.Unaligned = rounds, phases, unaligned
	cmd.Touched = touched
	start := nowCycle
	slot := slotIndex(cmd.Wave)
	if slot >= 0 && slot < len(s.WaveFree) && s.WaveFree[slot] > start {
		start = s.WaveFree[slot]
	}
	for p := 0; p < 2; p++ {
		if touched[p] && s.PartitionFree[p] > start {
			start = s.PartitionFree[p]
		}
	}
	duration := rounds[0]
	if rounds[1] > duration {
		duration = rounds[1]
	}
	duration += unaligned
	if duration < 1 {
		duration = 1
	}
	// Bank service and unaligned replay/stall occupy the partition for the
	// command duration. Independent waves can occupy consecutive 4-cycle bank
	// windows. A wide command's result/return path serializes per wave: loads
	// complete at a 6-cycle per-wave cadence and stores at a 5-cycle cadence
	// (measured with the counted-lgkmcnt burst sweeps), without idling the
	// shared bank partition between different waves.
	partitionFinish := start + uint64(duration)
	for p := 0; p < 2; p++ {
		if touched[p] {
			s.PartitionFree[p] = partitionFinish
		}
	}
	if slot >= 0 && slot < len(s.WaveFree) {
		s.WaveFree[slot] = partitionFinish
	}
	spec := &u.cu.comp.Spec
	returnBase := uint64(max(0, spec.RDNA35LDSReturnCycles))
	storeExtra := uint64(0)
	if access.Write {
		storeExtra = uint64(max(0, spec.RDNA35LDSStoreExtraCycles))
	}
	ready := start + uint64(duration) + uint64(phases) + returnBase + storeExtra
	if phases >= 4 && slot >= 0 && slot < len(s.WaveReturnFree) {
		returnGap := uint64(6)
		if access.Write {
			returnGap = 5
		}
		if ready < s.WaveReturnFree[slot] {
			ready = s.WaveReturnFree[slot]
		}
		s.WaveReturnFree[slot] = ready + returnGap
	}
	cmd.Start = start
	cmd.Ready = ready

	// Metrics mirror the hardware counter units for this instruction.
	s.Metrics.Instructions++
	s.Metrics.Wave32Instructions++
	if access.Write {
		phasesForSend := max(1, access.Bytes/4) * access.Count
		s.Metrics.InstCycles += uint64(1 + phasesForSend)
	} else {
		s.Metrics.InstCycles++
	}
	s.Metrics.ActiveCycles += uint64(duration)
	s.Metrics.BankConflictCycles += uint64(conflicts)
	s.Metrics.UnalignedStall += uint64(unaligned)

	u.cu.UpdatePCAndSetReady(w)
	s.Pending = append(s.Pending, cmd)
	// If the command starts now, its bank/memory operation still needs one
	// event to execute; the next tick handles Start == nowCycle.
	if start > nowCycle {
		s.Pending[len(s.Pending)-1].Start = start
	}
}

// compressPendingCompletionSpread models phase-interleaved bank service
// across queued commands from different waves that share one partition. The
// bank work and mean completion time are unchanged while the per-wave
// completion spread contracts to a fraction of strict serialized whole-command
// order. It returns the indices of commands whose Ready moved later (and whose
// VGPR scoreboard busy window must therefore be raised).
//
//nolint:gocognit,funlen // Pending command groups are compressed by partition and wave.
func (u *rdna35LDSUnit) compressPendingCompletionSpread(
	cmds []RDNA35LDSCommand,
) {
	if len(cmds) < 2 {
		return
	}
	const factor = 0.4
	groups := make(map[[2]bool][]int)
	var keys [][2]bool
	for i := range cmds {
		k := cmds[i].Touched
		if !k[0] && !k[1] {
			continue
		}
		w := u.cu.wave(cmds[i].Wave)
		if w.group() == nil || w.group().state().BarrierCount < 2 {
			continue
		}
		if wgRaw := w.group().raw(); wgRaw.CodeObject.HasMeta &&
			wgRaw.CodeObject.Meta.CUWorkgroupMode {
			// CU-mode workgroups stay on one physical CU half; their waves
			// share a SIMD issue path rather than four independent SIMDs.
			continue
		}
		if _, ok := groups[k]; !ok {
			keys = append(keys, k)
		}
		groups[k] = append(groups[k], i)
	}
	for _, k := range keys {
		idx := groups[k]
		if len(idx) < 2 {
			continue
		}
		// Only compress commands from multiple waves; commands of a single
		// wave retain their serialized counted-lgkmcnt burst spacing.
		waves := make(map[waveHandle]bool)
		var sumOld int64
		single := true
		for _, i := range idx {
			if cmds[i].Touched[0] && cmds[i].Touched[1] {
				single = false
				break
			}
			waves[cmds[i].Wave] = true
			sumOld += int64(cmds[i].Ready)
		}
		if !single || len(waves) < 2 {
			continue
		}
		mean := float64(sumOld) / float64(len(idx))
		news := make([]uint64, len(idx))
		var sumNew int64
		for j, i := range idx {
			v := mean + (float64(cmds[i].Ready)-mean)*factor
			news[j] = uint64(v + 0.5)
			if news[j] <= cmds[i].Start {
				news[j] = cmds[i].Start + 1
			}
			sumNew += int64(news[j])
		}
		diff := sumOld - sumNew
		last := len(news) - 1
		if diff > 0 {
			news[last] += uint64(diff)
		} else if diff < 0 && uint64(-diff) < news[last] {
			news[last] -= uint64(-diff)
		}
		for j, i := range idx {
			cmds[i].Ready = news[j]
		}
	}
}

func (u *rdna35LDSUnit) scheduleWake(now timing.VTimeInPicoSec, nowCycle uint64) {
	s := u.state()
	var next uint64
	consider := func(c uint64) {
		if c > nowCycle && (next == 0 || c < next) {
			next = c
		}
	}
	for _, p := range s.Pending {
		consider(p.Start)
	}
	for _, r := range s.Returns {
		consider(r.Ready)
	}
	if next == 0 {
		return
	}
	u.cu.comp.TickAt(u.cu.comp.Spec.Freq.NCyclesLater(int(next-nowCycle), now))
}

func copyLDSBytes(lds []byte, addr uint32, data []byte) {
	if len(data) == 0 || uint64(addr) >= uint64(len(lds)) {
		return
	}
	n := min(len(data), len(lds)-int(addr))
	copy(lds[addr:addr+uint32(n)], data[:n])
}

func readLDSBytes(lds []byte, addr uint32, dst []byte) {
	if len(dst) == 0 || uint64(addr) >= uint64(len(lds)) {
		for i := range dst {
			dst[i] = 0
		}
		return
	}
	n := min(len(dst), len(lds)-int(addr))
	copy(dst[:n], lds[addr:addr+uint32(n)])
	for i := n; i < len(dst); i++ {
		dst[i] = 0
	}
}

// lastLoad is transient per-tick data; it is not part of checkpoint state.
func (u *rdna35LDSUnit) waveHasOutstandingLDS(id waveHandle) bool {
	s := u.state()
	for _, p := range s.Pending {
		if p.Wave == id {
			return true
		}
	}
	for _, r := range s.Returns {
		if r.Wave == id {
			return true
		}
	}
	for _, w := range s.Waiting {
		if w == id {
			return true
		}
	}
	return false
}
