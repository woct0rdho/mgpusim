package cu

import (
	"encoding/binary"
	"math/bits"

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

const maxRDNA35LDSPhases = 8

// Fixed RDNA 3.5 LDS two-level, two-CU queue capacities and pipeline stages
// measured from single-SIMD, 4-SIMD, and CU-mode ATT captures (no dynamic
// resizing by active wave or SIMD count):
//   - rdna35LDSLoadFrontDepth (8): per-SIMD front-end load command FIFO depth.
//   - rdna35LDSLoadCUBankPhaseDepth (72): per-CU bank-read phase queue
//     (18 b128 loads per CU; 4x8 front + 2x18 bank = 68 loads WGP-wide).
//   - rdna35LDSLoadCUBankCmdDepth (22): per-CU bank-read command entry limit.
//   - rdna35LDSLoadFrontPipeCycles (10): front-end issue-to-bank pipeline
//     latency before bank service (remaining post-bank return tail = 18 cy).
//   - rdna35LDSLoadCUBurstLen (2): per-CU round-robin load admission burst
//     length across sibling SIMDs (SIMD 0/2 on CU 0, SIMD 1/3 on CU 1).
//   - rdna35LDSLoadWave64ReleaseUnit (8): Wave64-granularity bank-dequeue
//     credit return unit (8 phases = 2 Wave32 b128 loads).
//   - rdna35LDSLoadCreditReturnCycles (11): transport cycles after phase-0 bank
//     dequeue before a Wave64 credit returns to the CU front-end.
//   - rdna35LDSStoreSendDepth (9): per-SIMD front-end store-data send FIFO depth
//     (queued + active on the CU send bus).
//   - rdna35LDSStoreCreditDepth (10): per-SIMD store-send credit window
//     (burst_st_n12/n16_b32 issue #1..#10 back-to-back, #11 at dt=15).
//   - rdna35LDSStoreSendHoldCycles (9): transport cycles after send completion
//     before a send-buffer credit releases (burst_st_n12_b32: 1 + 5 + 9 = 15).
//   - rdna35LDSStoreFrontPipeCycles (16): store front-end pipeline latency from
//     send completion to bank write service.
//   - rdna35LDSStorePerSIMDDepth (14): per-SIMD total in-flight store limit
//     across send + bank queue (conf_st_n16_b32 stalls #15/#16 at 38/54).
//   - rdna35LDSStoreCUBankPhaseDepth (20): per-CU bank-write phase queue
//     (5 b128 stores per CU).
const (
	rdna35LDSLoadFrontDepth         = 8
	rdna35LDSLoadCUBankPhaseDepth   = 72
	rdna35LDSLoadCUBankCmdDepth     = 22
	rdna35LDSLoadFrontPipeCycles    = 10
	rdna35LDSLoadCUBurstLen         = 2
	rdna35LDSLoadWave64ReleaseUnit  = 8
	rdna35LDSLoadCreditReturnCycles = 11
	rdna35LDSStoreSendDepth         = 9
	rdna35LDSStoreCreditDepth       = 10
	rdna35LDSStoreSendHoldCycles    = 9
	rdna35LDSStoreFrontPipeCycles   = 16
	rdna35LDSStorePerSIMDDepth      = 14
	rdna35LDSStoreCUBankPhaseDepth  = 20
)

// RDNA35LDSAnalysis is the hardware bank/phase breakdown of one DS command.
type RDNA35LDSAnalysis struct {
	Rounds       [2]int
	Phases       int
	Conflicts    int
	Unaligned    int
	Touched      [2]bool
	PhaseCount   [2]int
	PhaseRounds  [2][maxRDNA35LDSPhases]int
	ActiveCycles int
}

// RDNA35LDSWaiting is a DS instruction accepted at issue, awaiting admission.
type RDNA35LDSWaiting struct {
	Wave       waveHandle
	IssueCycle uint64
	Slots      int
	ClauseCont bool
}

// RDNA35LDSStoreSend is one store command in the per-SIMD front-end
// store-data send buffer, waiting for its serialized write-data send.
type RDNA35LDSStoreSend struct {
	Command    RDNA35LDSCommand
	SendCycles uint64
	ClauseCont bool
}

// RDNA35LDSCommand is one in-flight DS instruction.
type RDNA35LDSCommand struct {
	Wave        waveHandle
	Inst        uint64
	IssueCycle  uint64
	Exec        uint64
	Bytes       int
	Count       int
	Offsets     [2]uint32
	Write       bool
	ClauseCont  bool
	DstBytes    int
	Bases       [64]uint32
	StoreData   []byte
	LoadKind    insts.DSLDSLoadKind
	HasLoadKind bool
	LoadOld     []byte
	SubDword    bool

	Phases      int
	Unaligned   int
	Active      int
	Rounds      [2]int
	Touched     [2]bool
	PhaseCount  [2]int
	PhaseRounds [2][maxRDNA35LDSPhases]int
	NextPhase   [2]int
	LastEnd     uint64
	HeadCycle   uint64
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

// RDNA35LDSTask is one ordered phase task in a bank-partition port queue.
type RDNA35LDSTask struct {
	Slot       int
	SIMD       int
	Inst       uint64
	Rounds     int
	ReadyAt    uint64
	FirstPhase bool
	Started    bool
	CmdPhases  int
}

// RDNA35LDSCreditRelease is a pending Wave64-granularity CU bank-queue credit
// returning to the front-end after bank dequeue.
type RDNA35LDSCreditRelease struct {
	Cycle  uint64
	Phases int
}

// RDNA35LDSPortState tracks one bank-partition port (read or write) with two
// per-CU input queues (CU 0 = {SIMD 0, 2}, CU 1 = {SIMD 1, 3}) alternating
// bank rounds 1:1 across CUs on contention while preserving intra-CU order.
type RDNA35LDSPortState struct {
	Active    bool
	LastRound bool
	Slot      int
	SIMD      int
	Inst      uint64
	EndCycle  uint64
	NextCU    int
	CUQueue   [2][]RDNA35LDSTask
}

// RDNA35LDSState is the plain, checkpoint-serializable state of the RDNA 3.5
// LDS unit. LoadSends and StoreSends model the per-SIMD front-end buffers;
// CUStoreActive/CUStoreEnd model the two per-CU (SIMD 0/2 and SIMD 1/3)
// serialized store-data send buses; Ports[2][2] schedules transfer phases on
// the two 64 KiB bank partitions (read/write) from per-CU input queues;
// CUReturnFree models each CU's shared LDS-to-VGPR load return bus.
type RDNA35LDSState struct {
	Waiting            []RDNA35LDSWaiting
	WaveCommands       [][]RDNA35LDSCommand
	LoadSends          [][]RDNA35LDSCommand
	LoadRelease        [][]uint64
	CULoadNext         [2]int
	CULoadBurst        [2]int
	CULoadArbNext      int
	CULoadBusEnd       [2]uint64
	CULoadUsedPhases   [2][2]int
	CULoadDonePhases   [2][2]int
	CULoadReleases     [2][2][]RDNA35LDSCreditRelease
	StoreSends         [][]RDNA35LDSStoreSend
	StoreRelease       [][]uint64
	CUStoreActive      [2]bool
	CUStoreSIMD        [2]int
	CUStoreEnd         [2]uint64
	CUStoreCmd         [2]RDNA35LDSStoreSend
	CUStoreNext        [2]int
	CUStoreArbNext     int
	Ports              [2][2]RDNA35LDSPortState
	Returns            []RDNA35LDSReturn
	WaveReturnFree     []uint64
	CUReturnFree       [2]uint64
	CULoadReturnEnd    [2]uint64
	CUReturnPairPhases [2]int
	Metrics            RDNA35LDSMetrics
}

type rdna35LDSUnit struct {
	cu *ComputeUnit
}

func (u *rdna35LDSUnit) state() *RDNA35LDSState {
	s := &u.cu.comp.State.RDNA35LDS
	n := len(u.cu.comp.State.Waves)
	if len(s.WaveCommands) < n {
		old := len(s.WaveCommands)
		s.WaveCommands = append(s.WaveCommands, make([][]RDNA35LDSCommand, n-old)...)
	}
	for len(s.WaveReturnFree) < n {
		s.WaveReturnFree = append(s.WaveReturnFree, 0)
	}
	sims := max(1, u.cu.comp.Spec.SIMDCount)
	for len(s.LoadSends) < sims {
		s.LoadSends = append(s.LoadSends, nil)
		s.LoadRelease = append(s.LoadRelease, nil)
	}
	for len(s.LoadRelease) < len(s.LoadSends) {
		s.LoadRelease = append(s.LoadRelease, nil)
	}
	for len(s.StoreSends) < sims {
		s.StoreSends = append(s.StoreSends, nil)
		s.StoreRelease = append(s.StoreRelease, nil)
	}
	return s
}

func (u *rdna35LDSUnit) simdOf(wave waveHandle) int {
	return u.cu.wave(wave).execution().SIMDID
}

// loadFrontCount returns the number of load credits currently occupied in
// simd's front-end command buffer (queued + in-flight front-end pipeline).
func (u *rdna35LDSUnit) loadFrontCount(simd int, nowCycle uint64) int {
	s := u.state()
	count := 0
	if simd >= 0 && simd < len(s.LoadSends) {
		count += len(s.LoadSends[simd])
	}
	if simd >= 0 && simd < len(s.LoadRelease) {
		for _, rel := range s.LoadRelease[simd] {
			if rel > nowCycle {
				count++
			}
		}
	}
	for _, item := range s.Waiting {
		if u.simdOf(item.Wave) == simd && item.Slots != 2 {
			count++
		}
	}
	return count
}

func (u *rdna35LDSUnit) storeQueuedCount(simd int) int {
	s := u.state()
	count := len(s.StoreSends[simd])
	if cu := simd % 2; s.CUStoreActive[cu] && s.CUStoreSIMD[cu] == simd {
		count++
	}
	for _, item := range s.Waiting {
		if u.simdOf(item.Wave) == simd && item.Slots == 2 {
			count++
		}
	}
	return count
}

func (u *rdna35LDSUnit) storeCreditCount(simd int, nowCycle uint64) int {
	s := u.state()
	count := u.storeQueuedCount(simd)
	for _, rel := range s.StoreRelease[simd] {
		if rel > nowCycle {
			count++
		}
	}
	return count
}

func (u *rdna35LDSUnit) storeInFlightSIMD(simd int) int {
	s := u.state()
	count := len(s.StoreSends[simd])
	for cu := 0; cu < 2; cu++ {
		if s.CUStoreActive[cu] && s.CUStoreSIMD[cu] == simd {
			count++
		}
	}
	for slot := range s.WaveCommands {
		if slot >= len(u.cu.comp.State.Waves) ||
			u.cu.comp.State.Waves[slot].Execution.SIMDID != simd {
			continue
		}
		for i := range s.WaveCommands[slot] {
			if s.WaveCommands[slot][i].Write {
				count++
			}
		}
	}
	for _, item := range s.Waiting {
		if u.simdOf(item.Wave) == simd && item.Slots == 2 {
			count++
		}
	}
	return count
}

// CanAcceptWaveFor reports whether the fixed front-end and per-CU LDS
// queues can accept this instruction at the current cycle.
func (u *rdna35LDSUnit) CanAcceptWaveFor(wf *Wavefront) bool {
	return u.CanAcceptWaveAt(wf, u.cu.comp.Spec.Freq.Cycle(u.cu.CurrentTime()))
}

// CanAcceptWaveAt reports whether the fixed LDS queues can accept this
// instruction at the given cycle without mutating queue state.
func (u *rdna35LDSUnit) CanAcceptWaveAt(wf *Wavefront, cycle uint64) bool {
	simd := wf.execution().SIMDID
	storing := false
	if next := wf.NextInst(); next != nil && next.ExeUnit == insts.ExeUnitLDS {
		storing = next.LDSAccess().Write
	}
	if storing {
		if u.storeQueuedCount(simd) >= rdna35LDSStoreSendDepth {
			return false
		}
		if u.storeCreditCount(simd, cycle) >= rdna35LDSStoreCreditDepth {
			return false
		}
		return u.storeInFlightSIMD(simd) < rdna35LDSStorePerSIMDDepth
	}
	return u.loadFrontCount(simd, cycle) < rdna35LDSLoadFrontDepth
}

func (u *rdna35LDSUnit) CanAcceptWave() bool { return true }

func (u *rdna35LDSUnit) AcceptWave(w *Wavefront) {
	s := u.state()
	slots := 1
	if inst := w.Inst(); inst != nil {
		if access := inst.LDSAccess(); access.Write {
			slots = 2
		}
	}
	nowCycle := u.cu.comp.Spec.Freq.Cycle(u.cu.CurrentTime())
	s.Waiting = append(s.Waiting, RDNA35LDSWaiting{
		Wave:       u.cu.useWave(w),
		IssueCycle: nowCycle,
		Slots:      slots,
		ClauseCont: w.execution().ActiveClauseLength > 0,
	})
	// LGKMcnt is incremented when the DS instruction issues, before the LDS
	// unit admits and services it.
	w.execution().OutstandingScalarMemAccess++
}

func (u *rdna35LDSUnit) IsIdle() bool {
	s := u.state()
	if len(s.Waiting) > 0 || len(s.Returns) > 0 {
		return false
	}
	for simd := range s.LoadSends {
		if len(s.LoadSends[simd]) > 0 {
			return false
		}
	}
	for simd := range s.StoreSends {
		if len(s.StoreSends[simd]) > 0 {
			return false
		}
	}
	for cu := 0; cu < 2; cu++ {
		if s.CUStoreActive[cu] {
			return false
		}
	}
	for p := 0; p < 2; p++ {
		for d := 0; d < 2; d++ {
			port := &s.Ports[p][d]
			if port.Active || len(port.CUQueue[0]) > 0 || len(port.CUQueue[1]) > 0 {
				return false
			}
		}
	}
	return true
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

// ldsPhaseMask returns the lane bitmask serviced together in one Wave32 LDS
// transfer phase. Silicon pairwise EXEC={0,k} probing on gfx1151 proves that
// wide loads (ds_load_b96/b128) pair low-half quad p with high-half quad
// (p^1)+4 ({0..3,20..23}, {4..7,16..19}, {8..11,28..31}, {12..15,24..27}) so
// both linear lane*16 layouts and half-wave 16x16 C-shuffle tiles stay
// conflict-free across the 32 banks. Wide stores (ds_store_b96/b128), b64
// loads/stores, and 2addr_b64 use contiguous lane phases.
func ldsPhaseMask(write bool, bytes, lanesPerPhase, phase int) uint64 {
	if !write && bytes > 8 && lanesPerPhase == 8 && phase >= 0 && phase < 4 {
		lo := uint64(0xf) << (4 * phase)
		hi := uint64(0xf) << (16 + 4*(phase^1))
		return lo | hi
	}
	first := phase * lanesPerPhase
	return (uint64(1)<<lanesPerPhase - 1) << first
}

func ldsNativeAlign(bytes int) uint32 {
	switch {
	case bytes >= 12:
		return 16
	case bytes > 4:
		return 8
	case bytes > 2:
		return 4
	case bytes > 1:
		return 2
	default:
		return 1
	}
}

// analyzeRDNA35LDS computes the hardware bank/phase breakdown for one indexed
// LDS instruction. Wide accesses split into 8-lane (b96/b128), 16-lane (b64),
// or 32-lane (b32/b16/b8) transfer phases. Within a phase, repeated accesses to
// the same 32-bit bank word coalesce to one bank service for both loads
// (broadcast) and stores (sub-dword/same-word coalescing, proven on gfx1151 by
// ds_store_b16 at 2*lane and ds_store_b32 at (lane/2)*4 both measuring 55 cy,
// SQC_LDS_IDX_ACTIVE=1, SQC_LDS_BANK_CONFLICT=0). Native-width misalignment
// serializes all 32 lanes (32 active cycles, 1 lane/cycle) and collapses bank
// conflicts into that serialized path.
//
//nolint:gocognit,gocyclo,funlen // Bank/phase/conflict analysis is one tightly coupled pass.
func analyzeRDNA35LDS(
	inst *insts.Inst, access insts.CDNA3LDSAccess, exec uint64,
	bases *[64]uint32, physicalOffset uint32,
) RDNA35LDSAnalysis {
	var a RDNA35LDSAnalysis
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
	if !aligned {
		activeLanes := 0
		for lane := 0; lane < 64; lane++ {
			if exec&(uint64(1)<<lane) != 0 {
				activeLanes++
			}
		}
		// The serialized unaligned path transfers one lane per cycle across
		// every access element, independent of access width.
		a.ActiveCycles = activeLanes * access.Count
		if a.ActiveCycles == 0 {
			a.ActiveCycles = 32 * access.Count
		}
		for j := 0; j < access.Count; j++ {
			for phase := 0; phase < phaseCount; phase++ {
				mask := ldsPhaseMask(access.Write, access.Bytes, lanesPerPhase, phase)
				active := exec & mask
				if active == 0 {
					continue
				}
				a.Phases++
				for m := active; m != 0; m &= m - 1 {
					lane := bits.TrailingZeros64(m)
					start := physicalOffset + bases[lane] + access.Offsets[j]
					last := start + uint32(access.Bytes) - 1
					for word := start / 4; word <= last/4; word++ {
						part := int((word / (64 * 1024 / 4)) & 1)
						a.Touched[part] = true
					}
				}
			}
		}
		if a.Phases == 0 {
			a.Phases = phaseCount * access.Count
		}
		if a.ActiveCycles > a.Phases {
			a.Unaligned = a.ActiveCycles - a.Phases
		}
		for p := 0; p < 2; p++ {
			if !a.Touched[p] {
				continue
			}
			a.Rounds[p] = a.ActiveCycles
			a.PhaseCount[p] = 1
			a.PhaseRounds[p][0] = a.ActiveCycles
		}
		return a
	}

	for j := 0; j < access.Count; j++ {
		for phase := 0; phase < phaseCount; phase++ {
			mask := ldsPhaseMask(access.Write, access.Bytes, lanesPerPhase, phase)
			active := exec & mask
			if active == 0 {
				// The hardware phase pipeline still retires every
				// width-determined transfer phase even when EXEC masks
				// all lanes of this phase; only inactive phases carry no
				// bank data. Charge one phase round in the current
				// partition so partial-wave latency matches the full-wave
				// b128/b64 measurements (rw2 active-lane probe).
				part := int((physicalOffset / 4) / (64 * 1024 / 4) & 1)
				a.Phases++
				a.Touched[part] = true
				a.Rounds[part]++
				if a.PhaseCount[part] < maxRDNA35LDSPhases {
					a.PhaseRounds[part][a.PhaseCount[part]] = 1
					a.PhaseCount[part]++
				}
				continue
			}
			var counts [2][32]int
			seen := make(map[uint64]bool)
			for m := active; m != 0; m &= m - 1 {
				lane := bits.TrailingZeros64(m)
				start := physicalOffset + bases[lane] + access.Offsets[j]
				last := start + uint32(access.Bytes) - 1
				for word := start / 4; word <= last/4; word++ {
					key := uint64(word)
					if seen[key] {
						continue
					}
					seen[key] = true
					part := int((word / (64 * 1024 / 4)) & 1)
					bank := int(word & 31)
					counts[part][bank]++
				}
			}
			a.Phases++
			for p := 0; p < 2; p++ {
				maxBank := 0
				for b := 0; b < 32; b++ {
					if counts[p][b] > maxBank {
						maxBank = counts[p][b]
					}
				}
				if maxBank == 0 {
					continue
				}
				a.Touched[p] = true
				a.Rounds[p] += maxBank
				a.Conflicts += maxBank - 1
				if a.PhaseCount[p] < maxRDNA35LDSPhases {
					a.PhaseRounds[p][a.PhaseCount[p]] = maxBank
					a.PhaseCount[p]++
				}
			}
		}
	}
	if a.Phases == 0 {
		a.Phases = phaseCount * access.Count
	}
	if a.Rounds[0] > a.Rounds[1] {
		a.ActiveCycles = a.Rounds[0]
	} else {
		a.ActiveCycles = a.Rounds[1]
	}
	return a
}

func (u *rdna35LDSUnit) Run() bool {
	now := u.cu.CurrentTime()
	nowCycle := u.cu.comp.Spec.Freq.Cycle(now)
	madeProgress := u.admitWaiting(nowCycle)
	madeProgress = u.runStoreSends(nowCycle) || madeProgress
	madeProgress = u.completeBankRounds(nowCycle) || madeProgress
	madeProgress = u.runLoadAdmits(nowCycle) || madeProgress
	madeProgress = u.startBankRounds(nowCycle) || madeProgress
	madeProgress = u.retireReturns(nowCycle) || madeProgress
	u.scheduleWake(now, nowCycle)
	return madeProgress
}

func (u *rdna35LDSUnit) admitWaiting(nowCycle uint64) bool {
	s := u.state()
	if len(s.Waiting) == 0 {
		return false
	}
	waiting := s.Waiting
	s.Waiting = nil
	for _, item := range waiting {
		u.admit(u.cu.wave(item.Wave), item.IssueCycle, nowCycle, item.ClauseCont)
	}
	return true
}

func (u *rdna35LDSUnit) completeBankRounds(nowCycle uint64) bool {
	s := u.state()
	madeProgress := false
	for p := 0; p < 2; p++ {
		for d := 0; d < 2; d++ {
			port := &s.Ports[p][d]
			if !port.Active || nowCycle < port.EndCycle {
				continue
			}
			u.finishBankRound(p, port)
			madeProgress = true
		}
	}
	return madeProgress
}

func (u *rdna35LDSUnit) finishBankRound(p int, port *RDNA35LDSPortState) {
	s := u.state()
	slot := port.Slot
	inst := port.Inst
	doneCycle := port.EndCycle
	lastRound := port.LastRound
	port.Active = false
	port.LastRound = false
	if !lastRound || slot < 0 || slot >= len(s.WaveCommands) {
		return
	}
	q := s.WaveCommands[slot]
	for i := range q {
		if q[i].Inst != inst {
			continue
		}
		cmd := &q[i]
		if cmd.NextPhase[p] < cmd.PhaseCount[p] {
			cmd.NextPhase[p]++
		}
		if doneCycle > cmd.LastEnd {
			cmd.LastEnd = doneCycle
		}
		if cmd.NextPhase[0] >= cmd.PhaseCount[0] &&
			cmd.NextPhase[1] >= cmd.PhaseCount[1] {
			u.completeService(cmd, cmd.LastEnd)
			s.WaveCommands[slot] = append(q[:i], q[i+1:]...)
		}
		return
	}
}

// waveHasOlderOppositeInFront reports whether the same wavefront still has an
// older opposite-direction LDS command waiting to cross the CU send interface
// (before entering the bank queues). Holding younger opposite-direction ops in
// the front-end send buffer until older ops enter the bank queues ensures no
// queued bank command ever waits on a front-end buffer, preventing circular
// queue deadlocks.
func (u *rdna35LDSUnit) waveHasOlderOppositeInFront(
	slot, simd int, inst uint64, isWrite bool,
) bool {
	s := u.state()
	cu := simd % 2
	if !isWrite {
		if cu >= 0 && cu < 2 && s.CUStoreActive[cu] &&
			slotIndex(s.CUStoreCmd[cu].Command.Wave) == slot &&
			s.CUStoreCmd[cu].Command.Inst < inst {
			return true
		}
		if simd >= 0 && simd < len(s.StoreSends) {
			for i := range s.StoreSends[simd] {
				cmd := &s.StoreSends[simd][i].Command
				if slotIndex(cmd.Wave) == slot && cmd.Inst < inst {
					return true
				}
			}
		}
		return false
	}
	if simd >= 0 && simd < len(s.LoadSends) {
		for i := range s.LoadSends[simd] {
			cmd := &s.LoadSends[simd][i]
			if slotIndex(cmd.Wave) == slot && cmd.Inst < inst {
				return true
			}
		}
	}
	return false
}

func (u *rdna35LDSUnit) waveHasOlderOpposite(slot, simd int, inst uint64, isWrite bool) bool {
	s := u.state()
	if slot >= 0 && slot < len(s.WaveCommands) {
		for i := range s.WaveCommands[slot] {
			cmd := &s.WaveCommands[slot][i]
			if cmd.Write != isWrite && cmd.Inst < inst {
				return true
			}
		}
	}
	return u.waveHasOlderOppositeInFront(slot, simd, inst, isWrite)
}

// firstReadyTaskIndex returns the index of the earliest bank-ready task in
// port.CUQueue[cu] that does not overtake an earlier same-wavefront task in
// the same queue or an older opposite-direction (store<->load) LDS operation
// from the same wavefront.
func (u *rdna35LDSUnit) firstReadyTaskIndex(
	port *RDNA35LDSPortState, cu, d int, nowCycle uint64,
) int {
	isWrite := d == 1
	var seenSlot uint64
	for i := range port.CUQueue[cu] {
		task := &port.CUQueue[cu][i]
		bit := uint64(1) << uint(task.Slot&63)
		if seenSlot&bit != 0 {
			continue
		}
		seenSlot |= bit
		if nowCycle < task.ReadyAt {
			continue
		}
		if u.waveHasOlderOpposite(task.Slot, task.SIMD, task.Inst, isWrite) {
			continue
		}
		return i
	}
	return -1
}

func (u *rdna35LDSUnit) startBankRounds(nowCycle uint64) bool {
	// Each 64 KiB LDS partition has one single-ported 32-bank SRAM array shared
	// between the read (d=0) and write (d=1) bank queues (proven by pipelined
	// p128/p256 ATT: 512 cy ds_load + 512 cy ds_store serialize to 1150 cy).
	// Within a wavefront, LDS preserves strict store<->load bank order
	// (verified on gfx1151 silicon: st_b128->ld_b128 = 67 cy for both same and
	// distinct addresses, +6 cy over st_b128 alone as ld waits for st's bank
	// write completion). When both queues have ready tasks, service the older
	// arrival (ReadyAt), breaking ties in favor of reads.
	s := u.state()
	madeProgress := false
	for p := 0; p < 2; p++ {
		if s.Ports[p][0].Active || s.Ports[p][1].Active {
			continue
		}
		r0, ok0 := u.portEarliestReady(&s.Ports[p][0], 0, nowCycle)
		r1, ok1 := u.portEarliestReady(&s.Ports[p][1], 1, nowCycle)
		var dir int
		switch {
		case ok0 && ok1:
			if r1 < r0 {
				dir = 1
			} else {
				dir = 0
			}
		case ok0:
			dir = 0
		case ok1:
			dir = 1
		default:
			continue
		}
		if u.startPortBankRound(p, dir, nowCycle) {
			madeProgress = true
		}
	}
	return madeProgress
}

func (u *rdna35LDSUnit) portEarliestReady(
	port *RDNA35LDSPortState, d int, nowCycle uint64,
) (uint64, bool) {
	var best uint64
	found := false
	for cu := 0; cu < 2; cu++ {
		idx := u.firstReadyTaskIndex(port, cu, d, nowCycle)
		if idx < 0 {
			continue
		}
		r := port.CUQueue[cu][idx].ReadyAt
		if !found || r < best {
			best = r
			found = true
		}
	}
	return best, found
}

func (u *rdna35LDSUnit) startPortBankRound(p, d int, nowCycle uint64) bool {
	s := u.state()
	port := &s.Ports[p][d]
	if port.Active {
		return false
	}
	idx0 := u.firstReadyTaskIndex(port, 0, d, nowCycle)
	idx1 := u.firstReadyTaskIndex(port, 1, d, nowCycle)
	ready0 := idx0 >= 0
	ready1 := idx1 >= 0
	var pickedCU, pickedIdx int
	switch {
	case ready0 && ready1:
		pickedCU = port.NextCU % 2
		port.NextCU = (pickedCU + 1) % 2
	case ready0:
		pickedCU = 0
		port.NextCU = 0
	case ready1:
		pickedCU = 1
		port.NextCU = 1
	default:
		return false
	}
	if pickedCU == 0 {
		pickedIdx = idx0
	} else {
		pickedIdx = idx1
	}
	task := &port.CUQueue[pickedCU][pickedIdx]
	if d == 0 && task.FirstPhase && !task.Started {
		task.Started = true
		u.recordCULoadDequeue(p, pickedCU, task.CmdPhases, nowCycle)
	}
	lastRound := task.Rounds <= 1
	port.Active = true
	port.LastRound = lastRound
	port.Slot = task.Slot
	port.SIMD = task.SIMD
	port.Inst = task.Inst
	port.EndCycle = nowCycle + 1
	if lastRound {
		q := port.CUQueue[pickedCU]
		port.CUQueue[pickedCU] = append(q[:pickedIdx], q[pickedIdx+1:]...)
		if d == 0 && len(port.CUQueue[pickedCU]) == 0 &&
			s.CULoadDonePhases[p][pickedCU] > 0 {
			u.flushCULoadDequeue(p, pickedCU, nowCycle)
		}
	} else {
		task.Rounds--
	}
	return true
}

func (u *rdna35LDSUnit) retireReturns(nowCycle uint64) bool {
	s := u.state()
	madeProgress := false
	for i := 0; i < len(s.Returns); {
		r := s.Returns[i]
		if r.Ready > nowCycle {
			i++
			continue
		}
		if len(r.LoadData) > 0 {
			if simd := u.cu.simdUnitOrNil(u.simdOf(r.Wave)); simd != nil {
				simd.noteVGPRPortAccess(nowCycle, true)
			}
		}
		s.Returns = append(s.Returns[:i], s.Returns[i+1:]...)
		u.completeReturn(&r)
		madeProgress = true
	}
	return madeProgress
}

//nolint:gocognit,funlen // Data movement covers all DS widths and narrow semantics.
func (u *rdna35LDSUnit) completeService(cmd *RDNA35LDSCommand, doneCycle uint64) {
	w := u.cu.wave(cmd.Wave)
	lds := w.group().state().LDS
	var loadData []byte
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
	} else {
		loadData = make([]byte, 64*cmd.DstBytes)
		for lane := 0; lane < 64; lane++ {
			if cmd.Exec&(uint64(1)<<lane) == 0 {
				continue
			}
			dst := loadData[lane*cmd.DstBytes : (lane+1)*cmd.DstBytes]
			if cmd.HasLoadKind {
				chunk := make([]byte, cmd.Bytes)
				addr := cmd.Bases[lane] + cmd.Offsets[0]
				readLDSBytes(lds, addr, chunk)
				var raw uint32
				for b := range chunk {
					raw |= uint32(chunk[b]) << (8 * b)
				}
				old := uint32(0)
				if len(cmd.LoadOld) >= (lane+1)*4 {
					old = binary.LittleEndian.Uint32(
						cmd.LoadOld[lane*4 : (lane+1)*4])
				}
				binary.LittleEndian.PutUint32(dst, cmd.LoadKind.Apply(old, raw))
				continue
			}
			for j := 0; j < cmd.Count; j++ {
				addr := cmd.Bases[lane] + cmd.Offsets[j]
				chunk := dst[j*cmd.Bytes : (j+1)*cmd.Bytes]
				readLDSBytes(lds, addr, chunk)
			}
			for k := cmd.Count * cmd.Bytes; k < cmd.DstBytes; k++ {
				dst[k] = 0
			}
		}
	}

	s := u.state()
	spec := &u.cu.comp.Spec
	returnBase := uint64(max(0, spec.RDNA35LDSReturnCycles))
	storeExtra := uint64(0)
	if cmd.Write {
		storeExtra = uint64(max(0, spec.RDNA35LDSStoreExtraCycles))
	}
	subDwordExtra := uint64(0)
	if cmd.Write && cmd.SubDword {
		subDwordExtra = ldsSubDwordStoreExtraCycles
	}
	tail := uint64(cmd.Phases) + returnBase + storeExtra + subDwordExtra
	fixedReady := cmd.IssueCycle + uint64(cmd.Active) + tail
	serviceTail := uint64(0)
	if cmd.Write {
		// Uncontended store bank completion is issue + 1 + sendCycles +
		// StoreFrontPipeCycles + Active = issue + Active + Phases + 2 +
		// StoreFrontPipeCycles, so post-bank acknowledgement tail is
		// returnBase + storeExtra - 2 - StoreFrontPipeCycles (13 cy) plus any
		// sub-dword RMW tail.
		if returnBase+storeExtra > 2+rdna35LDSStoreFrontPipeCycles {
			serviceTail = returnBase + storeExtra - 2 - rdna35LDSStoreFrontPipeCycles
		}
		serviceTail += subDwordExtra
		ready := fixedReady
		if serviceReady := doneCycle + serviceTail; serviceReady > ready {
			ready = serviceReady
		}
		slot := slotIndex(cmd.Wave)
		if slot >= 0 && slot < len(s.WaveReturnFree) {
			if ready < s.WaveReturnFree[slot] {
				ready = s.WaveReturnFree[slot]
			}
			gap := uint64(1 + max(1, cmd.Bytes/4)*cmd.Count)
			s.WaveReturnFree[slot] = ready + gap
		}
		cu := u.simdOf(cmd.Wave) % 2
		storeBusEnd := doneCycle + uint64(max(1, cmd.Phases))
		if storeBusEnd > s.CUReturnFree[cu] {
			s.CUReturnFree[cu] = storeBusEnd
		}
		s.Returns = append(s.Returns, RDNA35LDSReturn{
			Wave: cmd.Wave, Inst: cmd.Inst, Exec: cmd.Exec,
			DstBytes: cmd.DstBytes, LoadData: loadData, Ready: ready,
		})
		return
	}
	// Loads spend 1 cycle at admission + rdna35LDSLoadFrontPipeCycles (10 cy)
	// in the front-end pipeline before bank service, then traverse each CU's
	// shared Wave64-paired LDS-to-CU VGPR return bus (4 cy per b128 Wave32
	// load + 4 cy turnaround every 2nd load = 8 phases), followed by an 18-cy
	// VGPR commit tail (clean f4..f24 = 51/53/57, n4_k0..k3 = 73/69/61/57).
	simd := u.simdOf(cmd.Wave)
	cu := simd % 2
	if doneCycle > s.CUReturnFree[cu] {
		s.CUReturnPairPhases[cu] = 0
	}
	busStart := doneCycle
	if busStart < s.CUReturnFree[cu] {
		busStart = s.CUReturnFree[cu]
	}
	var gap uint64
	switch {
	case cmd.Phases >= 4:
		gap = 4
	case cmd.Phases >= 2:
		gap = 2
	default:
		gap = 1
	}
	busEnd := busStart + gap
	if cmd.Phases >= 4 {
		s.CUReturnPairPhases[cu] += cmd.Phases
		if s.CUReturnPairPhases[cu] >= rdna35LDSLoadWave64ReleaseUnit {
			s.CUReturnPairPhases[cu] -= rdna35LDSLoadWave64ReleaseUnit
			s.CUReturnFree[cu] = busEnd + 4
		} else {
			s.CUReturnFree[cu] = busEnd
		}
	} else {
		s.CUReturnFree[cu] = busEnd
	}
	returnTail := uint64(spec.RDNA35VGPRReturnTailCycles)
	if returnTail == 0 {
		returnTail = 18
	}
	ready := busEnd + returnTail
	if s.CUReturnFree[cu] > s.CULoadReturnEnd[cu] {
		s.CULoadReturnEnd[cu] = s.CUReturnFree[cu]
	}
	s.Returns = append(s.Returns, RDNA35LDSReturn{
		Wave: cmd.Wave, Inst: cmd.Inst, Exec: cmd.Exec,
		DstBytes: cmd.DstBytes, LoadData: loadData, Ready: ready,
	})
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
	now := u.cu.CurrentTime()
	nowCycle := u.cu.comp.Spec.Freq.Cycle(now)
	if vis := nowCycle + 1; vis > w.state().LDSReturnVisibleAt {
		w.state().LDSReturnVisibleAt = vis
	}
	u.cu.comp.TickAt(u.cu.comp.Spec.Freq.NCyclesLater(1, now))
	u.cu.markInstDataReturned(r.Inst, "lds")
	u.cu.completeInstruction(w, r.Inst)
}

//nolint:gocognit,funlen // Snapshot, narrow semantics, and phase-queue admission.
func (u *rdna35LDSUnit) admit(w *Wavefront, issueCycle, nowCycle uint64, clauseCont bool) {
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
		Wave: u.cu.useWave(w), Inst: op.InstID(), IssueCycle: issueCycle,
		HeadCycle: nowCycle, Exec: exec,
		Bytes: access.Bytes, Count: access.Count, Offsets: access.Offsets,
		Write: access.Write, ClauseCont: clauseCont, Bases: bases,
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
				raw := op.ReadOperandBytes(dataOperand, lane,
					max(4, access.Bytes))
				data, ok := inst.RDNA35DSStoreSource(raw)
				if !ok {
					continue
				}
				off := (lane*access.Count + j) * access.Bytes
				copy(cmd.StoreData[off:off+access.Bytes], data)
			}
		}
	} else {
		cmd.DstBytes = max(4, (inst.DSTWidth+7)/8)
		if cmd.DstBytes < access.Count*access.Bytes {
			cmd.DstBytes = access.Count * access.Bytes
		}
		if kind, ok := inst.RDNA35DSLoadKind(); ok {
			cmd.LoadKind, cmd.HasLoadKind = kind, true
			if kind.D16 {
				cmd.LoadOld = make([]byte, 64*4)
				for lane := 0; lane < 64; lane++ {
					if exec&(uint64(1)<<lane) == 0 {
						continue
					}
					old := op.ReadOperandBytes(inst.Dst, lane, 4)
					copy(cmd.LoadOld[lane*4:(lane+1)*4], old)
				}
			}
		}
	}
	physical := uint32(0)
	if w.execution().LDSOffset > 0 {
		physical = uint32(w.execution().LDSOffset)
	}
	analysis := analyzeRDNA35LDS(inst, access, exec, &bases, physical)
	cmd.Rounds, cmd.Touched = analysis.Rounds, analysis.Touched
	cmd.Phases, cmd.Unaligned, cmd.Active = analysis.Phases, analysis.Unaligned, analysis.ActiveCycles
	cmd.PhaseCount, cmd.PhaseRounds = analysis.PhaseCount, analysis.PhaseRounds
	if access.Write && analysis.Unaligned > 0 {
		// Unaligned stores that span more 32-bit bank words than their native
		// dword footprint (e.g., b16 at addr%4==3 or b32 at addr%4!=0, unlike
		// b16 at addr%4==1 which stays inside one dword) pay the extra 31-cycle
		// cross-dword RMW replay tail (gfx1151: b16@4l+1=86 cy vs b16@4l+3=118 cy).
		baseWords := uint32(max(1, access.Bytes/4))
		for lane := 0; lane < 64; lane++ {
			if exec&(uint64(1)<<lane) == 0 {
				continue
			}
			for j := 0; j < access.Count; j++ {
				start := physical + bases[lane] + access.Offsets[j]
				last := start + uint32(access.Bytes) - 1
				if last/4-start/4+1 > baseWords {
					cmd.SubDword = true
				}
			}
		}
	}

	// Metrics mirror the hardware counter units for this instruction.
	s.Metrics.Instructions++
	s.Metrics.Wave32Instructions++
	if access.Write {
		phasesForSend := max(1, access.Bytes/4) * access.Count
		s.Metrics.InstCycles += uint64(1 + phasesForSend)
	} else {
		s.Metrics.InstCycles++
	}
	s.Metrics.ActiveCycles += uint64(analysis.ActiveCycles)
	s.Metrics.BankConflictCycles += uint64(analysis.Conflicts)
	s.Metrics.UnalignedStall += uint64(analysis.Unaligned)

	u.cu.UpdatePCAndSetReady(w)
	simd := w.execution().SIMDID
	if cmd.Write {
		for len(s.StoreSends) <= simd {
			s.StoreSends = append(s.StoreSends, nil)
			s.StoreRelease = append(s.StoreRelease, nil)
		}
		sendCycles := uint64(1 + max(1, access.Bytes/4)*access.Count)
		s.StoreSends[simd] = append(s.StoreSends[simd], RDNA35LDSStoreSend{
			Command:    cmd,
			SendCycles: sendCycles,
			ClauseCont: clauseCont,
		})
		return
	}
	for len(s.LoadSends) <= simd {
		s.LoadSends = append(s.LoadSends, nil)
		s.LoadRelease = append(s.LoadRelease, nil)
	}
	s.LoadSends[simd] = append(s.LoadSends[simd], cmd)
}

func (u *rdna35LDSUnit) recordCULoadDequeue(p, cu, phases int, nowCycle uint64) {
	s := u.state()
	s.CULoadDonePhases[p][cu] += phases
	for s.CULoadDonePhases[p][cu] >= rdna35LDSLoadWave64ReleaseUnit {
		s.CULoadDonePhases[p][cu] -= rdna35LDSLoadWave64ReleaseUnit
		s.CULoadReleases[p][cu] = append(s.CULoadReleases[p][cu],
			RDNA35LDSCreditRelease{
				Cycle:  nowCycle + rdna35LDSLoadCreditReturnCycles,
				Phases: rdna35LDSLoadWave64ReleaseUnit,
			})
	}
}

func (u *rdna35LDSUnit) flushCULoadDequeue(p, cu int, nowCycle uint64) {
	s := u.state()
	rem := s.CULoadDonePhases[p][cu]
	if rem <= 0 {
		return
	}
	s.CULoadDonePhases[p][cu] = 0
	s.CULoadReleases[p][cu] = append(s.CULoadReleases[p][cu],
		RDNA35LDSCreditRelease{
			Cycle:  nowCycle + rdna35LDSLoadCreditReturnCycles,
			Phases: rem,
		})
}

func (u *rdna35LDSUnit) loadPhaseQueueHasRoom(cu int, _ int, cmd *RDNA35LDSCommand) bool {
	s := u.state()
	cmds := 0
	for slot := range s.WaveCommands {
		if slot >= len(u.cu.comp.State.Waves) ||
			u.cu.comp.State.Waves[slot].Execution.SIMDID%2 != cu {
			continue
		}
		for i := range s.WaveCommands[slot] {
			if !s.WaveCommands[slot][i].Write {
				cmds++
			}
		}
	}
	if cmds >= rdna35LDSLoadCUBankCmdDepth {
		return false
	}
	for p := 0; p < 2; p++ {
		if cmd.PhaseCount[p] == 0 {
			continue
		}
		if s.CULoadUsedPhases[p][cu]+cmd.PhaseCount[p] > rdna35LDSLoadCUBankPhaseDepth {
			return false
		}
	}
	return true
}

func (u *rdna35LDSUnit) drainLoadReleases(nowCycle uint64) bool {
	s := u.state()
	madeProgress := false
	for p := 0; p < 2; p++ {
		for cu := 0; cu < 2; cu++ {
			rels := s.CULoadReleases[p][cu]
			n := 0
			for _, rel := range rels {
				if rel.Cycle > nowCycle {
					rels[n] = rel
					n++
					continue
				}
				s.CULoadUsedPhases[p][cu] = max(0, s.CULoadUsedPhases[p][cu]-rel.Phases)
				madeProgress = true
			}
			s.CULoadReleases[p][cu] = rels[:n]
		}
	}
	return drainCycleReleases(s.LoadRelease, nowCycle) || madeProgress
}

func drainCycleReleases(buckets [][]uint64, nowCycle uint64) bool {
	madeProgress := false
	for simd := range buckets {
		rel := buckets[simd]
		n := 0
		for _, c := range rel {
			if c > nowCycle {
				rel[n] = c
				n++
			} else {
				madeProgress = true
			}
		}
		buckets[simd] = rel[:n]
	}
	return madeProgress
}

func (u *rdna35LDSUnit) admitCULoad(cu, nSimd int, nowCycle uint64) bool {
	s := u.state()
	if s.CUStoreActive[cu] || u.cu.rdna35VMemBusBusy(cu, nowCycle) {
		return false
	}
	s0Empty := cu >= nSimd || len(s.LoadSends[cu]) == 0
	s2Empty := cu+2 >= nSimd || len(s.LoadSends[cu+2]) == 0
	if s0Empty && s2Empty {
		s.CULoadBurst[cu] = 0
		return false
	}
	pickedHalf := u.pickCULoadHalf(cu, nSimd)
	if pickedHalf < 0 {
		return false
	}
	simd := cu + 2*pickedHalf
	head := s.LoadSends[simd][0]
	s.LoadSends[simd] = s.LoadSends[simd][1:]
	s.CULoadBusEnd[cu] = nowCycle + 1
	u.cu.comp.State.VectorUnit.RDNA35Metrics.BusActiveCycles++
	u.enqueueBankCommand(&head, nowCycle+rdna35LDSLoadFrontPipeCycles)
	s.CULoadArbNext = (cu + 1) % 2
	if head.ClauseCont {
		s.CULoadNext[cu] = pickedHalf
		s.CULoadBurst[cu] = rdna35LDSLoadCUBurstLen - 1
	} else {
		u.advanceCULoadArbiter(cu, pickedHalf, !s0Empty && !s2Empty)
	}
	return true
}

func (u *rdna35LDSUnit) pickCULoadHalf(cu, nSimd int) int {
	s := u.state()
	for off := 0; off < 2; off++ {
		half := (s.CULoadNext[cu] + off) % 2
		simd := cu + 2*half
		if simd < nSimd && len(s.LoadSends[simd]) > 0 {
			head := &s.LoadSends[simd][0]
			if !u.waveHasOlderOppositeInFront(slotIndex(head.Wave), simd, head.Inst, false) &&
				u.loadPhaseQueueHasRoom(cu, simd, head) {
				return half
			}
		}
	}
	return -1
}

func (u *rdna35LDSUnit) advanceCULoadArbiter(cu, pickedHalf int, bothReady bool) {
	s := u.state()
	if !bothReady {
		s.CULoadNext[cu] = (pickedHalf + 1) % 2
		s.CULoadBurst[cu] = 0
		return
	}
	if pickedHalf != s.CULoadNext[cu] {
		s.CULoadNext[cu] = pickedHalf
		s.CULoadBurst[cu] = 1
		return
	}
	s.CULoadBurst[cu]++
	if s.CULoadBurst[cu] >= rdna35LDSLoadCUBurstLen {
		s.CULoadBurst[cu] = 0
		s.CULoadNext[cu] = (pickedHalf + 1) % 2
	}
}

func (u *rdna35LDSUnit) runLoadAdmits(nowCycle uint64) bool {
	s := u.state()
	madeProgress := u.drainLoadReleases(nowCycle)
	nSimd := len(s.LoadSends)
	if nSimd == 0 {
		return madeProgress
	}
	// Each CU independently admits one load command per cycle from its two
	// SIMDs (SIMD 0/2 for CU 0, SIMD 1/3 for CU 1) into its per-CU bank-read
	// input queue.
	startCU := s.CULoadArbNext % 2
	for cuOff := 0; cuOff < 2; cuOff++ {
		if u.admitCULoad((startCU+cuOff)%2, nSimd, nowCycle) {
			madeProgress = true
		}
	}
	return madeProgress
}

func (u *rdna35LDSUnit) enqueueBankCommand(cmd *RDNA35LDSCommand, readyAt uint64) {
	s := u.state()
	slot := slotIndex(cmd.Wave)
	if slot < 0 || slot >= len(s.WaveCommands) {
		return
	}
	simd := u.simdOf(cmd.Wave)
	cu := simd % 2
	s.WaveCommands[slot] = append(s.WaveCommands[slot], *cmd)
	dir := 0
	if cmd.Write {
		dir = 1
	}
	for p := 0; p < 2; p++ {
		if !cmd.Write && cmd.PhaseCount[p] > 0 {
			s.CULoadUsedPhases[p][cu] += cmd.PhaseCount[p]
		}
		for ph := 0; ph < cmd.PhaseCount[p]; ph++ {
			if rounds := cmd.PhaseRounds[p][ph]; rounds > 0 {
				s.Ports[p][dir].CUQueue[cu] = append(s.Ports[p][dir].CUQueue[cu],
					RDNA35LDSTask{
						Slot: slot, SIMD: simd, Inst: cmd.Inst,
						Rounds: rounds, ReadyAt: readyAt,
						FirstPhase: ph == 0, CmdPhases: cmd.PhaseCount[p],
					})
			}
		}
	}
}

func (u *rdna35LDSUnit) storePhaseQueueHasRoom(cu int, cmd *RDNA35LDSCommand) bool {
	s := u.state()
	for p := 0; p < 2; p++ {
		if cmd.PhaseCount[p] == 0 {
			continue
		}
		if len(s.Ports[p][1].CUQueue[cu])+cmd.PhaseCount[p] > rdna35LDSStoreCUBankPhaseDepth {
			return false
		}
	}
	return true
}

func (u *rdna35LDSUnit) runStoreSends(nowCycle uint64) bool {
	s := u.state()
	madeProgress := drainCycleReleases(s.StoreRelease, nowCycle)
	nSimd := len(s.StoreSends)
	startCU := s.CUStoreArbNext % 2
	for cuOff := 0; cuOff < 2; cuOff++ {
		if u.runCUStoreSend((startCU+cuOff)%2, nSimd, nowCycle) {
			madeProgress = true
		}
	}
	return madeProgress
}

func (u *rdna35LDSUnit) runCUStoreSend(cu, nSimd int, nowCycle uint64) bool {
	s := u.state()
	madeProgress := false
	for {
		if s.CUStoreActive[cu] {
			if nowCycle < s.CUStoreEnd[cu] {
				return madeProgress
			}
			simd := s.CUStoreSIMD[cu]
			head := s.CUStoreCmd[cu]
			if !u.storePhaseQueueHasRoom(cu, &head.Command) {
				s.CUStoreEnd[cu] = nowCycle + 1
				u.cu.comp.State.VectorUnit.RDNA35Metrics.BusStallCycles++
				return madeProgress
			}
			u.enqueueBankCommand(&head.Command, nowCycle+rdna35LDSStoreFrontPipeCycles)
			s.StoreRelease[simd] = append(s.StoreRelease[simd],
				nowCycle+rdna35LDSStoreSendHoldCycles)
			s.CUStoreActive[cu] = false
			s.CUStoreCmd[cu] = RDNA35LDSStoreSend{}
			if head.ClauseCont {
				// Preserve per-CU store-send bus ownership across consecutive
				// stores of an s_clause burst (ATT mall_m0f_l4_w4_clause:
				// bimodal 53/73 cy vs 80 cy lockstep interleaving).
				s.CUStoreNext[cu] = simd / 2
			} else {
				s.CUStoreNext[cu] = (simd/2 + 1) % 2
			}
			s.CUStoreArbNext = (cu + 1) % 2
			madeProgress = true
		}
		if u.cu.rdna35VMemBusBusy(cu, nowCycle) {
			return madeProgress
		}
		picked := u.pickCUStoreSIMD(cu, nSimd)
		if picked < 0 {
			return madeProgress
		}
		head := s.StoreSends[picked][0]
		s.StoreSends[picked] = s.StoreSends[picked][1:]
		s.CUStoreActive[cu] = true
		s.CUStoreSIMD[cu] = picked
		s.CUStoreCmd[cu] = head
		s.CUStoreEnd[cu] = nowCycle + head.SendCycles
		u.cu.comp.State.VectorUnit.RDNA35Metrics.BusActiveCycles += head.SendCycles
		madeProgress = true
		if nowCycle < s.CUStoreEnd[cu] {
			return madeProgress
		}
	}
}

func (u *rdna35LDSUnit) pickCUStoreSIMD(cu, nSimd int) int {
	s := u.state()
	for off := 0; off < 2; off++ {
		half := (s.CUStoreNext[cu] + off) % 2
		simd := cu + 2*half
		if simd < nSimd && len(s.StoreSends[simd]) > 0 {
			head := &s.StoreSends[simd][0].Command
			if !u.waveHasOlderOppositeInFront(slotIndex(head.Wave), simd, head.Inst, true) {
				return simd
			}
		}
	}
	return -1
}

func minWakeCycle(cur, candidate, nowCycle uint64) uint64 {
	if candidate > nowCycle && (cur == 0 || candidate < cur) {
		return candidate
	}
	return cur
}

func (u *rdna35LDSUnit) nextPortWakeCycle(nowCycle uint64) uint64 {
	s := u.state()
	var next uint64
	for p := 0; p < 2; p++ {
		if s.Ports[p][0].Active {
			next = minWakeCycle(next, s.Ports[p][0].EndCycle, nowCycle)
			continue
		}
		if s.Ports[p][1].Active {
			next = minWakeCycle(next, s.Ports[p][1].EndCycle, nowCycle)
			continue
		}
		for d := 0; d < 2; d++ {
			port := s.Ports[p][d]
			for cu := 0; cu < 2; cu++ {
				for i := range port.CUQueue[cu] {
					if port.CUQueue[cu][i].ReadyAt > nowCycle {
						next = minWakeCycle(next, port.CUQueue[cu][i].ReadyAt, nowCycle)
						break
					}
				}
			}
		}
	}
	return next
}

func (u *rdna35LDSUnit) nextReleaseWakeCycle(nowCycle uint64) uint64 {
	s := u.state()
	var next uint64
	for p := 0; p < 2; p++ {
		for cu := 0; cu < 2; cu++ {
			for _, rel := range s.CULoadReleases[p][cu] {
				next = minWakeCycle(next, rel.Cycle, nowCycle)
			}
		}
	}
	for _, bucket := range s.LoadRelease {
		for _, rel := range bucket {
			next = minWakeCycle(next, rel, nowCycle)
		}
	}
	for _, bucket := range s.StoreRelease {
		for _, rel := range bucket {
			next = minWakeCycle(next, rel, nowCycle)
		}
	}
	return next
}

func (u *rdna35LDSUnit) scheduleWake(now timing.VTimeInPicoSec, nowCycle uint64) {
	s := u.state()
	next := minWakeCycle(0, u.nextPortWakeCycle(nowCycle), nowCycle)
	next = minWakeCycle(next, u.nextReleaseWakeCycle(nowCycle), nowCycle)
	for _, r := range s.Returns {
		next = minWakeCycle(next, r.Ready, nowCycle)
	}
	for cu := 0; cu < 2; cu++ {
		if s.CUStoreActive[cu] {
			next = minWakeCycle(next, s.CUStoreEnd[cu], nowCycle)
		}
	}
	for simd := range s.LoadSends {
		if len(s.LoadSends[simd]) > 0 && u.loadPhaseQueueHasRoom(simd%2, simd, &s.LoadSends[simd][0]) {
			next = minWakeCycle(next, nowCycle+1, nowCycle)
			break
		}
	}
	for simd := range s.StoreSends {
		if len(s.StoreSends[simd]) > 0 {
			next = minWakeCycle(next, nowCycle+1, nowCycle)
			break
		}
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

func (u *rdna35LDSUnit) waveHasOutstandingLDS(id waveHandle) bool {
	s := u.state()
	for _, w := range s.Waiting {
		if w.Wave == id {
			return true
		}
	}
	for _, r := range s.Returns {
		if r.Wave == id {
			return true
		}
	}
	for simd := range s.LoadSends {
		for i := range s.LoadSends[simd] {
			if s.LoadSends[simd][i].Wave == id {
				return true
			}
		}
	}
	for cu := 0; cu < 2; cu++ {
		if s.CUStoreActive[cu] && s.CUStoreCmd[cu].Command.Wave == id {
			return true
		}
	}
	for simd := range s.StoreSends {
		for i := range s.StoreSends[simd] {
			if s.StoreSends[simd][i].Command.Wave == id {
				return true
			}
		}
	}
	slot := slotIndex(id)
	if slot >= 0 && slot < len(s.WaveCommands) {
		return len(s.WaveCommands[slot]) > 0
	}
	return false
}
