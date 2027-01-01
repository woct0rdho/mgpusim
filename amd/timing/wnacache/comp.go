// Package wnacache implements a write-back cache with optional write-no-allocate
// partial-line store misses (forwarding byte-masked partial writes through a
// coherent posted write buffer without Read-For-Ownership fetches or line
// allocation), matching RDNA 3.5 GL2 and MALL store behavior.
package wnacache

import (
	"github.com/sarchlab/akita/v5/mem"
	"github.com/sarchlab/akita/v5/mem/cache"
	"github.com/sarchlab/akita/v5/mem/vm"
	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/akita/v5/sim/modeling/ticking"
	"github.com/sarchlab/akita/v5/sim/timing"
)

// Spec holds immutable configuration for the write-back / write-no-allocate cache.
type Spec struct {
	Bottom mem.AddressMapper `json:"bottom"`

	Freq          timing.Freq `json:"freq"`
	Log2BlockSize uint64      `json:"log2_block_size"`
	NumSets       int         `json:"num_sets"`
	NumWays       int         `json:"num_ways"`

	SetIndexing cache.SetIndexing `json:"set_indexing"`
	SetXORMasks []uint64          `json:"set_xor_masks,omitempty"`

	InsertNonTemporalAtLRU   bool `json:"insert_non_temporal_at_lru,omitempty"`
	WriteNoAllocatePartial   bool `json:"write_no_allocate_partial,omitempty"`
	SublineWriteAllocate     bool `json:"subline_write_allocate,omitempty"`
	SameLineWriteHitInterval int  `json:"same_line_write_hit_interval,omitempty"`

	DirLatency          int `json:"dir_latency"`
	BankLatency         int `json:"bank_latency"`
	NumReqPerCycle      int `json:"num_req_per_cycle"`
	TagLookupsPerCycle  int `json:"tag_lookups_per_cycle,omitempty"`
	DirIssueWindow      int `json:"dir_issue_window,omitempty"`
	NumMSHREntries      int `json:"num_mshr_entries"`
	MaxInFlightFetches  int `json:"max_in_flight_fetches"`
	MaxInFlightWrites   int `json:"max_in_flight_writes"`
	WriteBufferCapacity int `json:"write_buffer_capacity"`
}

// DefaultSpec returns a baseline write-back cache configuration.
func DefaultSpec() Spec {
	return Spec{
		Freq:                     timing.GHz,
		Log2BlockSize:            7,
		NumSets:                  128,
		NumWays:                  16,
		DirLatency:               2,
		BankLatency:              10,
		NumReqPerCycle:           16,
		TagLookupsPerCycle:       1,
		DirIssueWindow:           32,
		NumMSHREntries:           64,
		MaxInFlightFetches:       64,
		MaxInFlightWrites:        64,
		WriteBufferCapacity:      64,
		WriteNoAllocatePartial:   true,
		SameLineWriteHitInterval: 1,
	}
}

// ByteSize reports the cache capacity implied by NumSets, NumWays, and Log2BlockSize.
func (s Spec) ByteSize() uint64 {
	return uint64(s.NumSets) * uint64(s.NumWays) * (uint64(1) << s.Log2BlockSize)
}

// SetSelector binds SetIndexing and SetXORMasks.
func (s Spec) SetSelector() cache.SetSelector {
	return s.SetIndexing.WithXORMasks(s.SetXORMasks)
}

// Resources holds external resources shared with the simulation.
type Resources struct {
	Storage *mem.Storage
}

// Ports defines the cache's top, bottom, and control ports.
type Ports struct {
	Top     messaging.Port `akita:"role=github.com/sarchlab/akita/v5/mem/memprotocol.responder"`
	Bottom  messaging.Port `akita:"role=github.com/sarchlab/akita/v5/mem/memprotocol.requester"`
	Control messaging.Port `akita:"role=github.com/sarchlab/akita/v5/mem/memcontrolprotocol.responder"`
}

type reqPhase uint8

const (
	phaseDirLookup reqPhase = iota
	phaseWaitFill
	phaseBank
)

type request struct {
	Msg         messaging.Msg
	RecvTaskID  uint64
	IsWrite     bool
	NonTemporal bool
	PID         vm.PID
	Address     uint64
	Line        uint64
	Size        uint64
	Data        []byte
	DirtyMask   []bool
	Phase       reqPhase
	ReadyAt     uint64
	SetID       int
	WayID       int
	FillLock    bool
	ReadData    []byte
}

type fillEntry struct {
	PID               vm.PID
	Line              uint64
	SetID             int
	WayID             int
	NonTemporal       bool
	LowerID           uint64
	TaskID            uint64
	ParentTask        uint64
	ReadyAt           uint64
	Sent              bool
	Dropped           bool
	PreserveDirtyData []byte
	PreserveDirtyMask []bool
}

type writeBufEntry struct {
	PID        vm.PID
	Line       uint64
	Address    uint64
	Data       []byte
	DirtyMask  []bool
	LowerID    uint64
	TaskID     uint64
	ParentTask uint64
	Sent       bool
}

type writeHitSlot struct {
	Pending   int
	NextCycle uint64
}

// State holds all checkpoint-serializable runtime state of the cache.
type State struct {
	Directory  cache.DirectoryState `json:"directory"`
	ValidMasks [][]bool             `json:"valid_masks,omitempty"`
	Requests   []request            `json:"requests,omitempty"`
	Fills      []fillEntry          `json:"fills,omitempty"`
	WriteBuf   []writeBufEntry      `json:"write_buf,omitempty"`
	WriteHits  []writeHitSlot       `json:"write_hits,omitempty"`
	Paused     bool                 `json:"paused,omitempty"`
	PausedAt   uint64               `json:"paused_at,omitempty"`
	Control    messaging.Msg        `json:"control"`
	FlushQueue []int                `json:"flush_queue,omitempty"`
}

// Initialize prepares the directory and per-way tracking slices.
func (s *State) Initialize(c *Comp) {
	if c.Spec.NumSets <= 0 || c.Spec.NumWays <= 0 || c.Spec.NumReqPerCycle <= 0 {
		panic("wnacache: invalid geometry or width")
	}
	if c.Spec.WriteBufferCapacity <= 0 {
		panic("wnacache: write_buffer_capacity must be positive")
	}
	blockSize := 1 << c.Spec.Log2BlockSize
	cache.DirectoryReset(&s.Directory, c.Spec.NumSets, c.Spec.NumWays, blockSize)
	s.ValidMasks = make([][]bool, c.Spec.NumSets*c.Spec.NumWays)
	s.WriteHits = make([]writeHitSlot, c.Spec.NumSets*c.Spec.NumWays)
	s.Requests = nil
	s.Fills = nil
	s.WriteBuf = nil
	s.Paused = false
	s.PausedAt = 0
	s.Control = messaging.Msg{}
	s.FlushQueue = nil
}

// Comp is the Akita v5 ticking component type for wnacache.
type Comp = ticking.Component[Spec, State, Resources, Ports, Middlewares]

// Middlewares holds the cache's single pipeline middleware.
type Middlewares struct {
	Pipeline *pipeline
}

// Initialize wires the pipeline middleware to the component.
func (m *Middlewares) Initialize(c *Comp) {
	m.Pipeline = &pipeline{c: c}
}
