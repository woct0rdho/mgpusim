package kernels

import (
	"github.com/sarchlab/akita/v5/timing"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

// A Grid is a running instance of a kernel.
type Grid struct {
	CodeObject    *insts.KernelCodeObject
	Packet        *HsaKernelDispatchPacket
	PacketAddress uint64

	WorkGroups []*WorkGroup
	WorkItems  []*WorkItem
}

// NewGrid creates and returns a new grid object.
func NewGrid() *Grid {
	g := new(Grid)
	g.WorkGroups = make([]*WorkGroup, 0)
	g.WorkItems = make([]*WorkItem, 0)
	return g
}

// A WorkGroup is part of the kernel that runs on one ComputeUnit.
type WorkGroup struct {
	UID                             uint64
	CodeObject                      *insts.KernelCodeObject
	Packet                          *HsaKernelDispatchPacket
	PacketAddress                   uint64
	SizeX, SizeY, SizeZ             int
	IDX, IDY, IDZ                   int
	CurrSizeX, CurrSizeY, CurrSizeZ int

	Wavefronts []*Wavefront
	WorkItems  []*WorkItem
}

// NewWorkGroup creates a workgroup object.
func NewWorkGroup() *WorkGroup {
	wg := new(WorkGroup)
	wg.UID = timing.GetIDGenerator().Generate()
	wg.Wavefronts = make([]*Wavefront, 0)
	wg.WorkItems = make([]*WorkItem, 0)
	return wg
}

// A Wavefront is a collection of work-items.
type Wavefront struct {
	UID           uint64
	CodeObject    *insts.KernelCodeObject
	Packet        *HsaKernelDispatchPacket
	PacketAddress uint64
	WavefrontSize int
	FirstWiFlatID int
	WG            *WorkGroup
	InitExecMask  uint64

	WorkItems []*WorkItem
	//for sampling
	FinishTime timing.VTimeInPicoSec
	IssueTime  timing.VTimeInPicoSec
}

// NewWavefront returns a new Wavefront.
func NewWavefront(size ...int) *Wavefront {
	wf := new(Wavefront)
	wf.UID = timing.GetIDGenerator().Generate()
	wf.WavefrontSize = 64
	if len(size) > 0 && size[0] > 0 {
		wf.WavefrontSize = size[0]
	}
	wf.WorkItems = make([]*WorkItem, 0, wf.WavefrontSize)
	return wf
}

// LaneCount returns the configured number of lanes in the wavefront.
func (wf *Wavefront) LaneCount() int {
	if wf == nil || wf.WavefrontSize == 0 {
		return 64
	}

	return wf.WavefrontSize
}

// A WorkItem defines a set of vector registers.
type WorkItem struct {
	WG            *WorkGroup
	IDX, IDY, IDZ int
}

// FlattenedID returns the work-item flattened ID.
func (wi *WorkItem) FlattenedID() int {
	return wi.IDX + wi.IDY*wi.WG.SizeX + wi.IDZ*wi.WG.SizeX*wi.WG.SizeY
}
