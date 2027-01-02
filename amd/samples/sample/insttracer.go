package sample

import (
	"github.com/sarchlab/akita/v5/sim/tasks"
	"github.com/sarchlab/mgpusim/v5/amd/timing/cu"
	"github.com/tebeka/atexit"
)

// instTracer can trace the number of instruction completed.
type instTracer struct {
	tasks.NopObserver

	count     uint64
	simdCount uint64
	maxCount  uint64
	byType    map[string]uint64

	// Count only instructions whose start this reporter observed, including after restore.
	inflightInst map[uint64]struct{}
}

// newInstTracer creates a tracer that can count the number of instructions.
func newInstTracer() *instTracer {
	t := &instTracer{
		inflightInst: make(map[uint64]struct{}),
		byType:       map[string]uint64{},
	}
	return t
}

// newInstStopper with stop the execution after a given number of instructions
// is retired.
func newInstStopper(maxInst uint64) *instTracer {
	t := &instTracer{
		maxCount:     maxInst,
		inflightInst: make(map[uint64]struct{}),
		byType:       map[string]uint64{},
	}
	return t
}

func (t *instTracer) TaskStarted(task tasks.Task) {
	if task.Kind != "inst" {
		return
	}

	t.inflightInst[task.ID] = struct{}{}
}

func (t *instTracer) TaskEnded(task tasks.Task) {
	_, found := t.inflightInst[task.ID]
	if !found {
		return
	}

	if task.What == "VALU" {
		t.simdCount++
	}
	t.byType[instructionTaskType(task)]++

	delete(t.inflightInst, task.ID)

	t.count++

	if t.maxCount > 0 && t.count >= t.maxCount {
		atexit.Exit(0)
	}
}

// instructionTaskType maps an instruction task to the hardware instruction
// class it belongs to. Scalar memory is issued by the scalar unit but is not a
// SALU instruction: SQ_INSTS_SALU excludes SMEM. The task detail records the
// decoded format so the counter can keep the two apart.
func instructionTaskType(task tasks.Task) string {
	var format string
	switch detail := task.Detail.(type) {
	case cu.InstTaskDetail:
		format = detail.Format
	case map[string]interface{}:
		var ok bool
		format, ok = detail["format"].(string)
		if !ok {
			return task.What
		}
	default:
		return task.What
	}

	switch {
	case task.What == "Scalar" && format == "smem":
		return "SMEM"
	case task.What == "VALU" && format == "vopd":
		return "VOPD"
	default:
		return task.What
	}
}
