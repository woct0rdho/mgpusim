package emu

import (
	"encoding/base64"
	"fmt"
	"log"

	"github.com/sarchlab/akita/v5/sim/hooking"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

// ISADebugger is a hook that hooks to a emulator computeunit for each intruction
type ISADebugger struct {
	Logger *log.Logger

	isFirstEntry bool
	closed       bool
	writeErr     error
}

// NewISADebugger returns a new ISADebugger that keeps instruction log in logger.
// Close the debugger after execution, before closing the logger output.
func NewISADebugger(logger *log.Logger) *ISADebugger {
	h := new(ISADebugger)
	h.Logger = logger
	h.isFirstEntry = true

	h.write("[")

	return h
}

// Func defines the behavior of the tracer when the tracer is invoked.
func (h *ISADebugger) Func(ctx hooking.HookCtx) {
	if h.closed {
		return
	}
	wf, ok := ctx.Item.(*Wavefront)
	if !ok {
		return
	}

	h.logWholeWf(wf)
}

//nolint:funlen // The debugger emits one structured snapshot covering the whole wavefront state.
func (h *ISADebugger) logWholeWf(wf *Wavefront) {
	output := ""
	if h.isFirstEntry {
		h.isFirstEntry = false
	} else {
		output += ","
	}

	output += fmt.Sprintf("{")
	output += fmt.Sprintf(`"wg":[%d,%d,%d],"wf":%d,`,
		wf.WG.IDX, wf.WG.IDY, wf.WG.IDZ, wf.FirstWiFlatID)
	output += fmt.Sprintf(`"Inst":"%s",`, insts.NewInstPrinter(nil).Print(wf.Inst()))
	output += fmt.Sprintf(`"PCLo":%d,`, wf.PC()&0xffffffff)
	output += fmt.Sprintf(`"PCHi":%d,`, wf.PC()>>32)
	output += fmt.Sprintf(`"EXECLo":%d,`, wf.EXEC()&0xffffffff)
	output += fmt.Sprintf(`"EXECHi":%d,`, wf.EXEC()>>32)
	output += fmt.Sprintf(`"VCCLo":%d,`, wf.VCC()&0xffffffff)
	output += fmt.Sprintf(`"VCCHi":%d,`, wf.VCC()>>32)
	output += fmt.Sprintf(`"SCC":%d,`, wf.SCC())

	output += fmt.Sprintf(`"SGPRs":[`)
	maxSGPRs := int(wf.CodeObject.WFSgprCount)
	if maxSGPRs > 102 {
		maxSGPRs = 102
	}
	for i := 0; i < maxSGPRs; i++ {
		if i > 0 {
			output += ","
		}
		regBytes := wf.ReadReg(insts.SReg(i), 1, 0)
		if len(regBytes) < 4 {
			padded := make([]byte, 4)
			copy(padded, regBytes)
			regBytes = padded
		}
		regValue := insts.BytesToUint32(regBytes)
		output += fmt.Sprintf("%d", regValue)
	}
	output += "]"

	output += `,"VGPRs":[`
	laneCount := wf.LaneCount()
	for i := 0; i < int(wf.CodeObject.WIVgprCount); i++ {
		if i > 0 {
			output += ","
		}
		output += "["

		for laneID := 0; laneID < laneCount; laneID++ {
			if laneID > 0 {
				output += ","
			}

			regBytes := wf.ReadReg(insts.VReg(i), 1, laneID)
			if len(regBytes) < 4 {
				padded := make([]byte, 4)
				copy(padded, regBytes)
				regBytes = padded
			}
			regValue := insts.BytesToUint32(regBytes)
			output += fmt.Sprintf("%d", regValue)
		}

		output += "]"
	}
	output += "]"

	output += `,"LDS":`
	output += fmt.Sprintf(`"%s"`, base64.StdEncoding.EncodeToString(wf.LDS))

	output += fmt.Sprintf("}")

	h.write(output)
}

// Close completes the JSON array. Call it after instruction callbacks have
// stopped. Repeated calls return the original write error. The caller owns
// the logger's output and closes it after closing the debugger.
func (h *ISADebugger) Close() error {
	if !h.closed {
		h.closed = true
		h.write("\n]")
	}
	return h.writeErr
}

func (h *ISADebugger) write(text string) {
	if h.writeErr == nil {
		h.writeErr = h.Logger.Output(2, text)
	}
}
