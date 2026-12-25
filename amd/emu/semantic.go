package emu

import "github.com/sarchlab/mgpusim/v5/amd/insts"

var soppSemanticNames = map[insts.Opcode]string{
	0:  "s_nop",
	1:  "s_endpgm",
	3:  "s_sleep",
	2:  "s_branch",
	4:  "s_cbranch_scc0",
	5:  "s_cbranch_scc1",
	6:  "s_cbranch_vccz",
	7:  "s_cbranch_vccnz",
	8:  "s_cbranch_execz",
	9:  "s_cbranch_execnz",
	10: "s_barrier",
	12: "s_waitcnt",
	15: "s_setprio",
	31: "s_code_end",
	52: "s_wakeup",
	53: "s_setprio",
	54: "s_sendmsg",
}

func soppInstName(inst *insts.Inst) string {
	if inst.InstName != "" {
		return inst.InstName
	}

	return soppSemanticNames[inst.Opcode]
}
