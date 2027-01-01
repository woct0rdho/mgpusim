package cu

import (
	"github.com/sarchlab/akita/v5/mem/memcontrolprotocol"
	"github.com/sarchlab/akita/v5/sim/messaging"
)

const (
	gl0InvIdle uint8 = iota
	gl0InvSendPause
	gl0InvWaitPause
	gl0InvSendInvalidate
	gl0InvWaitInvalidate
	gl0InvSendEnable
	gl0InvWaitEnable
)

// GL0InvState tracks one physical CU's asynchronous L0V invalidation handshake
// (CmdPause -> CmdInvalidate -> CmdEnable) triggered by buffer_gl0_inv.
type GL0InvState struct {
	Phase        uint8
	CtrlReqID    uint64
	PendingAgain bool
}

func (cu *ComputeUnit) hasActiveGL0Inv() bool {
	for p := range cu.comp.State.GL0Inv {
		if cu.comp.State.GL0Inv[p].Phase != gl0InvIdle {
			return true
		}
	}
	return false
}

func (cu *ComputeUnit) gl0InvBlockingTA(partition int) bool {
	if partition < 0 || partition >= vmemIssuePartitions {
		return false
	}
	// Block TA dispatch only until CmdPause leaves L1VControl[0]; once
	// CmdPause is on the wire, L0V pauses on the next cycle (well before any
	// newly dispatched transaction can traverse TA->ROB->AT->L0V) and stays
	// paused across CmdInvalidate until CmdEnable.
	return cu.comp.State.GL0Inv[partition].Phase == gl0InvSendPause
}

func (cu *ComputeUnit) triggerGL0Inv(partition int) {
	if partition < 0 || partition >= vmemIssuePartitions ||
		len(cu.comp.Ports.L1VControl) == 0 ||
		cu.comp.Spec.L1VControlPorts[partition] == "" {
		return
	}
	st := &cu.comp.State.GL0Inv[partition]
	switch st.Phase {
	case gl0InvIdle:
		st.Phase = gl0InvSendPause
		cu.advanceGL0Inv()
	case gl0InvSendPause, gl0InvWaitPause, gl0InvSendInvalidate, gl0InvWaitInvalidate:
		// Already invalidating L0V; no extra handshake needed.
	default:
		st.PendingAgain = true
	}
}

func (cu *ComputeUnit) advanceGL0Inv() bool {
	if len(cu.comp.Ports.L1VControl) == 0 {
		return false
	}
	port := cu.comp.Ports.L1VControl[0]
	madeProgress := false
	for p := 0; p < vmemIssuePartitions; p++ {
		st := &cu.comp.State.GL0Inv[p]
		dst := cu.comp.Spec.L1VControlPorts[p]
		if dst == "" {
			continue
		}
		var cmd memcontrolprotocol.Command
		var nextPhase uint8
		switch st.Phase {
		case gl0InvSendPause:
			cmd, nextPhase = memcontrolprotocol.CmdPause, gl0InvWaitPause
		case gl0InvSendInvalidate:
			cmd, nextPhase = memcontrolprotocol.CmdInvalidate, gl0InvWaitInvalidate
		case gl0InvSendEnable:
			cmd, nextPhase = memcontrolprotocol.CmdEnable, gl0InvWaitEnable
		default:
			continue
		}
		if !port.CanSend() {
			break
		}
		id := cu.comp.NewID()
		port.Send(messaging.Msg{
			ID:      id,
			Src:     port.AsRemote(),
			Dst:     dst,
			Payload: memcontrolprotocol.Req{Command: cmd},
		})
		st.CtrlReqID = id
		st.Phase = nextPhase
		madeProgress = true
	}
	return madeProgress
}

func (cu *ComputeUnit) processInputFromL1VControl() bool {
	if len(cu.comp.Ports.L1VControl) == 0 {
		return false
	}
	port := cu.comp.Ports.L1VControl[0]
	madeProgress := false
	for {
		msg, ok := port.RetrieveIncoming()
		if !ok {
			break
		}
		madeProgress = true
		for p := 0; p < vmemIssuePartitions; p++ {
			st := &cu.comp.State.GL0Inv[p]
			if st.CtrlReqID != msg.RspTo {
				continue
			}
			st.CtrlReqID = 0
			switch st.Phase {
			case gl0InvWaitPause:
				st.Phase = gl0InvSendInvalidate
			case gl0InvWaitInvalidate:
				st.Phase = gl0InvSendEnable
			case gl0InvWaitEnable:
				if st.PendingAgain {
					st.PendingAgain = false
					st.Phase = gl0InvSendPause
				} else {
					st.Phase = gl0InvIdle
				}
			}
			break
		}
	}
	if madeProgress {
		cu.advanceGL0Inv()
		cu.comp.TickLater()
	}
	return madeProgress
}
