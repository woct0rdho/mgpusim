package sample

import (
	"testing"

	"github.com/sarchlab/akita/v5/sim/tasks"
	"github.com/sarchlab/mgpusim/v5/amd/timing/cu"
)

func TestInstructionTaskTypeHandlesStructAndMapDetails(t *testing.T) {
	cases := []struct {
		name string
		task tasks.Task
		want string
	}{
		{
			name: "struct vopd",
			task: tasks.Task{
				What:   "VALU",
				Detail: cu.InstTaskDetail{Format: "vopd"},
			},
			want: "VOPD",
		},
		{
			name: "struct smem",
			task: tasks.Task{
				What:   "Scalar",
				Detail: cu.InstTaskDetail{Format: "smem"},
			},
			want: "SMEM",
		},
		{
			name: "struct ordinary valu",
			task: tasks.Task{
				What:   "VALU",
				Detail: cu.InstTaskDetail{Format: "vop3a"},
			},
			want: "VALU",
		},
		{
			name: "legacy map vopd",
			task: tasks.Task{
				What:   "VALU",
				Detail: map[string]interface{}{"format": "vopd"},
			},
			want: "VOPD",
		},
	}

	for _, tc := range cases {
		if got := instructionTaskType(tc.task); got != tc.want {
			t.Errorf("%s: instructionTaskType() = %q, want %q", tc.name, got, tc.want)
		}
	}
}
