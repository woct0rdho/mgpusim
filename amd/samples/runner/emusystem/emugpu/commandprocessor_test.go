package emugpu

import (
	"testing"

	"github.com/sarchlab/akita/v5/sim"

	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/kernels"
	"github.com/sarchlab/mgpusim/v5/amd/protocol"
)

func TestKernelLaunchInfoPreservesWavefrontSize(t *testing.T) {
	packet := kernels.HsaKernelDispatchPacket{
		GridSizeX:      256,
		GridSizeY:      1,
		GridSizeZ:      1,
		WorkgroupSizeX: 256,
		WorkgroupSizeY: 1,
		WorkgroupSizeZ: 1,
	}
	codeObject := insts.CodeObjectMetadata{}
	req := protocol.LaunchKernelReq{
		Packet:        packet,
		PacketAddress: 0x1234,
		CodeObject:    codeObject,
		WavefrontSize: 32,
	}

	info := kernelLaunchInfo(req)
	builder := kernels.NewGridBuilder(sim.MakeBuilder().Build())
	builder.SetKernel(info)
	workGroup := builder.NextWG()

	if info.WavefrontSize != 32 {
		t.Fatalf("wavefront size = %d, want 32", info.WavefrontSize)
	}
	if len(workGroup.Wavefronts) != 8 {
		t.Fatalf("wavefront count = %d, want 8", len(workGroup.Wavefronts))
	}
	for i, wavefront := range workGroup.Wavefronts {
		if wavefront.LaneCount() != 32 {
			t.Fatalf("wavefront %d lane count = %d, want 32", i, wavefront.LaneCount())
		}
		if wavefront.FirstWiFlatID != i*32 {
			t.Fatalf("wavefront %d first work-item = %d, want %d", i, wavefront.FirstWiFlatID, i*32)
		}
	}
}
