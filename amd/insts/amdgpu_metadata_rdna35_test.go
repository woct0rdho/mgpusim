package insts

import (
	"encoding/binary"
	"testing"

	"github.com/vmihailenco/msgpack/v5"
)

func buildMetadataNote(t *testing.T, mode uint32) []byte {
	t.Helper()
	metadata := map[string]interface{}{
		"amdhsa.target": "amdgcn-amd-amdhsa--gfx1151",
		"amdhsa.kernels": []interface{}{
			map[string]interface{}{
				".name":                     "probe_kernel",
				".symbol":                   "probe_kernel.kd",
				".sgpr_count":               uint16(16),
				".vgpr_count":               uint16(8),
				".workgroup_processor_mode": mode,
			},
		},
	}
	desc, err := msgpack.Marshal(metadata)
	if err != nil {
		t.Fatal(err)
	}
	name := []byte("AMDGPU\x00")
	paddedName := (len(name) + 3) &^ 3
	paddedDesc := (len(desc) + 3) &^ 3
	note := make([]byte, 12+paddedName+paddedDesc)
	binary.LittleEndian.PutUint32(note[0:4], uint32(len(name)))
	binary.LittleEndian.PutUint32(note[4:8], uint32(len(desc)))
	binary.LittleEndian.PutUint32(note[8:12], amdGPUMetadataNote)
	copy(note[12:12+len(name)], name)
	copy(note[12+paddedName:12+paddedName+len(desc)], desc)
	return note
}

func TestAMDGPUMetadataWorkgroupProcessorMode(t *testing.T) {
	for _, tc := range []struct {
		mode uint32
		want bool
	}{
		{0, true},  // CU mode
		{1, false}, // WGP mode
	} {
		note := buildMetadataNote(t, tc.mode)
		records := amdGPUCodeObjectMetadataInNotes(note, binary.LittleEndian)
		if len(records) != 1 || len(records[0].Kernels) != 1 {
			t.Fatalf("mode %d note decode = %+v", tc.mode, records)
		}
		meta := KernelCodeObjectMeta{}
		applyAMDGPUNotes(&meta, records[0].Kernels[0], efAMDGPUMachGFX1151)
		if meta.CUWorkgroupMode != tc.want {
			t.Fatalf("mode %d produced CUWorkgroupMode=%v, want %v",
				tc.mode, meta.CUWorkgroupMode, tc.want)
		}
	}
}
