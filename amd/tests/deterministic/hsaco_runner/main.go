package main

import (
	"encoding/hex"
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/tests/deterministic/internal/harness"
)

var hsacoPathFlag = flag.String("hsaco", "", "Path to the HSACO file to run.")
var kernelNameFlag = flag.String("kernel", "", "Kernel symbol name. Empty auto-detects single-kernel HSACO files.")
var kernargHexFlag = flag.String("kernarg-hex", "", "Kernel argument bytes as a hex string.")
var kernargFileFlag = flag.String("kernarg-file", "", "Path to a raw kernel argument byte file.")
var gridXFlag = flag.Uint("grid-x", 1, "Grid size X.")
var gridYFlag = flag.Uint("grid-y", 1, "Grid size Y.")
var gridZFlag = flag.Uint("grid-z", 1, "Grid size Z.")
var wgXFlag = flag.Uint("wg-x", 1, "Work-group size X.")
var wgYFlag = flag.Uint("wg-y", 1, "Work-group size Y.")
var wgZFlag = flag.Uint("wg-z", 1, "Work-group size Z.")

// Benchmark launches an external HSACO kernel.
type Benchmark struct {
	sg *harness.SingleGPU

	hsaco    *insts.KernelCodeObject
	kernargs []byte
}

// NewBenchmark creates a benchmark that can launch an external HSACO.
func NewBenchmark() *Benchmark {
	return &Benchmark{}
}

// submit loads and launches the requested kernel.
func (b *Benchmark) submit(sg *harness.SingleGPU) error {
	b.sg = sg
	b.loadProgram()
	b.kernargs = loadKernelArgs(b.hsaco)
	b.sg.LaunchKernel(
		b.hsaco,
		[3]uint32{uint32(*gridXFlag), uint32(*gridYFlag), uint32(*gridZFlag)},
		[3]uint16{uint16(*wgXFlag), uint16(*wgYFlag), uint16(*wgZFlag)},
		b.kernargs,
	)
	return nil
}

func (b *Benchmark) loadProgram() {
	if *hsacoPathFlag == "" {
		panic("-hsaco is required")
	}

	b.hsaco = harness.LoadKernelCodeObject(*hsacoPathFlag, "", *kernelNameFlag, 0)
}

func loadKernelArgs(hsaco *insts.KernelCodeObject) []byte {
	if *kernargHexFlag != "" && *kernargFileFlag != "" {
		panic("-kernarg-hex and -kernarg-file cannot be used together")
	}

	expectedSize := int(hsaco.KernargSegmentByteSize)
	data := make([]byte, expectedSize)

	var provided []byte
	switch {
	case *kernargHexFlag != "":
		provided = mustDecodeHex(*kernargHexFlag)
	case *kernargFileFlag != "":
		fileData, err := os.ReadFile(*kernargFileFlag)
		if err != nil {
			panic(err)
		}
		provided = fileData
	}

	if len(provided) > expectedSize {
		panic(fmt.Sprintf("kernel args too large: got %d bytes, expected at most %d", len(provided), expectedSize))
	}

	copy(data, provided)
	return data
}

func mustDecodeHex(raw string) []byte {
	cleaned := strings.TrimPrefix(strings.TrimSpace(raw), "0x")
	if len(cleaned)%2 != 0 {
		cleaned = "0" + cleaned
	}

	data, err := hex.DecodeString(cleaned)
	if err != nil {
		panic(err)
	}

	return data
}

func main() {
	flag.Parse()

	b := NewBenchmark()
	harness.RunExperiment(b.submit, nil)
}
