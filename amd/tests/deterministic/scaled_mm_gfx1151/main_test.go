package main

import "testing"

func TestParseKernelConfigCSVDefaultsToBF16Output(t *testing.T) {
	config, err := parseKernelConfigCSV("1,1,2,1,2,false,false")
	if err != nil {
		t.Fatalf("parseKernelConfigCSV returned an error: %v", err)
	}

	if config.outputFP16 {
		t.Fatal("legacy seven-field config unexpectedly selected FP16 output")
	}
}

func TestScaledKernelSymbolRoundTrip(t *testing.T) {
	want := kernelConfig{
		blockWarpsM: 1,
		blockWarpsN: 1,
		unrollK:     2,
		repeatM:     1,
		repeatN:     2,
		enableAWSGR: false,
		useFP8E5M2:  true,
		outputFP16:  true,
	}

	symbol := want.kernelSymbol()
	got, err := parseKernelConfigFromSymbol(symbol)
	if err != nil {
		t.Fatalf("parseKernelConfigFromSymbol returned an error: %v", err)
	}

	if got != want {
		t.Fatalf("parsed config = %+v, want %+v", got, want)
	}

	const expectedSymbol = "_ZN12_GLOBAL__N_116scaled_mm_kernelILi1ELi1ELi2ELi1ELi2" +
		"ELb0ELb1ELb1EEEvPK6__halfPKhPKfPKtPtlllii"
	if symbol != expectedSymbol {
		t.Fatalf("kernel symbol = %q, want %q", symbol, expectedSymbol)
	}
}
