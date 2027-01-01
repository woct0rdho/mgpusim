package pagemigration

import (
	"fmt"
	"os"
	"testing"
)

// TestMain keeps the multi-GPU page-migration acceptance tests out of the
// default test run. They build and run complete timing platforms and take
// minutes, so a broad `go test ./amd/...` must not pick them up by accident.
// The dedicated page-migration jobs set MGPUSIM_RUN_SLOW_TESTS=1.
func TestMain(m *testing.M) {
	if os.Getenv("MGPUSIM_RUN_SLOW_TESTS") != "1" {
		fmt.Fprintln(os.Stderr,
			"pagemigration: skipped; set MGPUSIM_RUN_SLOW_TESTS=1 to run the acceptance tests")
		os.Exit(0)
	}

	os.Exit(m.Run())
}
