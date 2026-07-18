package runner

import (
	"encoding/json"
	"fmt"
	"sort"
	"strings"

	"github.com/sarchlab/akita/v5/datarecording"
	"github.com/sarchlab/akita/v5/messaging"
	"github.com/sarchlab/akita/v5/simulation"
	"github.com/sarchlab/akita/v5/timing"
	"github.com/sarchlab/akita/v5/tracing"
	"github.com/sarchlab/mgpusim/v5/amd/timing/cu"
	"github.com/sarchlab/mgpusim/v5/amd/timing/rdma"
)

const (
	tableName           = "mgpusim_metrics"
	timingSpecTableName = "mgpusim_cu_timing_specs"
)

// secondsOf converts a simulated time in picoseconds to seconds, keeping the
// reported metrics in the same unit as the v4 reports.
func secondsOf(t timing.VTimeInPicoSec) float64 {
	return float64(t) * 1e-12
}

type metric struct {
	Location string
	What     string
	Value    float64
	Unit     string
}

type cuTimingSpecRecord struct {
	Location     string
	Architecture string
	TimingSpec   string
}

type kernelTimeTracer struct {
	tracer *tracing.BusyTimeTracer
	comp   tracing.NamedHookable
}

type instCountTracer struct {
	tracer *instTracer
	cu     tracing.NamedHookable
}

type cacheLatencyTracer struct {
	tracer *tracing.AverageTimeTracer
	cache  tracing.NamedHookable
}

type cacheHitRateTracer struct {
	tracer *tracing.TagCountTracer
	cache  tracing.NamedHookable
}

type tlbHitRateTracer struct {
	tracer *tracing.TagCountTracer
	tlb    tracing.NamedHookable
}

type dramTransactionCountTracer struct {
	tracer *dramTracer
	dram   tracing.NamedHookable
}

type rdmaTransactionCountTracer struct {
	outgoingTracer *tracing.AverageTimeTracer
	incomingTracer *tracing.AverageTimeTracer
	rdmaEngine     *rdma.Comp
}

type simdBusyTimeTracer struct {
	tracer *tracing.BusyTimeTracer
	simd   tracing.NamedHookable
}

type cuCPIStackTracer struct {
	cu     tracing.NamedHookable
	tracer *cu.CPIStackTracer
}

type cuWavefrontStateTracker struct {
	cu      tracing.NamedHookable
	tracker *cu.WavefrontStateTracker
}

type cuFrontendStateTracker struct {
	cu      tracing.NamedHookable
	tracker *cu.FrontendStateTracker
}

type cuSchedulerPopulationTracker struct {
	component *cu.Comp
	cu        *cu.ComputeUnit
	tracker   *cu.SchedulerPopulationTracker
}

type reporter struct {
	dataRecorder datarecording.DataRecorder

	kernelTimeTracer        *kernelTimeTracer
	perGPUKernelTimeTracers []*kernelTimeTracer
	instCountTracers        []*instCountTracer
	cacheLatencyTracers     []*cacheLatencyTracer
	cacheHitRateTracers     []*cacheHitRateTracer
	tlbHitRateTracers       []*tlbHitRateTracer
	dramTracers             []*dramTransactionCountTracer
	rdmaTransactionCounters []*rdmaTransactionCountTracer
	simdBusyTimeTracers     []*simdBusyTimeTracer
	cuCPITraces             []*cuCPIStackTracer
	cuFrontendStates        []*cuFrontendStateTracker
	cuSchedulerPopulations  []*cuSchedulerPopulationTracker
	cuWavefrontStates       []*cuWavefrontStateTracker
	cuTimingSpecs           []*cu.Comp

	ReportInstCount            bool
	ReportCacheLatency         bool
	ReportCacheHitRate         bool
	ReportTLBHitRate           bool
	ReportRDMATransactionCount bool
	ReportDRAMTransactionCount bool
	ReportSIMDBusyTime         bool
	ReportCPIStack             bool
}

func newReporter(s *simulation.Simulation) *reporter {
	r := &reporter{
		dataRecorder: s.GetDataRecorder(),
	}

	r.injectTracers(s)

	r.dataRecorder.CreateTable(tableName, metric{})
	r.dataRecorder.CreateTable(timingSpecTableName, cuTimingSpecRecord{})

	return r
}

func (r *reporter) injectTracers(s *simulation.Simulation) {
	r.injectKernelTimeTracer(s)
	r.injectInstCountTracer(s)
	r.injectCUCPIHook(s)
	r.injectCacheLatencyTracer(s)
	r.injectCacheHitRateTracer(s)
	r.injectTLBHitRateTracer(s)
	r.injectRDMAEngineTracer(s)
	r.injectDRAMTracer(s)
	r.injectSIMDBusyTimeTracer(s)
	r.injectFrontendStateTracker(s)
	r.injectSchedulerPopulationTracker(s)
	r.injectWavefrontStateTracker(s)
	r.collectCUTimingSpecs(s)
}

func (r *reporter) collectCUTimingSpecs(s *simulation.Simulation) {
	for _, component := range s.Components() {
		if cuComponent, ok := component.(*cu.Comp); ok {
			r.cuTimingSpecs = append(r.cuTimingSpecs, cuComponent)
		}
	}
}

func (r *reporter) injectKernelTimeTracer(s *simulation.Simulation) {
	driverComp := s.GetComponentByName("Driver").(tracing.NamedHookable)

	if *unifiedGPUFlag != "" {
		tracer := tracing.NewBusyTimeTracer(
			func(task tracing.TaskStart) bool {
				return task.What == "*driver.LaunchUnifiedMultiGPUKernelCommand"
			})
		tracing.CollectTrace(driverComp, tracer)
		r.kernelTimeTracer = &kernelTimeTracer{
			tracer: tracer,
			comp:   driverComp,
		}
	} else {
		tracer := tracing.NewBusyTimeTracer(
			func(task tracing.TaskStart) bool {
				return task.What == "*driver.LaunchKernelCommand"
			})
		tracing.CollectTrace(driverComp, tracer)
		r.kernelTimeTracer = &kernelTimeTracer{
			tracer: tracer,
			comp:   driverComp,
		}
	}

	for _, comp := range s.Components() {
		if strings.Contains(comp.Name(), "CommandProcessor") {
			tracer := tracing.NewBusyTimeTracer(
				func(task tracing.TaskStart) bool {
					return task.What == "LaunchKernelReq"
				})
			tracing.CollectTrace(
				comp.(tracing.NamedHookable),
				tracer)
			r.perGPUKernelTimeTracers = append(
				r.perGPUKernelTimeTracers,
				&kernelTimeTracer{
					tracer: tracer,
					comp:   comp.(tracing.NamedHookable),
				})
		}
	}
}

func (r *reporter) injectInstCountTracer(s *simulation.Simulation) {
	if !*reportAll && !*instCountReportFlag {
		return
	}

	for _, comp := range s.Components() {
		if strings.Contains(comp.Name(), "CU") {
			tracer := newInstTracer()
			r.instCountTracers = append(r.instCountTracers,
				&instCountTracer{
					tracer: tracer,
					cu:     comp.(tracing.NamedHookable),
				})
			tracing.CollectTrace(comp.(tracing.NamedHookable), tracer)
		}
	}
}

func (r *reporter) injectCUCPIHook(s *simulation.Simulation) {
	if !*reportAll && !*reportCPIStackFlag {
		return
	}

	for _, comp := range s.Components() {
		if strings.Contains(comp.Name(), "CU") {
			tracer := cu.NewCPIStackInstHook(
				comp.(*cu.Comp), s.GetEngine())
			tracing.CollectTrace(comp.(tracing.NamedHookable), tracer)

			r.cuCPITraces = append(r.cuCPITraces,
				&cuCPIStackTracer{
					tracer: tracer,
					cu:     comp.(tracing.NamedHookable),
				})
		}
	}
}

func (r *reporter) injectCacheLatencyTracer(s *simulation.Simulation) {
	if !*reportAll && !*cacheLatencyReportFlag {
		return
	}

	for _, comp := range s.Components() {
		if strings.Contains(comp.Name(), "Cache") {
			tracer := tracing.NewAverageTimeTracer(
				func(task tracing.TaskStart) bool {
					return task.Kind == "req_in"
				})
			r.cacheLatencyTracers = append(r.cacheLatencyTracers,
				&cacheLatencyTracer{
					tracer: tracer,
					cache:  comp.(tracing.NamedHookable),
				})
			tracing.CollectTrace(comp.(tracing.NamedHookable), tracer)
		}
	}
}

func (r *reporter) injectCacheHitRateTracer(s *simulation.Simulation) {
	if !*reportAll && !*cacheLatencyReportFlag {
		return
	}

	for _, comp := range s.Components() {
		if strings.Contains(comp.Name(), "Cache") {
			tracer := tracing.NewTagCountTracer(
				func(task tracing.TaskStart) bool { return true })
			r.cacheHitRateTracers = append(r.cacheHitRateTracers,
				&cacheHitRateTracer{
					tracer: tracer,
					cache:  comp.(tracing.NamedHookable),
				})
			tracing.CollectTrace(comp.(tracing.NamedHookable), tracer)
		}
	}
}

func (r *reporter) injectTLBHitRateTracer(s *simulation.Simulation) {
	if !*reportAll && !*tlbHitRateReportFlag {
		return
	}

	for _, comp := range s.Components() {
		if strings.Contains(comp.Name(), "TLB") {
			tracer := tracing.NewTagCountTracer(
				func(task tracing.TaskStart) bool { return true })
			r.tlbHitRateTracers = append(r.tlbHitRateTracers,
				&tlbHitRateTracer{
					tracer: tracer,
					tlb:    comp.(tracing.NamedHookable),
				})
			tracing.CollectTrace(comp.(tracing.NamedHookable), tracer)
		}
	}
}

func (r *reporter) injectRDMAEngineTracer(s *simulation.Simulation) {
	if !*reportAll && !*rdmaTransactionCountReportFlag {
		return
	}

	for _, comp := range s.Components() {
		if strings.Contains(comp.Name(), "RDMA") {
			t := &rdmaTransactionCountTracer{}
			t.rdmaEngine = comp.(*rdma.Comp)
			t.incomingTracer = tracing.NewAverageTimeTracer(
				func(task tracing.TaskStart) bool {
					if task.Kind != "req_in" {
						return false
					}

					msg, ok := task.Detail.(messaging.Msg)
					if !ok {
						return false
					}

					isFromOutside := strings.Contains(
						string(msg.Meta().Src), "RDMA")
					if !isFromOutside {
						return false
					}

					return true
				})
			t.outgoingTracer = tracing.NewAverageTimeTracer(
				func(task tracing.TaskStart) bool {
					if task.Kind != "req_in" {
						return false
					}

					msg, ok := task.Detail.(messaging.Msg)
					if !ok {
						return false
					}

					isFromOutside := strings.Contains(
						string(msg.Meta().Src), "RDMA")
					if isFromOutside {
						return false
					}

					return true
				})

			tracing.CollectTrace(t.rdmaEngine, t.incomingTracer)
			tracing.CollectTrace(t.rdmaEngine, t.outgoingTracer)

			r.rdmaTransactionCounters = append(r.rdmaTransactionCounters, t)
		}
	}
}

func (r *reporter) injectDRAMTracer(s *simulation.Simulation) {
	if !*reportAll && !*dramTransactionCountReportFlag {
		return
	}

	for _, comp := range s.Components() {
		if strings.Contains(comp.Name(), "DRAM") {
			t := &dramTransactionCountTracer{}
			t.dram = comp.(tracing.NamedHookable)
			t.tracer = newDramTracer()

			tracing.CollectTrace(t.dram, t.tracer)

			r.dramTracers = append(r.dramTracers, t)
		}
	}
}

// injectSIMDBusyTimeTracer attaches a busy-time tracer to every SIMD unit.
// SIMD units are no longer stand-alone components registered with the
// simulation; they are sub-components of the compute units, reachable
// through cu.MiddlewareOf.
func (r *reporter) injectSIMDBusyTimeTracer(s *simulation.Simulation) {
	if !*reportAll && !*simdBusyTimeTracerFlag {
		return
	}

	for _, comp := range s.Components() {
		cuComp, ok := comp.(*cu.Comp)
		if !ok || !strings.Contains(comp.Name(), "CU") {
			continue
		}

		for _, simdUnit := range cu.MiddlewareOf(cuComp).SIMDUnit {
			simd, ok := simdUnit.(tracing.NamedHookable)
			if !ok {
				continue
			}

			perSIMDBusyTimeTracer := tracing.NewBusyTimeTracer(
				func(task tracing.TaskStart) bool {
					return task.Kind == "pipeline"
				})
			r.simdBusyTimeTracers = append(r.simdBusyTimeTracers,
				&simdBusyTimeTracer{
					tracer: perSIMDBusyTimeTracer,
					simd:   simd,
				})
			tracing.CollectTrace(simd, perSIMDBusyTimeTracer)
		}
	}
}

func (r *reporter) injectFrontendStateTracker(s *simulation.Simulation) {
	if !*reportAll && !*reportFrontendStateFlag {
		return
	}

	for _, comp := range s.Components() {
		cuComp, ok := comp.(*cu.Comp)
		if !ok {
			continue
		}

		computeUnit := cu.MiddlewareOf(cuComp)
		tracker := cu.NewFrontendStateTracker(computeUnit)
		computeUnit.FrontendStateTracker = tracker
		r.cuFrontendStates = append(r.cuFrontendStates,
			&cuFrontendStateTracker{
				cu:      cuComp,
				tracker: tracker,
			})
	}
}

func (r *reporter) injectSchedulerPopulationTracker(s *simulation.Simulation) {
	if !*reportAll && !*reportSchedulerPopulationFlag {
		return
	}

	for _, comp := range s.Components() {
		cuComp, ok := comp.(*cu.Comp)
		if !ok {
			continue
		}

		computeUnit := cu.MiddlewareOf(cuComp)
		tracker := cu.NewSchedulerPopulationTracker(computeUnit)
		computeUnit.SchedulerPopulationTracker = tracker
		r.cuSchedulerPopulations = append(r.cuSchedulerPopulations,
			&cuSchedulerPopulationTracker{
				component: cuComp,
				cu:        computeUnit,
				tracker:   tracker,
			})
	}
}

func (r *reporter) injectWavefrontStateTracker(s *simulation.Simulation) {
	if !*reportAll && !*reportWavefrontStateFlag {
		return
	}

	for _, comp := range s.Components() {
		cuComp, ok := comp.(*cu.Comp)
		if !ok {
			continue
		}

		computeUnit := cu.MiddlewareOf(cuComp)
		tracker := cu.NewWavefrontStateTracker(computeUnit)
		computeUnit.WavefrontStateTracker = tracker
		r.cuWavefrontStates = append(r.cuWavefrontStates,
			&cuWavefrontStateTracker{
				cu:      cuComp,
				tracker: tracker,
			})
	}
}

func (r *reporter) report() {
	r.reportCUTimingSpecs()
	r.reportKernelTime()
	r.reportInstCount()
	r.reportCPIStack()
	r.reportFrontendStates()
	r.reportSchedulerPopulations()
	r.reportWavefrontStates()
	r.reportSIMDBusyTime()
	r.reportCacheLatency()
	r.reportCacheHitRate()
	r.reportTLBHitRate()
	r.reportRDMATransactionCount()
	r.reportDRAMTransactionCount()
}

func (r *reporter) reportCUTimingSpecs() {
	for _, component := range r.cuTimingSpecs {
		timingSpecJSON, err := json.Marshal(component.Spec().Timing)
		if err != nil {
			panic(fmt.Sprintf("cannot serialize CU timing specification: %v", err))
		}

		r.dataRecorder.InsertData(
			timingSpecTableName,
			cuTimingSpecRecord{
				Location:     component.Name(),
				Architecture: component.Spec().ArchitectureType.String(),
				TimingSpec:   string(timingSpecJSON),
			},
		)
	}
}

func (r *reporter) reportFrontendStates() {
	for _, tracker := range r.cuFrontendStates {
		total := tracker.tracker.TotalSamples()
		if total == 0 && tracker.tracker.FetchRequests() == 0 && tracker.tracker.FetchedBytes() == 0 {
			continue
		}

		if total > 0 {
			r.reportFrontendStateCounts(tracker, total)
		}

		r.recordMetric(tracker.cu.Name(),
			"FrontendActivity.fetch_requests",
			float64(tracker.tracker.FetchRequests()),
			"count")
		r.recordMetric(tracker.cu.Name(),
			"FrontendActivity.fetched_bytes",
			float64(tracker.tracker.FetchedBytes()),
			"byte")
	}
}

func (r *reporter) reportSchedulerPopulations() {
	for _, tracker := range r.cuSchedulerPopulations {
		total := tracker.tracker.TotalSamples()
		if total == 0 {
			continue
		}

		r.reportCUSchedulerPopulation(tracker, total)
		r.reportSIMDSchedulerPopulation(tracker, total)
	}
}

func (r *reporter) reportCUSchedulerPopulation(
	tracker *cuSchedulerPopulationTracker,
	total uint64,
) {
	cuName := tracker.component.Name()
	readyWaveCycles := tracker.tracker.CUReadyWaveCycles()
	runningWaveCycles := tracker.tracker.CURunningWaveCycles()

	r.recordMetric(cuName,
		"SchedulerPopulation.sample_cycles",
		float64(total),
		"cycle")
	r.recordMetric(cuName,
		"SchedulerPopulation.ready_wave_cycles",
		float64(readyWaveCycles),
		"wave-cycles")
	r.recordMetric(cuName,
		"SchedulerPopulation.running_wave_cycles",
		float64(runningWaveCycles),
		"wave-cycles")
	r.recordMetric(cuName,
		"SchedulerPopulation.avg_ready_waves",
		float64(readyWaveCycles)/float64(total),
		"waves/cycle")
	r.recordMetric(cuName,
		"SchedulerPopulation.avg_running_waves",
		float64(runningWaveCycles)/float64(total),
		"waves/cycle")
	r.recordMetric(cuName,
		"SchedulerPopulation.max_ready_waves",
		float64(tracker.tracker.CUMaxReadyWaves()),
		"waves")
	r.recordMetric(cuName,
		"SchedulerPopulation.max_running_waves",
		float64(tracker.tracker.CUMaxRunningWaves()),
		"waves")
}

func (r *reporter) reportSIMDSchedulerPopulation(
	tracker *cuSchedulerPopulationTracker,
	total uint64,
) {
	readyWaveCycles := tracker.tracker.SIMDReadyWaveCycles()
	runningWaveCycles := tracker.tracker.SIMDRunningWaveCycles()
	maxReadyWaves := tracker.tracker.SIMDMaxReadyWaves()
	maxRunningWaves := tracker.tracker.SIMDMaxRunningWaves()

	for simdID, simd := range tracker.cu.SIMDUnit {
		_ = simd
		location := fmt.Sprintf("%s.SIMD%d", tracker.component.Name(), simdID)
		r.recordMetric(location,
			"SchedulerPopulation.sample_cycles",
			float64(total),
			"cycle")
		r.recordMetric(location,
			"SchedulerPopulation.ready_wave_cycles",
			float64(readyWaveCycles[simdID]),
			"wave-cycles")
		r.recordMetric(location,
			"SchedulerPopulation.running_wave_cycles",
			float64(runningWaveCycles[simdID]),
			"wave-cycles")
		r.recordMetric(location,
			"SchedulerPopulation.avg_ready_waves",
			float64(readyWaveCycles[simdID])/float64(total),
			"waves/cycle")
		r.recordMetric(location,
			"SchedulerPopulation.avg_running_waves",
			float64(runningWaveCycles[simdID])/float64(total),
			"waves/cycle")
		r.recordMetric(location,
			"SchedulerPopulation.max_ready_waves",
			float64(maxReadyWaves[simdID]),
			"waves")
		r.recordMetric(location,
			"SchedulerPopulation.max_running_waves",
			float64(maxRunningWaves[simdID]),
			"waves")
	}
}

func (r *reporter) reportFrontendStateCounts(
	tracker *cuFrontendStateTracker,
	total uint64,
) {
	r.recordMetric(tracker.cu.Name(),
		"FrontendState.total_wave_cycles",
		float64(total),
		"wave-cycles")

	counts := tracker.tracker.StateCounts()
	keys := make([]string, 0, len(counts))
	for state := range counts {
		keys = append(keys, state)
	}
	sort.Strings(keys)

	for _, state := range keys {
		count := counts[state]
		r.recordMetric(tracker.cu.Name(),
			"FrontendState."+state,
			float64(count),
			"wave-cycles")
		r.recordMetric(tracker.cu.Name(),
			"FrontendStatePct."+state,
			float64(count)/float64(total),
			"ratio")
	}
}

func (r *reporter) recordMetric(location, what string, value float64, unit string) {
	r.dataRecorder.InsertData(
		tableName,
		metric{
			Location: location,
			What:     what,
			Value:    value,
			Unit:     unit,
		},
	)
}

func (r *reporter) reportWavefrontStates() {
	for _, tracker := range r.cuWavefrontStates {
		total := tracker.tracker.TotalSamples()
		if total == 0 {
			continue
		}

		r.dataRecorder.InsertData(
			tableName,
			metric{
				Location: tracker.cu.Name(),
				What:     "WavefrontState.total_wave_cycles",
				Value:    float64(total),
				Unit:     "wave-cycles",
			},
		)

		counts := tracker.tracker.StateCounts()
		keys := make([]string, 0, len(counts))
		for state := range counts {
			keys = append(keys, state)
		}
		sort.Strings(keys)

		for _, state := range keys {
			count := counts[state]
			r.dataRecorder.InsertData(
				tableName,
				metric{
					Location: tracker.cu.Name(),
					What:     "WavefrontState." + state,
					Value:    float64(count),
					Unit:     "wave-cycles",
				},
			)

			r.dataRecorder.InsertData(
				tableName,
				metric{
					Location: tracker.cu.Name(),
					What:     "WavefrontStatePct." + state,
					Value:    float64(count) / float64(total),
					Unit:     "ratio",
				},
			)
		}
	}
}

func (r *reporter) reportKernelTime() {
	kernelTime := secondsOf(r.kernelTimeTracer.tracer.BusyTime())
	r.dataRecorder.InsertData(
		tableName,
		metric{
			Location: r.kernelTimeTracer.comp.Name(),
			What:     "kernel_time",
			Value:    kernelTime,
			Unit:     "second",
		},
	)

	for _, t := range r.perGPUKernelTimeTracers {
		kernelTime := secondsOf(t.tracer.BusyTime())
		r.dataRecorder.InsertData(
			tableName,
			metric{
				Location: t.comp.Name(),
				What:     "kernel_time",
				Value:    kernelTime,
				Unit:     "second",
			},
		)
	}
}

func (r *reporter) reportInstCount() {
	kernelTime := secondsOf(r.kernelTimeTracer.tracer.BusyTime())
	for _, t := range r.instCountTracers {
		cuFreq := float64(t.cu.(*cu.Comp).Spec().Freq)
		numCycle := kernelTime * cuFreq

		r.dataRecorder.InsertData(
			tableName,
			metric{
				Location: t.cu.Name(),
				What:     "cu_inst_count",
				Value:    float64(t.tracer.count),
				Unit:     "count",
			},
		)

		r.dataRecorder.InsertData(
			tableName,
			metric{
				Location: t.cu.Name(),
				What:     "cu_CPI",
				Value:    numCycle / float64(t.tracer.count),
				Unit:     "cycles/inst",
			},
		)

		r.dataRecorder.InsertData(
			tableName,
			metric{
				Location: t.cu.Name(),
				What:     "simd_inst_count",
				Value:    float64(t.tracer.simdCount),
				Unit:     "count",
			},
		)

		r.dataRecorder.InsertData(
			tableName,
			metric{
				Location: t.cu.Name(),
				What:     "simd_CPI",
				Value:    numCycle / float64(t.tracer.simdCount),
				Unit:     "cycles/inst",
			},
		)
	}
}

func (r *reporter) reportCPIStack() {
	for _, t := range r.cuCPITraces {
		cu := t.cu
		hook := t.tracer

		r.reportCPIStackEntries(hook, cu, false)
		r.reportCPIStackEntries(hook, cu, true)
	}
}

func (r *reporter) reportCPIStackEntries(
	hook *cu.CPIStackTracer,
	cu tracing.NamedHookable,
	simdStack bool,
) {
	cpiStack := hook.GetCPIStack()
	if simdStack {
		cpiStack = hook.GetSIMDCPIStack()
	}

	keys := make([]string, 0, len(cpiStack))
	for k := range cpiStack {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	stackTypeName := "CPIStack"
	if simdStack {
		stackTypeName = "SIMDCPIStack"
	}

	for _, name := range keys {
		value := cpiStack[name]
		r.dataRecorder.InsertData(
			tableName,
			metric{
				Location: cu.Name(),
				What:     stackTypeName + "." + name,
				Value:    value,
				Unit:     "cycles/inst",
			},
		)
	}
}

func (r *reporter) reportSIMDBusyTime() {
	for _, t := range r.simdBusyTimeTracers {
		r.dataRecorder.InsertData(
			tableName,
			metric{
				Location: t.simd.Name(),
				What:     "busy_time",
				Value:    secondsOf(t.tracer.BusyTime()),
				Unit:     "second",
			},
		)
	}
}

func (r *reporter) reportCacheLatency() {
	for _, tracer := range r.cacheLatencyTracers {
		if tracer.tracer.AverageTime() == 0 {
			continue
		}

		r.dataRecorder.InsertData(
			tableName,
			metric{
				Location: tracer.cache.Name(),
				What:     "req_average_latency",
				Value:    secondsOf(tracer.tracer.AverageTime()),
				Unit:     "second",
			},
		)
	}
}

func (r *reporter) reportCacheHitRate() {
	for _, tracer := range r.cacheHitRateTracers {
		readHit := tracer.tracer.GetTagCount("read-hit")
		readMiss := tracer.tracer.GetTagCount("read-miss")
		readMSHRHit := tracer.tracer.GetTagCount("read-mshr-hit")
		writeHit := tracer.tracer.GetTagCount("write-hit")
		writeMiss := tracer.tracer.GetTagCount("write-miss")
		writeMSHRHit := tracer.tracer.GetTagCount("write-mshr-hit")

		totalTransaction := readHit + readMiss + readMSHRHit +
			writeHit + writeMiss + writeMSHRHit

		if totalTransaction == 0 {
			continue
		}

		r.dataRecorder.InsertData(tableName, metric{
			Location: tracer.cache.Name(),
			What:     "read-hit",
			Value:    float64(readHit),
			Unit:     "count",
		})
		r.dataRecorder.InsertData(tableName, metric{
			Location: tracer.cache.Name(),
			What:     "read-miss",
			Value:    float64(readMiss),
			Unit:     "count",
		})
		r.dataRecorder.InsertData(tableName, metric{
			Location: tracer.cache.Name(),
			What:     "read-mshr-hit",
			Value:    float64(readMSHRHit),
			Unit:     "count",
		})
		r.dataRecorder.InsertData(tableName, metric{
			Location: tracer.cache.Name(),
			What:     "write-hit",
			Value:    float64(writeHit),
			Unit:     "count",
		})
		r.dataRecorder.InsertData(tableName, metric{
			Location: tracer.cache.Name(),
			What:     "write-miss",
			Value:    float64(writeMiss),
			Unit:     "count",
		})
		r.dataRecorder.InsertData(tableName, metric{
			Location: tracer.cache.Name(),
			What:     "write-mshr-hit",
			Value:    float64(writeMSHRHit),
			Unit:     "count",
		})
	}
}

func (r *reporter) reportTLBHitRate() {
	for _, tracer := range r.tlbHitRateTracers {
		hit := tracer.tracer.GetTagCount("hit")
		miss := tracer.tracer.GetTagCount("miss")
		mshrHit := tracer.tracer.GetTagCount("mshr-hit")

		totalTransaction := hit + miss + mshrHit

		if totalTransaction == 0 {
			continue
		}

		r.dataRecorder.InsertData(
			tableName,
			metric{
				Location: tracer.tlb.Name(),
				What:     "hit",
				Value:    float64(hit),
				Unit:     "count",
			},
		)
		r.dataRecorder.InsertData(
			tableName,
			metric{
				Location: tracer.tlb.Name(),
				What:     "miss",
				Value:    float64(miss),
				Unit:     "count",
			},
		)
		r.dataRecorder.InsertData(
			tableName,
			metric{
				Location: tracer.tlb.Name(),
				What:     "mshr-hit",
				Value:    float64(mshrHit),
				Unit:     "count",
			},
		)
	}
}

func (r *reporter) reportRDMATransactionCount() {
	for _, t := range r.rdmaTransactionCounters {
		r.dataRecorder.InsertData(
			tableName,
			metric{
				Location: t.rdmaEngine.Name(),
				What:     "outgoing_trans_count",
				Value:    float64(t.outgoingTracer.TotalCount()),
				Unit:     "count",
			},
		)
		r.dataRecorder.InsertData(
			tableName,
			metric{
				Location: t.rdmaEngine.Name(),
				What:     "incoming_trans_count",
				Value:    float64(t.incomingTracer.TotalCount()),
				Unit:     "count",
			},
		)
	}
}

func (r *reporter) reportDRAMTransactionCount() {
	for _, t := range r.dramTracers {
		r.dataRecorder.InsertData(
			tableName,
			metric{
				Location: t.dram.Name(),
				What:     "read_trans_count",
				Value:    float64(t.tracer.readCount),
				Unit:     "count",
			},
		)
		r.dataRecorder.InsertData(
			tableName,
			metric{
				Location: t.dram.Name(),
				What:     "write_trans_count",
				Value:    float64(t.tracer.writeCount),
				Unit:     "count",
			},
		)
		r.dataRecorder.InsertData(
			tableName,
			metric{
				Location: t.dram.Name(),
				What:     "read_avg_latency",
				Value:    t.tracer.readAvgLatency,
				Unit:     "second",
			},
		)
		r.dataRecorder.InsertData(
			tableName,
			metric{
				Location: t.dram.Name(),
				What:     "write_avg_latency",
				Value:    t.tracer.writeAvgLatency,
				Unit:     "second",
			},
		)
		r.dataRecorder.InsertData(
			tableName,
			metric{
				Location: t.dram.Name(),
				What:     "read_size",
				Value:    float64(t.tracer.readSize),
				Unit:     "bytes",
			},
		)
		r.dataRecorder.InsertData(
			tableName,
			metric{
				Location: t.dram.Name(),
				What:     "write_size",
				Value:    float64(t.tracer.writeSize),
				Unit:     "bytes",
			},
		)
	}
}
