package sample

import (
	"encoding/json"
	"fmt"
	"sort"
	"strings"

	"github.com/sarchlab/akita/v5/mem/cache/writethrough"
	"github.com/sarchlab/akita/v5/sim/naming"
	"github.com/sarchlab/akita/v5/sim/tasks"

	simulation "github.com/sarchlab/akita/v5/sim"
	"github.com/sarchlab/akita/v5/sim/datarecording"
	"github.com/sarchlab/akita/v5/sim/messaging"
	"github.com/sarchlab/akita/v5/sim/tasks/tracing"
	"github.com/sarchlab/akita/v5/sim/timing"
	"github.com/sarchlab/mgpusim/v5/amd/driver"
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

type kernelTimeTracer struct {
	tracer *tracing.BusyTimeTracer
	comp   naming.Named
}

type instCountTracer struct {
	tracer *instTracer
	cu     naming.Named
}

type cacheLatencyTracer struct {
	tracer *tracing.AverageTimeTracer
	cache  naming.Named
}

type cacheHitRateTracer struct {
	tracer *reportTagCounts
	cache  naming.Named
}

type tlbHitRateTracer struct {
	tracer *reportTagCounts
	tlb    naming.Named
}

type dramTransactionCountTracer struct {
	tracer *dramTracer
	dram   naming.Named
}

type rdmaTransactionCountTracer struct {
	outgoingTracer *tracing.AverageTimeTracer
	incomingTracer *tracing.AverageTimeTracer
	rdmaEngine     *rdma.Comp
}

type simdBusyTimeTracer struct {
	tracer *tracing.BusyTimeTracer
	simd   naming.Named
}

type cuCPIStackTracer struct {
	cu     naming.Named
	tracer *cu.CPIStackTracer
}

type cuFrontendStateTracker struct {
	cu      naming.Named
	tracker *cu.FrontendStateTracker
}

type cuSchedulerPopulationTracker struct {
	component *cu.Comp
	cu        *cu.ComputeUnit
	tracker   *cu.SchedulerPopulationTracker
}

type cuWavefrontStateTracker struct {
	cu        naming.Named
	component *cu.Comp
	tracker   *cu.WavefrontStateTracker
}

type cuTimingSpecRecord struct {
	Location     string
	Architecture string
	TimingSpec   string
}

type reporter struct {
	dataRecorder datarecording.DataRecorder
	simulation   *simulation.Simulation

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
	textureCounters         []textureCounter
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
		dataRecorder: s.DataRecorder(),
		simulation:   s,
	}

	r.injectTracers(s)

	r.dataRecorder.CreateTable(tableName, metric{})
	r.dataRecorder.CreateTable(timingSpecTableName, cuTimingSpecRecord{})
	r.collectCUTimingSpecs(s)

	return r
}

func (r *reporter) injectTracers(s *simulation.Simulation) {
	r.injectKernelTimeTracer(s)
	if *reportKernelDispatches {
		r.injectKernelDispatchRecorder(s)
	}
	if *reportWorkgroupPlacement {
		r.injectWorkgroupPlacementRecorder(s)
	}
	r.injectInstCountTracer(s)
	r.injectCUCPIHook(s)
	r.injectCacheLatencyTracer(s)
	r.injectCacheHitRateTracer(s)
	r.injectTLBHitRateTracer(s)
	r.injectRDMAEngineTracer(s)
	r.injectDRAMTracer(s)
	r.injectSIMDBusyTimeTracer(s)
	r.injectVectorCounters(s)
	r.injectFrontendStateTracker(s)
	r.injectSchedulerPopulationTracker(s)
	r.injectWavefrontStateTracker(s)
}

func (r *reporter) collectCUTimingSpecs(s *simulation.Simulation) {
	for _, component := range s.Components() {
		if cuComponent, ok := component.(*cu.Comp); ok {
			r.cuTimingSpecs = append(r.cuTimingSpecs, cuComponent)
		}
	}
}

func (r *reporter) injectFrontendStateTracker(s *simulation.Simulation) {
	if !*reportAll && !*reportFrontendStateFlag {
		return
	}

	for _, component := range s.Components() {
		cuComponent, ok := component.(*cu.Comp)
		if !ok {
			continue
		}
		cuComponent.Middlewares.AddAfterInitialize(func(computeUnit *cu.ComputeUnit) {
			tracker := cu.NewFrontendStateTracker(computeUnit)
			computeUnit.FrontendStateTracker = tracker
			r.cuFrontendStates = append(r.cuFrontendStates,
				&cuFrontendStateTracker{
					cu:      component.(naming.Named),
					tracker: tracker,
				})
		})
	}
}

func (r *reporter) injectSchedulerPopulationTracker(s *simulation.Simulation) {
	if !*reportAll && !*reportSchedulerPopulationFlag {
		return
	}

	for _, component := range s.Components() {
		cuComponent, ok := component.(*cu.Comp)
		if !ok {
			continue
		}
		cuComponent.Middlewares.AddAfterInitialize(func(computeUnit *cu.ComputeUnit) {
			tracker := cu.NewSchedulerPopulationTracker(computeUnit)
			computeUnit.SchedulerPopulationTracker = tracker
			r.cuSchedulerPopulations = append(r.cuSchedulerPopulations,
				&cuSchedulerPopulationTracker{
					component: cuComponent,
					cu:        computeUnit,
					tracker:   tracker,
				})
		})
	}
}

func (r *reporter) injectWavefrontStateTracker(s *simulation.Simulation) {
	if !*reportAll && !*reportWavefrontStateFlag {
		return
	}

	for _, component := range s.Components() {
		cuComponent, ok := component.(*cu.Comp)
		if !ok {
			continue
		}
		cuComponent.Middlewares.AddAfterInitialize(func(computeUnit *cu.ComputeUnit) {
			tracker := cu.NewWavefrontStateTracker(computeUnit)
			computeUnit.WavefrontStateTracker = tracker
			r.cuWavefrontStates = append(r.cuWavefrontStates,
				&cuWavefrontStateTracker{
					cu:        component.(naming.Named),
					component: cuComponent,
					tracker:   tracker,
				})
		})
	}
}

func (r *reporter) injectKernelTimeTracer(s *simulation.Simulation) {
	var driverComp naming.Named
	for _, c := range s.Components() {
		if c.Name() == "Driver" {
			driverComp = c
			break
		}
	}
	if driverComp == nil {
		panic("runner: missing driver")
	}

	tracer := tracing.NewBusyTimeTracer(
		func(task tasks.Task) bool {
			return task.What == launchKernelCommand
		})
	s.TaskTracker().Subscribe(tracer, driverComp)
	r.kernelTimeTracer = &kernelTimeTracer{tracer: tracer, comp: driverComp}

	for _, comp := range s.Components() {
		if strings.Contains(comp.Name(), "CommandProcessor") {
			tracer := tracing.NewBusyTimeTracer(
				isApplicationLaunch)
			s.TaskTracker().Subscribe(tracer, comp.(naming.Named))
			r.perGPUKernelTimeTracers = append(
				r.perGPUKernelTimeTracers,
				&kernelTimeTracer{
					tracer: tracer,
					comp:   comp.(naming.Named),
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
					cu:     comp.(naming.Named),
				})
			s.TaskTracker().Subscribe(tracer, comp.(naming.Named))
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
				comp.(*cu.Comp), s.Engine())
			s.TaskTracker().Subscribe(tracer, comp.(naming.Named))

			r.cuCPITraces = append(r.cuCPITraces,
				&cuCPIStackTracer{
					tracer: tracer,
					cu:     comp.(naming.Named),
				})
		}
	}
}

// MI300X names the memory-side caches by MALL channel. Exclude their
// upstream line adapters, which do not perform cache lookups.
func reportedCache(comp naming.Named) bool {
	_, wt := comp.(*writethrough.Comp)
	return wt || strings.Contains(comp.Name(), "Cache")
}

func (r *reporter) injectCacheLatencyTracer(s *simulation.Simulation) {
	if !*reportAll && !*cacheLatencyReportFlag {
		return
	}

	for _, comp := range s.Components() {
		if reportedCache(comp) {
			tracer := tracing.NewAverageTimeTracer(
				func(task tasks.Task) bool {
					return task.Kind == "req_in"
				})
			r.cacheLatencyTracers = append(r.cacheLatencyTracers,
				&cacheLatencyTracer{
					tracer: tracer,
					cache:  comp.(naming.Named),
				})
			s.TaskTracker().Subscribe(tracer, comp.(naming.Named))
		}
	}
}

func (r *reporter) injectCacheHitRateTracer(s *simulation.Simulation) {
	if !*reportAll && !*cacheLatencyReportFlag && !*cacheHitRateReportFlag {
		return
	}

	for _, comp := range s.Components() {
		if reportedCache(comp) {
			tracer := newReportTagCounts()
			r.cacheHitRateTracers = append(r.cacheHitRateTracers,
				&cacheHitRateTracer{
					tracer: tracer,
					cache:  comp.(naming.Named),
				})
			s.TaskTracker().Subscribe(tracer, comp.(naming.Named))
		}
	}
}

func (r *reporter) injectTLBHitRateTracer(s *simulation.Simulation) {
	if !*reportAll && !*tlbHitRateReportFlag {
		return
	}

	for _, comp := range s.Components() {
		if strings.Contains(comp.Name(), "TLB") {
			tracer := newReportTagCounts()
			r.tlbHitRateTracers = append(r.tlbHitRateTracers,
				&tlbHitRateTracer{
					tracer: tracer,
					tlb:    comp.(naming.Named),
				})
			s.TaskTracker().Subscribe(tracer, comp.(naming.Named))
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
				func(task tasks.Task) bool {
					if task.Kind != "req_in" {
						return false
					}

					msg, ok := task.Detail.(messaging.Msg)
					if !ok {
						return false
					}

					isFromOutside := strings.Contains(
						string(msg.Src), "RDMA")
					if !isFromOutside {
						return false
					}

					return true
				})
			t.outgoingTracer = tracing.NewAverageTimeTracer(
				func(task tasks.Task) bool {
					if task.Kind != "req_in" {
						return false
					}

					msg, ok := task.Detail.(messaging.Msg)
					if !ok {
						return false
					}

					isFromOutside := strings.Contains(
						string(msg.Src), "RDMA")
					if isFromOutside {
						return false
					}

					return true
				})

			s.TaskTracker().Subscribe(t.incomingTracer, t.rdmaEngine)
			s.TaskTracker().Subscribe(t.outgoingTracer, t.rdmaEngine)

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
			t.dram = comp.(naming.Named)
			t.tracer = newDramTracer()

			s.TaskTracker().Subscribe(t.tracer, t.dram)

			r.dramTracers = append(r.dramTracers, t)
		}
	}
}

// simdTaskRouter routes pipeline completions without registering SIMD views
// as independent simulation entities. Its routing table is fixed at assembly.
type simdTaskRouter struct {
	tasks.NopObserver
	tracers map[string]*tracing.BusyTimeTracer
}

func (r *simdTaskRouter) TaskEnded(task tasks.Task) {
	if task.Kind != "pipeline" {
		return
	}
	index := strings.LastIndexByte(task.What, '.')
	if index < 0 {
		return
	}
	if tracer := r.tracers[task.What[:index]]; tracer != nil {
		tracer.TaskEnded(task)
	}
}

type simdName string

func (n simdName) Name() string { return string(n) }

func (r *reporter) injectSIMDBusyTimeTracer(s *simulation.Simulation) {
	if !*reportAll && !*simdBusyTimeTracerFlag {
		return
	}
	router := &simdTaskRouter{tracers: make(map[string]*tracing.BusyTimeTracer)}
	for _, comp := range s.Components() {
		cuComp, ok := comp.(*cu.Comp)
		if !ok || !strings.Contains(comp.Name(), "CU") {
			continue
		}
		for i := 0; i < cuComp.Spec.SIMDCount; i++ {
			name := fmt.Sprintf("%s.SIMD%d", comp.Name(), i)
			tracer := tracing.NewBusyTimeTracer(func(task tasks.Task) bool { return task.Kind == "pipeline" })
			r.simdBusyTimeTracers = append(r.simdBusyTimeTracers, &simdBusyTimeTracer{tracer: tracer, simd: simdName(name)})
			router.tracers[name] = tracer
		}
	}
	s.TaskTracker().Subscribe(router)
}

func (r *reporter) report() {
	r.reportCUTimingSpecs()
	r.reportKernelTime()
	r.reportInstCount()
	r.reportCPIStack()
	r.reportSIMDBusyTime()
	r.reportVectorCounters()
	r.reportCacheLatency()
	r.reportCacheHitRate()
	r.reportTLBHitRate()
	r.reportRDMATransactionCount()
	r.reportDRAMTransactionCount()
	r.reportPageMigration()
	r.reportFrontendStates()
	r.reportSchedulerPopulations()
	r.reportWavefrontStates()
}

// reportPageMigration reports the page-migration statistics of the driver
// when pages can migrate: the policy migrates and the platform has more than
// one GPU.
func (r *reporter) reportPageMigration() {
	for _, c := range r.simulation.Components() {
		d, ok := c.(*driver.Comp)
		if !ok || !d.Spec.PageMigration.Enabled() || len(d.Spec.MigrationAgents) < 2 {
			continue
		}

		for _, m := range pageMigrationMetrics(d.State.PageMigration.Stats) {
			m.Location = d.Name()
			r.dataRecorder.InsertData(tableName, m)
		}
	}
}

func pageMigrationMetrics(s driver.PageMigrationStats) []metric {
	count := func(what string, value uint64) metric {
		return metric{What: what, Value: float64(value), Unit: "count"}
	}
	seconds := func(what string, ps uint64) metric {
		return metric{What: what, Value: secondsOf(timing.VTimeInPicoSec(ps)), Unit: "second"}
	}

	return []metric{
		count("pm_faults", s.Faults),
		count("pm_coalesced_faults", s.CoalescedFaults),
		count("pm_retained_faults", s.RetainedFaults),
		count("pm_deferred_faults", s.DeferredFaults),
		count("pm_notifications", s.Notifications),
		count("pm_coalesced_notifications", s.CoalescedNotifications),
		count("pm_ignored_notifications", s.IgnoredNotifications),
		count("pm_free_frame_notifications", s.FreeFrameNotifications),
		count("pm_throttled_notifications", s.ThrottledNotifications),
		count("pm_queue_full_waits", s.QueueFullWaits),
		count("pm_batches", s.Batches),
		count("pm_windows", s.Windows),
		count("pm_migrations", s.Migrations),
		count("pm_pages_prefetched", s.PagesPrefetched),
		count("pm_pages_migrated", s.PagesMigrated),
		{What: "pm_bytes_migrated", Value: float64(s.BytesMigrated), Unit: "byte"},
		count("pm_frames_retired", s.FramesRetired),
		count("pm_releases", s.Releases),
		count("pm_thrashing_events", s.ThrashingEvents),
		count("pm_thrashing_pages", s.ThrashingPages),
		count("pm_throttles", s.Throttles),
		count("pm_pins", s.Pins),
		count("pm_unpins", s.Unpins),
		seconds("pm_migration_time_sum", s.MigrationTimeSum),
		seconds("pm_copy_time_sum", s.CopyTimeSum),
		seconds("pm_shootdown_time_sum", s.ShootdownTimeSum),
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
		cuFreq := float64(t.cu.(*cu.Comp).Spec.Freq)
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

		for what, count := range t.tracer.byType {
			r.dataRecorder.InsertData(
				tableName,
				metric{
					Location: t.cu.Name(),
					What:     "cu_" + what + "_inst_count",
					Value:    float64(count),
					Unit:     "count",
				},
			)
		}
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
	cu naming.Named,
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
		readHit := tracer.tracer.TagCount("read-hit")
		readMiss := tracer.tracer.TagCount("read-miss")
		readMSHRHit := tracer.tracer.TagCount("read-mshr-hit")
		writeHit := tracer.tracer.TagCount("write-hit")
		writeMiss := tracer.tracer.TagCount("write-miss")
		writeMSHRHit := tracer.tracer.TagCount("write-mshr-hit")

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
		hit := tracer.tracer.TagCount("hit")
		miss := tracer.tracer.TagCount("miss")
		mshrHit := tracer.tracer.TagCount("mshr-hit")

		totalTransaction := hit + miss + mshrHit

		if strings.Contains(tracer.tlb.Name(), ".L1VTLB[") {
			r.dataRecorder.InsertData(tableName, metric{
				Location: tracer.tlb.Name(), What: "l1v_tlb_transactions",
				Value: float64(totalTransaction), Unit: "count",
			})
		}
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

func (r *reporter) reportCUTimingSpecs() {
	for _, component := range r.cuTimingSpecs {
		specJSON, err := json.Marshal(component.Spec)
		if err != nil {
			panic(fmt.Sprintf("cannot serialize CU specification: %v", err))
		}

		r.dataRecorder.InsertData(
			timingSpecTableName,
			cuTimingSpecRecord{
				Location:     component.Name(),
				Architecture: component.Spec.ArchitectureType.String(),
				TimingSpec:   string(specJSON),
			},
		)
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

func (r *reporter) reportFrontendStates() {
	for _, tracker := range r.cuFrontendStates {
		total := tracker.tracker.TotalSamples()
		if total == 0 && tracker.tracker.FetchRequests() == 0 &&
			tracker.tracker.FetchedBytes() == 0 {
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

func (r *reporter) reportSchedulerPopulations() {
	for _, tracker := range r.cuSchedulerPopulations {
		total := tracker.tracker.TotalSamples()
		if total == 0 {
			continue
		}

		r.reportCUSchedulerPopulation(tracker, total)
		r.reportSIMDSchedulerPopulation(tracker, total)
	}

	// SQ_BUSY_CYCLES counts cycles in which the CU has at least one wave in
	// the sequencer (ready or running). The scheduler population tracker
	// already samples that population every cycle.
	for _, tracker := range r.cuSchedulerPopulations {
		busy := tracker.tracker.CUBusyWaveCycles()
		r.recordMetric(tracker.component.Name(),
			"cu_busy_cycles",
			float64(busy),
			"cycle")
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

	for simdID := range tracker.cu.SIMDUnit {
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

func (r *reporter) reportWavefrontStates() {
	for _, tracker := range r.cuWavefrontStates {
		total := tracker.tracker.TotalSamples()
		if total == 0 {
			continue
		}

		r.recordMetric(tracker.cu.Name(),
			"WavefrontState.total_wave_cycles",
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
				"WavefrontState."+state,
				float64(count),
				"wave-cycles")
			r.recordMetric(tracker.cu.Name(),
				"WavefrontStatePct."+state,
				float64(count)/float64(total),
				"ratio")
		}
		if tracker.component != nil {
			m := tracker.component.State.RDNA35LDS.Metrics
			r.recordMetric(tracker.cu.Name(), "LDSMetrics.inst_count", float64(m.Instructions), "instructions")
			r.recordMetric(tracker.cu.Name(), "LDSMetrics.wave32_inst_count", float64(m.Wave32Instructions), "instructions")
			r.recordMetric(tracker.cu.Name(), "LDSMetrics.inst_cycles", float64(m.InstCycles), "cycles")
			r.recordMetric(tracker.cu.Name(), "LDSMetrics.active_cycles", float64(m.ActiveCycles), "cycles")
			r.recordMetric(tracker.cu.Name(), "LDSMetrics.bank_conflict", float64(m.BankConflictCycles), "cycles")
			r.recordMetric(tracker.cu.Name(), "LDSMetrics.unaligned_stall", float64(m.UnalignedStall), "cycles")
			r.recordMetric(tracker.cu.Name(), "LDSMetrics.mem_violations", float64(m.MemViolations), "events")
			vm := tracker.component.State.VectorUnit.RDNA35Metrics
			r.recordMetric(tracker.cu.Name(), "VMemMetrics.bus_active_cycles", float64(vm.BusActiveCycles), "cycles")
			r.recordMetric(tracker.cu.Name(), "VMemMetrics.bus_stall_cycles", float64(vm.BusStallCycles), "cycles")
			r.recordMetric(tracker.cu.Name(), "VMemMetrics.ta_flat_cycles", float64(vm.TAFlatCycles), "cycles")
			r.recordMetric(tracker.cu.Name(), "VMemMetrics.return_bus_cycles", float64(vm.ReturnBusCycles), "cycles")
			r.recordMetric(tracker.cu.Name(), "VMemMetrics.store_bus_cycles", float64(vm.StoreBusCycles), "cycles")
		}
	}
}
