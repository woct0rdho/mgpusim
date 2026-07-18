package cu

import (
	"fmt"

	"github.com/sarchlab/akita/v5/mem/memprotocol"
	"github.com/sarchlab/akita/v5/modeling"
	"github.com/sarchlab/akita/v5/queueing"
	"github.com/sarchlab/akita/v5/timing"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
	"github.com/sarchlab/mgpusim/v5/amd/emu/gcn3"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
)

var defaultSpec = Spec{
	Freq:                      1 * timing.GHz,
	ArchitectureType:          arch.GCN3,
	SIMDCount:                 4,
	WfPoolSize:                10,
	VGPRCounts:                []int{16384, 16384, 16384, 16384},
	SGPRCount:                 3200,
	LDSBytes:                  64 * 1024,
	SGPRAllocationGranularity: 16,
	VGPRAllocationGranularity: 4,
	LDSAllocationGranularity:  256,
	WavefrontSize:             64,
	Log2CachelineSize:         6,
	Timing:                    TimingSpecForArchitecture(arch.GCN3),
}

// DefaultSpec returns a copy of the default compute-unit configuration.
// Callers obtain it, tweak the fields they care about, and pass it to
// WithSpec.
func DefaultSpec() Spec {
	spec := defaultSpec
	spec.VGPRCounts = append([]int(nil), defaultSpec.VGPRCounts...)
	return spec
}

// SpecForArchitecture returns the default CU configuration for an architecture.
func SpecForArchitecture(archType arch.Type) Spec {
	spec := DefaultSpec()
	cfg := arch.ConfigForType(archType)
	spec.ArchitectureType = archType
	spec.SIMDCount = cfg.TimingSIMDCountPerCU
	spec.WfPoolSize = cfg.TimingWfPoolSize
	spec.VGPRCounts = cfg.TimingVRegCounts()
	spec.SGPRCount = cfg.TimingSGPRCountPerCU
	spec.LDSBytes = cfg.LDSSize
	spec.SGPRAllocationGranularity = cfg.TimingSGPRAllocationGranularity
	spec.VGPRAllocationGranularity = cfg.TimingVGPRAllocationGranularity
	spec.LDSAllocationGranularity = cfg.TimingLDSAllocationGranularity
	spec.MaxLDSPerWorkGroup = cfg.TimingMaxLDSPerWorkGroup
	spec.MaxBarrierWorkGroups = cfg.TimingMaxBarrierWorkGroups
	spec.SingleWaveWGBypassBarrier = cfg.TimingSingleWaveWGBypassBarrier
	spec.WavefrontSize = cfg.WavefrontSize
	spec.Timing = TimingSpecForArchitecture(archType)
	return spec
}

// A Builder can construct a fully functional Compute Unit. Configuration is
// supplied as a whole through WithSpec; shared references (decoder, ALU,
// vector memory address mapper) through WithResources; wiring through
// WithRegistrar. The component declares its "Top", "Ctrl", "InstMem",
// "ScalarMem", and "VectorMem" ports; the port instances are supplied
// externally after Build with AssignPort. The destinations of instruction
// and scalar memory accesses are set after Build through comp.State.InstMem
// and comp.State.ScalarMem.
type Builder struct {
	spec      Spec
	resources Resources
	registrar modeling.Registrar
}

// MakeBuilder returns a builder seeded with the default spec.
func MakeBuilder() Builder {
	return Builder{spec: DefaultSpec()}
}

// WithRegistrar wires the builder to a registrar (a *simulation.Simulation
// in platform assembly, or modeling.NewStandaloneRegistrar(engine) in
// isolated tests).
func (b Builder) WithRegistrar(reg modeling.Registrar) Builder {
	b.registrar = reg
	return b
}

// WithSpec sets the entire configuration. Start from DefaultSpec() and tweak.
func (b Builder) WithSpec(spec Spec) Builder {
	b.spec = spec
	return b
}

// WithResources sets the shared references of the compute unit. Decoder and
// ALU default to insts.NewDisassembler() and gcn3.NewALU(nil) when left nil.
func (b Builder) WithResources(resources Resources) Builder {
	b.resources = resources
	return b
}

// Build returns a newly constructed compute unit according to the
// configuration.
func (b Builder) Build(name string) *Comp {
	if b.registrar == nil {
		panic("cu: WithRegistrar is required")
	}

	b.mustHaveValidSpec()
	b.fillResourceDefaults()

	comp := modeling.NewBuilder[Spec, State, Resources]().
		WithEngine(b.registrar.GetEngine()).
		WithFreq(b.spec.Freq).
		WithSpec(b.spec).
		WithResources(b.resources).
		Build(name)
	comp.State = State{}

	cuMW := &ComputeUnit{
		comp:                  comp,
		engine:                b.registrar.GetEngine(),
		wfCompletionHandlerID: name + ".WfCompletion",
		Decoder:               b.resources.Decoder,
		wftime:                make(map[uint64]timing.VTimeInPicoSec),
	}
	cuMW.WfDispatcher = NewWfDispatcher(cuMW)

	for i := 0; i < b.spec.SIMDCount; i++ {
		cuMW.WfPools = append(cuMW.WfPools, NewWavefrontPool(b.spec.WfPoolSize))
	}

	b.equipScheduler(cuMW)
	b.equipScalarUnits(cuMW)
	b.equipSIMDUnits(cuMW, name)
	b.equipLDSUnit(cuMW)
	b.equipVectorMemoryUnit(cuMW, name)
	b.equipRegisterFiles(cuMW)

	comp.AddMiddleware(cuMW)

	comp.DeclarePort(DispatchPortName)
	comp.DeclarePort(CtrlPortName)
	comp.DeclarePort(InstMemPortName, memprotocol.Requester)
	comp.DeclarePort(ScalarMemPortName, memprotocol.Requester)
	comp.DeclarePort(VectorMemPortName, memprotocol.Requester)

	if hr, ok := b.registrar.GetEngine().(timing.HandlerRegistrar); ok {
		hr.RegisterHandler(cuMW.wfCompletionHandlerID, cuMW)
	}

	b.registrar.RegisterComponent(comp)

	return comp
}

func (b *Builder) mustHaveValidSpec() {
	if len(b.spec.VGPRCounts) != b.spec.SIMDCount {
		panic("cu: VGPRCounts must have a length that equals to the SIMDCount")
	}

	b.spec.Timing.mustBeValid()
}

func (b *Builder) fillResourceDefaults() {
	if b.resources.Decoder == nil {
		disassembler := insts.NewDisassembler()
		disassembler.SetArchitecture(b.spec.ArchitectureType)
		b.resources.Decoder = disassembler
	}

	if b.resources.ALU == nil {
		b.resources.ALU = gcn3.NewALU(nil)
	}
}

func (b *Builder) equipScheduler(cu *ComputeUnit) {
	fetchArbitor := new(FetchArbiter)
	fetchArbitor.InstBufByteSize = b.spec.Timing.Frontend.InstructionBufferByteSize
	issueArbitor := new(IssueArbiter)
	issueArbitor.cu = cu
	cu.Scheduler = NewScheduler(cu, fetchArbitor, issueArbitor)
}

func (b *Builder) equipScalarUnits(cu *ComputeUnit) {
	cu.BranchUnit = NewBranchUnit(cu, b.resources.ALU)

	scalarDecoder := NewDecodeUnit(cu)
	scalarDecoder.stage = "decode_scalar"
	cu.ScalarDecoder = scalarDecoder
	scalarUnit := NewScalarUnit(cu, b.resources.ALU)
	scalarUnit.log2CachelineSize = b.spec.Log2CachelineSize
	cu.ScalarUnit = scalarUnit
	for i := 0; i < b.spec.SIMDCount; i++ {
		scalarDecoder.AddExecutionUnit(scalarUnit)
	}
}

func (b *Builder) equipSIMDUnits(cu *ComputeUnit, name string) {
	vectorDecoder := NewDecodeUnit(cu)
	vectorDecoder.stage = "decode_vector"
	cu.VectorDecoder = vectorDecoder
	for i := 0; i < b.spec.SIMDCount; i++ {
		simdName := fmt.Sprintf(name+".SIMD%d", i)
		simdUnit := NewSIMDUnit(cu, simdName, b.resources.ALU)
		vectorDecoder.AddExecutionUnit(simdUnit)
		cu.SIMDUnit = append(cu.SIMDUnit, simdUnit)
	}
}

func (b *Builder) equipLDSUnit(cu *ComputeUnit) {
	ldsDecoder := NewDecodeUnit(cu)
	ldsDecoder.stage = "decode_lds"
	cu.LDSDecoder = ldsDecoder

	ldsUnit := NewLDSUnit(cu, b.resources.ALU)
	cu.LDSUnit = ldsUnit

	for i := 0; i < b.spec.SIMDCount; i++ {
		ldsDecoder.AddExecutionUnit(ldsUnit)
	}
}

func (b *Builder) equipVectorMemoryUnit(cu *ComputeUnit, name string) {
	vectorMemDecoder := NewDecodeUnit(cu)
	vectorMemDecoder.stage = "decode_vmem"
	cu.VectorMemDecoder = vectorMemDecoder

	coalescer := &defaultCoalescer{
		log2CacheLineSize: b.spec.Log2CachelineSize,
	}
	vectorMemoryUnit := NewVectorMemoryUnit(cu, coalescer)
	cu.VectorMemUnit = vectorMemoryUnit

	vmemTiming := b.spec.Timing.VectorMemory
	postInstructionBufferSize :=
		vmemTiming.PostInstructionBufferPerSIMD * b.spec.SIMDCount
	vectorMemoryUnit.postInstructionPipelineBuffer =
		queueing.NewBuffer[vectorMemInst](
			name+".VectorMemoryUnit.PostInstPipelineBuffer",
			postInstructionBufferSize)
	vectorMemoryUnit.instructionPipeline = queueing.NewPipeline[vectorMemInst](
		b.spec.SIMDCount, vmemTiming.InstructionPipelineStages)
	vectorMemoryUnit.postTransactionPipelineBuffer =
		queueing.NewBuffer[VectorMemAccessInfo](
			name+".VectorMemoryUnit.PostTransPipelineBuffer",
			vmemTiming.PostTransactionBufferSize)
	vectorMemoryUnit.transactionPipeline =
		queueing.NewPipeline[VectorMemAccessInfo](
			vmemTiming.TransactionPipelineWidth,
			vmemTiming.TransactionPipelineStages)

	for i := 0; i < b.spec.SIMDCount; i++ {
		vectorMemDecoder.AddExecutionUnit(vectorMemoryUnit)
	}
}

func (b *Builder) equipRegisterFiles(cu *ComputeUnit) {
	sRegFile := NewSimpleRegisterFile(uint64(b.spec.SGPRCount*4), 0)
	cu.SRegFile = sRegFile

	for i := 0; i < b.spec.SIMDCount; i++ {
		byteSizePerLane := b.spec.VGPRCounts[i] * 4 / b.spec.WavefrontSize
		vRegFile := NewSimpleRegisterFile(
			uint64(b.spec.VGPRCounts[i]*4),
			byteSizePerLane,
		)
		cu.VRegFile = append(cu.VRegFile, vRegFile)
	}
}
