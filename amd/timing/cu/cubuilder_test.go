package cu

import (
	"encoding/json"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/sarchlab/akita/v5/messaging"
	"github.com/sarchlab/akita/v5/modeling"
	"github.com/sarchlab/akita/v5/timing"
	"github.com/sarchlab/mgpusim/v5/amd/arch"
)

var _ = Describe("Builder", func() {
	It("should checkpoint a nested timing profile", func() {
		spec := SpecForArchitecture(arch.RDNA35)
		Expect(modeling.ValidateSpec(spec)).To(Succeed())

		data, err := json.Marshal(spec)
		Expect(err).NotTo(HaveOccurred())

		var restored Spec
		Expect(json.Unmarshal(data, &restored)).To(Succeed())
		Expect(restored).To(Equal(spec))
	})

	It("should keep gfx1151 timing features out of the GCN3 profile", func() {
		gcnTiming := TimingSpecForArchitecture(arch.GCN3)
		Expect(gcnTiming.Scoreboard.Enabled).To(BeFalse())
		Expect(gcnTiming.Branch.FastWriteback).To(BeFalse())
		Expect(gcnTiming.VectorMemory.EnableGlobalLoadB128HotReload).To(BeFalse())
		Expect(gcnTiming.VectorMemory.EnableGlobalLoadB128PeerModel).To(BeFalse())

		rdnaTiming := TimingSpecForArchitecture(arch.RDNA35)
		Expect(rdnaTiming.Scoreboard.Enabled).To(BeTrue())
		Expect(rdnaTiming.Branch.FastWriteback).To(BeTrue())
		Expect(rdnaTiming.VectorMemory.EnableGlobalLoadB128HotReload).To(BeTrue())
		Expect(rdnaTiming.VectorMemory.EnableGlobalLoadB128PeerModel).To(BeTrue())
	})

	It("should build a fully equipped compute unit", func() {
		engine := timing.NewSerialEngine()
		reg := modeling.NewStandaloneRegistrar(engine)

		comp := MakeBuilder().
			WithRegistrar(reg).
			WithSpec(DefaultSpec()).
			Build("GPU.CU")

		cuMW := MiddlewareOf(comp)

		Expect(cuMW.Scheduler).NotTo(BeNil())
		Expect(cuMW.BranchUnit).NotTo(BeNil())
		Expect(cuMW.ScalarUnit).NotTo(BeNil())
		Expect(cuMW.ScalarDecoder).NotTo(BeNil())
		Expect(cuMW.VectorDecoder).NotTo(BeNil())
		Expect(cuMW.LDSDecoder).NotTo(BeNil())
		Expect(cuMW.LDSUnit).NotTo(BeNil())
		Expect(cuMW.VectorMemDecoder).NotTo(BeNil())
		Expect(cuMW.VectorMemUnit).NotTo(BeNil())
		Expect(cuMW.SIMDUnit).To(HaveLen(4))
		Expect(cuMW.VRegFile).To(HaveLen(4))
		Expect(cuMW.SRegFile).NotTo(BeNil())
		Expect(cuMW.WfPools).To(HaveLen(4))
		Expect(cuMW.WfDispatcher).NotTo(BeNil())
		Expect(cuMW.Decoder).NotTo(BeNil())

		Expect(comp.Resources().Decoder).NotTo(BeNil())
		Expect(comp.Resources().ALU).NotTo(BeNil())

		// All five ports must be declared so external code can assign them.
		for _, portName := range []string{
			DispatchPortName, CtrlPortName,
			InstMemPortName, ScalarMemPortName, VectorMemPortName,
		} {
			p := messaging.NewPort(comp, 4, 4, "GPU.CU."+portName)
			Expect(func() { comp.AssignPort(portName, p) }).NotTo(Panic())
		}

		view := DispatcherView{CU: comp}
		Expect(view.WfPoolSizes()).To(Equal([]int{10, 10, 10, 10}))
		Expect(view.VRegCounts()).To(
			Equal([]int{16384, 16384, 16384, 16384}))
		Expect(view.SRegCount()).To(Equal(3200))
		Expect(view.LDSBytes()).To(Equal(64 * 1024))
		Expect(view.DispatchingPort()).To(
			Equal(messaging.RemotePort("GPU.CU.Top")))
		Expect(view.ControlPort()).To(
			Equal(messaging.RemotePort("GPU.CU.Ctrl")))
	})
})
