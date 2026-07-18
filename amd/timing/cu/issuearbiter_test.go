package cu

import (
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/sarchlab/mgpusim/v5/amd/insts"
	"github.com/sarchlab/mgpusim/v5/amd/timing/wavefront"
)

var _ = Describe("IssueArbiter", func() {
	var (
		arbiter *IssueArbiter
		wfPools []*WavefrontPool
	)

	BeforeEach(func() {
		arbiter = NewIssueArbiter()
		wfPools = make([]*WavefrontPool, 0, 4)
		for i := 0; i < 4; i++ {
			wfPools = append(wfPools, NewWavefrontPool(10))
		}
	})

	It("should decide which wf to issue", func() {
		wfState := []wavefront.WfState{
			wavefront.WfRunning, wavefront.WfReady, wavefront.WfReady, wavefront.WfReady, wavefront.WfReady,
			wavefront.WfReady, wavefront.WfReady, wavefront.WfReady, wavefront.WfReady, wavefront.WfReady,
		}
		exeUnits := []insts.ExeUnit{
			insts.ExeUnitVALU, insts.ExeUnitScalar, insts.ExeUnitVMem,
			insts.ExeUnitBranch, insts.ExeUnitLDS, insts.ExeUnitSpecial,
			insts.ExeUnitVALU, insts.ExeUnitBranch, insts.ExeUnitVALU,
			insts.ExeUnitVMem,
		}
		wfs := make([]*wavefront.Wavefront, 0)

		for i := 0; i < len(wfState); i++ {
			wf := new(wavefront.Wavefront)
			wf.State = wfState[i]
			wf.InstToIssue = wavefront.NewInst(insts.NewInst())
			wf.InstToIssue.ExeUnit = exeUnits[i]
			wfs = append(wfs, wf)
			wfPools[0].AddWf(wf)

			if i == 3 || i == 6 {
				wf.InstToIssue = nil
			}
		}

		issueCandidate := arbiter.Arbitrate(wfPools)

		Expect(len(issueCandidate)).To(Equal(6))
		Expect(issueCandidate).NotTo(ContainElement(BeIdenticalTo(wfs[0])))
		Expect(issueCandidate).To(ContainElement(BeIdenticalTo(wfs[1])))
		Expect(issueCandidate).To(ContainElement(BeIdenticalTo(wfs[2])))
		Expect(issueCandidate).NotTo(ContainElement(BeIdenticalTo(wfs[3])))
		Expect(issueCandidate).To(ContainElement(BeIdenticalTo(wfs[4])))
		Expect(issueCandidate).To(ContainElement(BeIdenticalTo(wfs[5])))
		Expect(issueCandidate).NotTo(ContainElement(BeIdenticalTo(wfs[6])))
		Expect(issueCandidate).To(ContainElement(BeIdenticalTo(wfs[7])))
		Expect(issueCandidate).To(ContainElement(BeIdenticalTo(wfs[8])))
		Expect(issueCandidate).NotTo(ContainElement(BeIdenticalTo(wfs[9])))
	})

	It("should issue from all SIMDs with wavefronts", func() {
		// Put a VALU wavefront in SIMD 0
		wf0 := new(wavefront.Wavefront)
		wf0.State = wavefront.WfReady
		wf0.InstToIssue = wavefront.NewInst(insts.NewInst())
		wf0.InstToIssue.ExeUnit = insts.ExeUnitVALU
		wfPools[0].AddWf(wf0)

		// Put a Scalar wavefront in SIMD 1
		wf1 := new(wavefront.Wavefront)
		wf1.State = wavefront.WfReady
		wf1.InstToIssue = wavefront.NewInst(insts.NewInst())
		wf1.InstToIssue.ExeUnit = insts.ExeUnitScalar
		wfPools[1].AddWf(wf1)

		// Put a VMem wavefront in SIMD 2
		wf2 := new(wavefront.Wavefront)
		wf2.State = wavefront.WfReady
		wf2.InstToIssue = wavefront.NewInst(insts.NewInst())
		wf2.InstToIssue.ExeUnit = insts.ExeUnitVMem
		wfPools[2].AddWf(wf2)

		// Put a Branch wavefront in SIMD 3
		wf3 := new(wavefront.Wavefront)
		wf3.State = wavefront.WfReady
		wf3.InstToIssue = wavefront.NewInst(insts.NewInst())
		wf3.InstToIssue.ExeUnit = insts.ExeUnitBranch
		wfPools[3].AddWf(wf3)

		issueCandidate := arbiter.Arbitrate(wfPools)

		// All 4 wavefronts from all 4 SIMDs should be returned
		Expect(len(issueCandidate)).To(Equal(4))
		Expect(issueCandidate).To(ContainElement(BeIdenticalTo(wf0)))
		Expect(issueCandidate).To(ContainElement(BeIdenticalTo(wf1)))
		Expect(issueCandidate).To(ContainElement(BeIdenticalTo(wf2)))
		Expect(issueCandidate).To(ContainElement(BeIdenticalTo(wf3)))
	})

	It("should prefer higher priority waves within one SIMD", func() {
		low := new(wavefront.Wavefront)
		low.State = wavefront.WfReady
		low.UserPriority = 0
		low.InstToIssue = wavefront.NewInst(insts.NewInst())
		low.InstToIssue.ExeUnit = insts.ExeUnitVALU
		wfPools[0].AddWf(low)

		high := new(wavefront.Wavefront)
		high.State = wavefront.WfReady
		high.UserPriority = 3
		high.InstToIssue = wavefront.NewInst(insts.NewInst())
		high.InstToIssue.ExeUnit = insts.ExeUnitVALU
		wfPools[0].AddWf(high)

		issueCandidate := arbiter.Arbitrate(wfPools)

		Expect(issueCandidate).To(HaveLen(1))
		Expect(issueCandidate[0]).To(BeIdenticalTo(high))
	})

	It("should lock issue arbitration to a clause wave", func() {
		clauseWave := new(wavefront.Wavefront)
		clauseWave.State = wavefront.WfReady
		clauseWave.PendingClauseLength = 2
		clauseWave.InstToIssue = wavefront.NewInst(insts.NewInst())
		clauseWave.InstToIssue.ExeUnit = insts.ExeUnitVALU
		wfPools[0].AddWf(clauseWave)

		other := new(wavefront.Wavefront)
		other.State = wavefront.WfReady
		other.InstToIssue = wavefront.NewInst(insts.NewInst())
		other.InstToIssue.ExeUnit = insts.ExeUnitScalar
		wfPools[1].AddWf(other)

		issueCandidate := arbiter.Arbitrate(wfPools)

		Expect(issueCandidate).To(HaveLen(1))
		Expect(issueCandidate[0]).To(BeIdenticalTo(clauseWave))
	})

	It("should block other waves while a clause wave is not issuable", func() {
		clauseWave := new(wavefront.Wavefront)
		clauseWave.State = wavefront.WfRunning
		clauseWave.ActiveClauseLength = 2
		clauseWave.ActiveClauseExeUnit = insts.ExeUnitVALU
		wfPools[0].AddWf(clauseWave)

		other := new(wavefront.Wavefront)
		other.State = wavefront.WfReady
		other.InstToIssue = wavefront.NewInst(insts.NewInst())
		other.InstToIssue.ExeUnit = insts.ExeUnitScalar
		wfPools[1].AddWf(other)

		issueCandidate := arbiter.Arbitrate(wfPools)

		Expect(issueCandidate).To(BeEmpty())
	})

	It("should block waves delayed by s_delay_alu", func() {
		wf := new(wavefront.Wavefront)
		wf.State = wavefront.WfReady
		wf.InstToIssue = wavefront.NewInst(insts.NewInst())
		wf.InstToIssue.ExeUnit = insts.ExeUnitVALU
		wf.DelayALURules = []wavefront.DelayALURule{{InstructionOffset: 0, ReadyCycle: 1}}
		wfPools[0].AddWf(wf)

		issueCandidate := arbiter.Arbitrate(wfPools)

		Expect(issueCandidate).To(BeEmpty())
	})

})
