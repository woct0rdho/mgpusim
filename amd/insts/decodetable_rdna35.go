package insts

//nolint:funlen
func (d *Disassembler) applyRDNA35DecodeTableOverrides() {
	// RDNA3.5 uses a different SOPP opcode numbering than the legacy GCN table.
	// Add the emitted subset needed by the current gfx1151 kernels.
	d.addRDNA35InstType(&InstType{"s_and_b32", 22, FormatTable[SOP2], 0, ExeUnitScalar, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_and_not1_b32", 34, FormatTable[SOP2], 0, ExeUnitScalar, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_lshl_b32", 8, FormatTable[SOP2], 0, ExeUnitScalar, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_lshl_b64", 9, FormatTable[SOP2], 0, ExeUnitScalar, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_lshr_b32", 10, FormatTable[SOP2], 0, ExeUnitScalar, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_lshr_b64", 11, FormatTable[SOP2], 0, ExeUnitScalar, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_ashr_i32", 12, FormatTable[SOP2], 0, ExeUnitScalar, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_or_b32", 24, FormatTable[SOP2], 0, ExeUnitScalar, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_xor_b32", 26, FormatTable[SOP2], 0, ExeUnitScalar, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_mul_i32", 44, FormatTable[SOP2], 0, ExeUnitScalar, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_mul_hi_u32", 45, FormatTable[SOP2], 0, ExeUnitScalar, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_cselect_b32", 48, FormatTable[SOP2], 0, ExeUnitScalar, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_clause", 5, FormatTable[SOPP], 0, ExeUnitSpecial, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_delay_alu", 7, FormatTable[SOPP], 0, ExeUnitSpecial, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_waitcnt", 9, FormatTable[SOPP], 0, ExeUnitSpecial, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_branch", 32, FormatTable[SOPP], 0, ExeUnitBranch, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_cbranch_scc0", 33, FormatTable[SOPP], 0, ExeUnitBranch, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_cbranch_scc1", 34, FormatTable[SOPP], 0, ExeUnitBranch, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_cbranch_vccz", 35, FormatTable[SOPP], 0, ExeUnitBranch, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_cbranch_vccnz", 36, FormatTable[SOPP], 0, ExeUnitBranch, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_cbranch_execz", 37, FormatTable[SOPP], 0, ExeUnitBranch, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_cbranch_execnz", 38, FormatTable[SOPP], 0, ExeUnitBranch, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_endpgm", 48, FormatTable[SOPP], 0, ExeUnitSpecial, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_setprio", 53, FormatTable[SOPP], 0, ExeUnitSpecial, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_sendmsg", 54, FormatTable[SOPP], 0, ExeUnitSpecial, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_barrier", 61, FormatTable[SOPP], 0, ExeUnitSpecial, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_waitcnt_vscnt", 24, FormatTable[SOPK], 0, ExeUnitSpecial, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_waitcnt_vmcnt", 25, FormatTable[SOPK], 0, ExeUnitSpecial, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_waitcnt_expcnt", 26, FormatTable[SOPK], 0, ExeUnitSpecial, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_waitcnt_lgkmcnt", 27, FormatTable[SOPK], 0, ExeUnitSpecial, 32, 32, 32, 0, 0})

	// Minimal MUBUF subset currently emitted by the FP16 gfx1151 kernel.
	d.addRDNA35InstType(&InstType{"buffer_gl0_inv", 43, FormatTable[MUBUF], 0, ExeUnitSpecial, 0, 0, 0, 0, 0})
	d.addRDNA35InstType(&InstType{"s_and_saveexec_b32", 32, FormatTable[SOP1], 0, ExeUnitScalar, 32, 32, 0, 0, 0})
	d.addRDNA35InstType(&InstType{"s_or_saveexec_b32", 33, FormatTable[SOP1], 0, ExeUnitScalar, 32, 32, 0, 0, 0})
	d.addRDNA35InstType(&InstType{"s_xor_saveexec_b32", 34, FormatTable[SOP1], 0, ExeUnitScalar, 32, 32, 0, 0, 0})
	d.addRDNA35InstType(&InstType{"s_andn2_saveexec_b32", 35, FormatTable[SOP1], 0, ExeUnitScalar, 32, 32, 0, 0, 0})
	d.addRDNA35InstType(&InstType{"s_orn2_saveexec_b32", 36, FormatTable[SOP1], 0, ExeUnitScalar, 32, 32, 0, 0, 0})
	d.addRDNA35InstType(&InstType{"s_nand_saveexec_b32", 37, FormatTable[SOP1], 0, ExeUnitScalar, 32, 32, 0, 0, 0})
	d.addRDNA35InstType(&InstType{"s_nor_saveexec_b32", 38, FormatTable[SOP1], 0, ExeUnitScalar, 32, 32, 0, 0, 0})
	d.addRDNA35InstType(&InstType{"s_xnor_saveexec_b32", 39, FormatTable[SOP1], 0, ExeUnitScalar, 32, 32, 0, 0, 0})
	d.addRDNA35InstType(&InstType{"flat_store_b32", 26, FormatTable[FLAT], 0, ExeUnitVMem, 0, 32, 0, 0, 0})
	d.addRDNA35InstType(&InstType{"flat_store_b64", 27, FormatTable[FLAT], 0, ExeUnitVMem, 0, 64, 0, 0, 0})
	d.addRDNA35InstType(&InstType{"flat_load_b128", 23, FormatTable[FLAT], 0, ExeUnitVMem, 128, 0, 0, 0, 0})
	d.addRDNA35InstType(&InstType{"flat_store_b128", 29, FormatTable[FLAT], 0, ExeUnitVMem, 0, 128, 0, 0, 0})

	// Minimal RDNA3.5 SMEM subset currently emitted by the FP16 gfx1151 kernel.
	d.addRDNA35InstType(&InstType{"s_load_b128", 2, FormatTable[SMEM], 0, ExeUnitScalar, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"s_load_b256", 3, FormatTable[SMEM], 0, ExeUnitScalar, 32, 32, 32, 0, 0})

	// Minimal RDNA3.5 DS subset currently emitted by the FP16 gfx1151 kernel.
	d.addRDNA35InstType(&InstType{"ds_store_b16", 62, FormatTable[DS], 0, ExeUnitLDS, 0, 16, 0, 0, 0})
	d.addRDNA35InstType(&InstType{"ds_store_b16_d16_hi", 66, FormatTable[DS], 0, ExeUnitLDS, 0, 16, 0, 0, 0})
	d.addRDNA35InstType(&InstType{"ds_store_b128", 190, FormatTable[DS], 0, ExeUnitLDS, 0, 128, 0, 0, 0})
	d.addRDNA35InstType(&InstType{"ds_load_b128", 254, FormatTable[DS], 0, ExeUnitLDS, 128, 0, 0, 0, 0})

	// Minimal RDNA3.5 VOP2 subset currently emitted before the first global load.
	d.addRDNA35InstType(&InstType{"v_add_f32_e32", 3, FormatTable[VOP2], 0, ExeUnitVALU, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"v_sub_f32_e32", 4, FormatTable[VOP2], 0, ExeUnitVALU, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"v_subrev_f32_e32", 5, FormatTable[VOP2], 0, ExeUnitVALU, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"v_mul_f32_e32", 8, FormatTable[VOP2], 0, ExeUnitVALU, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"v_mul_i32_i24_e32", 9, FormatTable[VOP2], 0, ExeUnitVALU, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"v_lshlrev_b32_e32", 24, FormatTable[VOP2], 0, ExeUnitVALU, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"v_lshrrev_b32_e32", 25, FormatTable[VOP2], 0, ExeUnitVALU, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"v_ashrrev_i32_e32", 26, FormatTable[VOP2], 0, ExeUnitVALU, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"v_and_b32_e32", 27, FormatTable[VOP2], 0, ExeUnitVALU, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"v_or_b32_e32", 28, FormatTable[VOP2], 0, ExeUnitVALU, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"v_add_nc_u32_e32", 37, FormatTable[VOP2], 0, ExeUnitVALU, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"v_mov_b16_e32", 28, FormatTable[VOP1], 0, ExeUnitVALU, 32, 32, 32, 0, 0})

	// Minimal RDNA3.5 VOP3/VOP3SD subset currently emitted before the first VOPD block.
	d.addRDNA35InstType(&InstType{"v_cmpx_eq_u32_e32", 0xCA, FormatTable[VOPC], 0, ExeUnitVALU, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"v_cndmask_b32_e64", 257, FormatTable[VOP3a], 0, ExeUnitVALU, 32, 32, 32, 32, 0})
	d.addRDNA35InstType(&InstType{"v_mov_b16_e64", 412, FormatTable[VOP3a], 0, ExeUnitVALU, 32, 32, 0, 0, 0})
	d.addRDNA35InstType(&InstType{"v_cvt_f16_f32", 394, FormatTable[VOP3a], 0, ExeUnitVALU, 32, 32, 0, 0, 0})
	d.addRDNA35InstType(&InstType{"v_cmp_eq_u32_e64", 74, FormatTable[VOP3a], 0, ExeUnitVALU, 32, 32, 32, 0, 64})
	d.addRDNA35InstType(&InstType{"v_cmp_gt_u32_e64", 76, FormatTable[VOP3a], 0, ExeUnitVALU, 32, 32, 32, 0, 64})
	d.addRDNA35InstType(&InstType{"v_bfe_u32", 528, FormatTable[VOP3a], 0, ExeUnitVALU, 32, 32, 32, 32, 0})
	d.addRDNA35InstType(&InstType{"v_bfe_i32", 529, FormatTable[VOP3a], 0, ExeUnitVALU, 32, 32, 32, 32, 0})
	d.addRDNA35InstType(&InstType{"v_perm_b32", 580, FormatTable[VOP3a], 0, ExeUnitVALU, 32, 32, 32, 32, 0})
	d.addRDNA35InstType(&InstType{"v_lshl_add_u32", 582, FormatTable[VOP3a], 0, ExeUnitVALU, 32, 32, 32, 32, 0})
	d.addRDNA35InstType(&InstType{"v_add_lshl_u32", 583, FormatTable[VOP3a], 0, ExeUnitVALU, 32, 32, 32, 32, 0})
	d.addRDNA35InstType(&InstType{"v_mad_i32_i24", 522, FormatTable[VOP3a], 0, ExeUnitVALU, 32, 32, 32, 32, 0})
	d.addRDNA35InstType(&InstType{"v_add3_u32", 597, FormatTable[VOP3a], 0, ExeUnitVALU, 32, 32, 32, 32, 0})
	d.addRDNA35InstType(&InstType{"v_lshl_or_b32", 598, FormatTable[VOP3a], 0, ExeUnitVALU, 32, 32, 32, 32, 0})
	d.addRDNA35InstType(&InstType{"v_and_or_b32", 599, FormatTable[VOP3a], 0, ExeUnitVALU, 32, 32, 32, 32, 0})
	d.addRDNA35InstType(&InstType{"v_or3_b32", 600, FormatTable[VOP3a], 0, ExeUnitVALU, 32, 32, 32, 32, 0})
	d.addRDNA35InstType(&InstType{"v_mul_lo_u32", 812, FormatTable[VOP3a], 0, ExeUnitVALU, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{"v_lshlrev_b64", 828, FormatTable[VOP3a], 0, ExeUnitVALU, 64, 64, 64, 0, 0})
	d.addRDNA35InstType(&InstType{"v_pk_add_f16", 15, FormatTable[VOP3P], 0, ExeUnitVALU, 32, 32, 32, 0, 0})
	d.addRDNA35InstType(&InstType{
		"v_wmma_f32_16x16x16_f16", 64, FormatTable[VOP3P],
		0, ExeUnitVALU, 256, 256, 256, 256, 0,
	})
	d.addRDNA35InstType(&InstType{"v_add_co_ci_u32_e64", 288, FormatTable[VOP3b], 0, ExeUnitVALU, 32, 32, 32, 32, 32})
	d.addRDNA35InstType(&InstType{"v_mad_u64_u32", 766, FormatTable[VOP3b], 0, ExeUnitVALU, 64, 32, 32, 64, 32})
	d.addRDNA35InstType(&InstType{"v_add_co_u32", 768, FormatTable[VOP3b], 0, ExeUnitVALU, 32, 32, 32, 0, 32})
}
