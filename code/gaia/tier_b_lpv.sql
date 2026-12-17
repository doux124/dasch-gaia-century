SELECT source_id, model_g_mean_mag, model_bp_mean_mag, model_rp_mean_mag, model_g_amplitude, model_phot_frequency,
       model_phot_frequency_error, model_phot_num_frequencies, model_g_phase, model_reference_time, score_lpv,
       chemical_type, model_g_qr5_residuals
FROM gaiadr4.vari_long_period_variable
WHERE source_id >= {lo} AND source_id < {hi} AND model_g_mean_mag BETWEEN 8 AND 13
