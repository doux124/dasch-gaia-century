SELECT source_id, ra, dec, pmra, pmdec, phot_g_mean_mag, phot_bp_mean_mag, bp_rp, phot_variable_score, ruwe
FROM gaiadr4.gaia_source
WHERE random_index >= {lo} AND random_index < {hi}
  AND phot_variable_flag = 'NON_VARIABLE'
  AND phot_bp_mean_mag BETWEEN 8 AND 18
  AND ruwe < 1.4
  AND ipd_frac_multi_peak <= 2
