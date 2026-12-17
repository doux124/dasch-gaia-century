SELECT eb.source_id, eb.frequency, eb.reference_time, eb.g_median, eb.g_num_obs, eb.g_skewness,
       eb.derived_primary_ecl_depth, eb.derived_primary_ecl_duration, eb.derived_primary_ecl_phase,
       eb.derived_secondary_ecl_depth, eb.derived_secondary_ecl_duration, eb.derived_secondary_ecl_phase,
       eb.global_ranking, eb.model_type, eb.sample_classification, eb.reduced_chi2,
       a.ra, a.dec, a.pmra, a.pmdec, a.parallax, a.ref_epoch, a.in_gaia_source,
       g.phot_g_mean_mag, g.phot_bp_mean_mag, g.phot_rp_mean_mag, g.ruwe, g.phot_variable_flag
FROM gaiadr4.vari_eclipsing_binary AS eb
JOIN gaiadr4.all_source_astrometry AS a ON a.source_id = eb.source_id
LEFT OUTER JOIN gaiadr4.gaia_source AS g ON g.source_id = eb.source_id
WHERE eb.g_median BETWEEN 8 AND 15.5
  AND (eb.frequency < 0.0333
       OR (eb.derived_primary_ecl_depth > 0.3 AND eb.derived_primary_ecl_duration > 0.05 AND eb.frequency < 0.1))
