SELECT source_id, median_mag_g_fov, min_mag_g_fov, max_mag_g_fov, range_mag_g_fov,
       skewness_mag_g_fov, kurtosis_mag_g_fov, std_dev_mag_g_fov, mad_mag_g_fov, abbe_mag_g_fov,
       outlier_median_g_fov, num_selected_g_fov, time_duration_g_fov,
       median_mag_gccd, max_mag_gccd, skewness_mag_gccd, num_selected_gccd,
       skewness_mag_bp, range_mag_bp, skewness_mag_rp, range_mag_rp,
       in_vari_classifier_result, in_vari_short_timescale, in_vari_yso, in_vari_rotation_modulation,
       in_vari_microlensing, in_vari_agn
FROM gaiadr4.vari_summary
WHERE source_id >= {lo} AND source_id < {hi}
  AND in_vari_eclipsing_binary = 'false' AND in_vari_long_period_variable = 'false'
  AND median_mag_g_fov BETWEEN 8 AND 15 AND num_selected_g_fov >= 40
  AND skewness_mag_g_fov > 2 AND max_mag_g_fov - median_mag_g_fov > 0.3
