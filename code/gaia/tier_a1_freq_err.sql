SELECT eb.source_id, eb.frequency, eb.frequency_error, eb.num_model_parameters
FROM gaiadr4.vari_eclipsing_binary AS eb
WHERE eb.g_median BETWEEN 8 AND 15.5
  AND (eb.frequency < 0.0333
       OR (eb.derived_primary_ecl_depth > 0.3 AND eb.derived_primary_ecl_duration > 0.05 AND eb.frequency < 0.1))
