SELECT a.source_id, a.ra, a.dec, a.pmra, a.pmdec, a.parallax, a.ref_epoch, a.in_gaia_source,
       g.phot_g_mean_mag, g.phot_bp_mean_mag, g.phot_rp_mean_mag, g.ruwe, g.phot_variable_flag
FROM gaiadr4.all_source_astrometry AS a
LEFT OUTER JOIN gaiadr4.gaia_source AS g ON g.source_id = a.source_id
WHERE a.source_id IN ({ids})
