import argparse
import glob
import os
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from make_dasch_targets import to_j2000

HOME = pathlib.Path.home() / "r1-gaia-data"
GAIA = HOME / "gaia_dr4"
DASCH = HOME / "dasch"
TIERS = [
    ("A2", "tier_a2_2026-12-02.csv", "tier_a2_pos_2026-12-02.parquet"),
    ("A1", "tier_a1_2026-12-02.csv", "tier_a1_2026-12-02.parquet"),
    ("B", "tier_b_2026-12-02.csv", "tier_b_pos_2026-12-02.parquet"),
]
R_MAIN, R_WIDE, R_MIN = 30.0, 60.0, 2.0
DBP_MAIN, DBP_WIDE, DCOL, RED = 0.5, 0.75, 0.3, 2.5


def unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def chord(arcmin):
    return 2 * np.sin(np.radians(arcmin / 60.0) / 2)


def load_targets(summary, min_good):
    sm = pd.read_parquet(summary)
    ok = set(sm.loc[sm.n_det_good >= min_good, "id"])
    parts = []
    for tier, lst, tab in TIERS:
        t = pd.read_csv(DASCH / "targets" / lst)
        g = pd.read_parquet(GAIA / tab)
        g.columns = g.columns.str.lower()
        g["id"] = "gdr4_" + g["source_id"].astype("int64").astype(str)
        g["bp_rp"] = g["phot_bp_mean_mag"] - g["phot_rp_mean_mag"]
        t = t.merge(g[["id", "phot_bp_mean_mag", "bp_rp"]], on="id", how="left")
        t["tier"] = tier
        parts.append(t[t["id"].isin(ok)].sort_values("rank"))
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--pool", default=str(GAIA / "controls_pool_*.parquet"))
    ap.add_argument("--max-new", type=int, default=12000)
    ap.add_argument("--summary", default=str(DASCH / "clean" / "summary_v1_2026-12-04.parquet"))
    ap.add_argument("--min-good", type=int, default=20)
    a = ap.parse_args()
    out_list = DASCH / "targets" / f"{a.name}.csv"
    out_map = DASCH / "targets" / f"{a.name}_map.csv"
    for p in (out_list, out_map):
        if p.exists():
            sys.exit(f"{p} exists; lists are never overwritten")

    files = sorted(glob.glob(a.pool))
    pool = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    pool.columns = pool.columns.str.lower()
    pool = pool.drop_duplicates("source_id").reset_index(drop=True)
    pool["ref_epoch"] = 2017.5
    pool["ra"], pool["dec"], pool["shift"] = to_j2000(pool)
    print(f"pool: {len(pool):,} constant stars from {len(files)} slices")
    tree = cKDTree(unit(pool.ra.values, pool.dec.values))
    pbp, pcol = pool.phot_bp_mean_mag.values, pool.bp_rp.values

    tg = load_targets(a.summary, a.min_good)
    tg["bp"] = tg["phot_bp_mean_mag"].fillna(tg["mag"])
    print(f"targets with >= {a.min_good} clean detections: {len(tg):,} ({tg.tier.value_counts().to_dict()})")
    tv = unit(tg.ra.values, tg.dec.values)
    chosen = {}
    rows = []
    for i, t in enumerate(tg.itertuples(index=False)):
        res = None
        for r, dbp_max, how in ((R_MAIN, DBP_MAIN, "near"), (R_WIDE, DBP_WIDE, "wide")):
            idx = np.array(tree.query_ball_point(tv[i], chord(r)), dtype=int)
            if idx.size == 0:
                continue
            sep = np.degrees(2 * np.arcsin(np.linalg.norm(unit(pool.ra.values[idx], pool.dec.values[idx]) - tv[i],
                                                          axis=1) / 2)) * 60
            dbp = pbp[idx] - t.bp
            dcol = pcol[idx] - t.bp_rp
            red = not (np.isfinite(t.bp_rp) and t.bp_rp <= RED)
            keep = (sep >= R_MIN) & (np.abs(dbp) <= dbp_max)
            if not red:
                keep &= np.abs(dcol) <= DCOL
            if not keep.any():
                continue
            ccol = np.nan_to_num(np.abs(dcol) / DCOL, nan=3.0).clip(max=3.0) * (0.3 if red else 1.0)
            score = sep / r + np.abs(dbp) / DBP_MAIN + ccol
            score[~keep] = np.inf
            reused = np.array([j in chosen for j in idx])
            if (reused & keep).any():
                k = int(np.argmin(np.where(reused, score, np.inf)))
                res = (idx[k], "reuse_" + how, sep[k], dbp[k], dcol[k])
            elif len(chosen) < a.max_new:
                k = int(np.argmin(score))
                chosen[idx[k]] = len(chosen)
                res = (idx[k], "new_" + how, sep[k], dbp[k], dcol[k])
            break
        if res is None:
            rows.append((t.id, t.tier, "", "none", np.nan, np.nan, np.nan))
        else:
            j, how, s, db, dc = res
            rows.append((t.id, t.tier, "gdr4_" + str(int(pool.source_id[j])), how, s, db, dc))

    m = pd.DataFrame(rows, columns=["target_id", "tier", "control_id", "how", "sep_arcmin", "dbp", "dbp_rp"])
    order = sorted(chosen, key=chosen.get)
    c = pool.loc[order]
    lst = pd.DataFrame({"id": "gdr4_" + c.source_id.astype("int64").astype(str),
                        "ra": c.ra.map(lambda v: f"{v:.7f}"), "dec": c.dec.map(lambda v: f"{v:.7f}"),
                        "mag": c.phot_bp_mean_mag.map(lambda v: f"{v:.2f}"), "tier": "D",
                        "rank": np.arange(1, len(c) + 1), "epoch_shift_arcsec": c["shift"].map(lambda v: f"{v:.2f}")})
    for df, p in ((m, out_map), (lst, out_list)):
        part = str(p) + ".part"
        with open(part, "x", newline="") as fh:
            df.round(3).to_csv(fh, index=False)
        os.rename(part, p)
    print(f"{len(lst):,} controls -> {out_list}")
    print(m.groupby(["tier", "how"]).size().unstack(fill_value=0).to_string())
    print(f"median sep {m.sep_arcmin.median():.1f}', median |dBP| {m.dbp.abs().median():.2f}")


if __name__ == "__main__":
    main()
