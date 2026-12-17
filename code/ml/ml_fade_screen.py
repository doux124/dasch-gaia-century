import json
import pathlib
import sys

import numpy as np
import pandas as pd

CODE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE / "clean"))
sys.path.insert(0, str(CODE / "search"))
from a2_screen import screen
from injection import load_control

import os

OD = pathlib.Path.home() / "r1-gaia-data" / "ml" / f"fade_{os.environ.get('R1_FADE_TAG', 'v1')}"


def main():
    if (OD / "screen_bp.csv").exists():
        sys.exit("screen_bp.csv exists; outputs are never overwritten")
    rep = json.loads((OD / "report.json").read_text())
    tg = pd.read_csv(OD / "targets.csv")
    tg = tg[tg.pass_v1 | tg.pass_bp].copy()
    rows = []
    for r in tg.itertuples():
        c, ref = load_control(r.id)
        rows.append((*screen(c, ref, r.cen_bp, r.dur_bp), *screen(c, ref, r.cen_v1, r.dur_v1)))
    tg[["contra_bpwin", "faint_det_bpwin", "n_faint_bpwin", "contra_v1win", "faint_det_v1win", "n_faint_v1win"]] = \
        pd.DataFrame(rows, index=tg.index)
    tg["keep_bpwin"] = (tg.contra_bpwin <= 0.1) & (tg.faint_det_bpwin >= 0.05)
    tg.round(4).to_csv(OD / "screen_bp.csv", index=False)
    d = pd.concat([pd.read_parquet(x) for x in sorted(OD.glob("res_*.parquet"))], ignore_index=True)
    null = d[(d.kind == "control") & (d.depth == 0)]
    stars = pd.read_parquet(pathlib.Path.home() / "r1-gaia-data" / "ml" / "rows_v1" / "stars.parquet",
                            columns=["sid", "id"]) if (pathlib.Path.home() / "r1-gaia-data" / "ml" / "rows_v1"
                                                       / "stars.parquet").exists() else None
    out, summ = [], {}
    for key in ("v1", "bp"):
        thr = rep[key]["thr_far_1pct_2series"]
        fa = null[(null[f"z_{key}"] >= thr) & (null[f"ns_{key}"] >= 2)]
        if stars is not None:
            fa = fa.merge(stars, on="sid", how="left")
        for r in fa.itertuples():
            c, ref = load_control(r.id)
            out.append((key, r.id, getattr(r, f"z_{key}"), getattr(r, f"cen_{key}"), getattr(r, f"dur_{key}"),
                        *screen(c, ref, getattr(r, f"cen_{key}"), getattr(r, f"dur_{key}"))))
    fa = pd.DataFrame(out, columns=["score", "id", "z", "cen", "dur", "contra", "faint_det", "n_faint"])
    fa.round(4).to_csv(OD / "screen_null_bp.csv", index=False)
    for key in ("v1", "bp"):
        f = fa[fa.score == key]
        p = tg[tg[f"pass_{key}"]]
        cw = "bpwin" if key == "bp" else "v1win"
        keep = (p[f"contra_{cw}"] <= 0.1) & (p[f"faint_det_{cw}"] >= 0.05)
        summ[key] = {"null_false_alarms": int(len(f)), "null_median_contra": float(f.contra.median()),
                     "null_kept_by_screen": int(((f.contra <= 0.1) & (f.faint_det >= 0.05)).sum()),
                     "A2_pass": int(len(p)), "A2_pass_kept_by_screen": int(keep.sum()),
                     "A2_pass_median_contra": float(p[f"contra_{cw}"].median()),
                     "A2_kept_ids": sorted(p[keep].id.tolist())}
    (OD / "screen_bp.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ, indent=1, default=float))
    cols = ["id", "pass_v1", "pass_bp", "z_v1", "z_bp", "cen_v1", "cen_bp", "dur_bp", "ns_bp", "contra_bpwin",
            "faint_det_bpwin", "keep_bpwin"]
    print(tg.sort_values("z_bp", ascending=False)[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
