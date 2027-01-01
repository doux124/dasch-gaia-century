import hashlib
import numpy as np
from astropy.timeseries import LombScargle

SEED = int(hashlib.sha256(b"jordanlowjunyi").hexdigest()[:7], 16)

JD_1900 = 2415020.5
GAIA_EPOCH = 2017.0
OVER_STARTS = range(1880, 1990, 10)
INDEP_STARTS = range(1880, 2000, 20)
MIN_BLOCK = 40


def ls_peak(jd, mag, err, lo, hi, n=20000):
    freq = np.linspace(1 / hi, 1 / lo, n)
    pw = LombScargle(jd, mag, err).power(freq)
    i = int(np.argmax(pw))
    return float(1 / freq[i]), float(pw[i])


def blocks(jd, mag, err, yr, pc, starts):
    out = []
    for s in starts:
        m = (yr >= s) & (yr < s + 20)
        if m.sum() < MIN_BLOCK:
            continue
        p, pw = ls_peak(jd[m], mag[m], err[m], 0.75 * pc, 1.25 * pc)
        out.append((s + 10.0, p, pw, int(m.sum())))
    return out


def fit(bl):
    if len(bl) < 3:
        return np.nan, np.nan, np.nan, np.nan
    x = np.array([b[0] for b in bl])
    y = np.array([b[1] for b in bl])
    A = np.vstack([x, np.ones_like(x)]).T
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    slope, icpt = coef
    se = np.nan
    if len(bl) > 3 or (len(bl) == 3 and res.size):
        resid = y - A @ coef
        s2 = float(resid @ resid) / max(len(bl) - 2, 1)
        se = float(np.sqrt(s2 / ((x - x.mean()) ** 2).sum()))
    return float(slope), float(icpt), se, float(y.mean())


def measure(jd, mag, err, p_gaia):
    yr = 1900.0 + (jd - JD_1900) / 365.25
    p_blind, pow_blind = ls_peak(jd, mag, err, 100.0, 1500.0)
    anchor = "blind"
    pc = p_blind
    if not abs(p_blind / p_gaia - 1) < 0.25:
        pc, _ = ls_peak(jd, mag, err, 0.75 * p_gaia, 1.25 * p_gaia)
        anchor = "gaia"
    ov = blocks(jd, mag, err, yr, pc, OVER_STARTS)
    ind = blocks(jd, mag, err, yr, pc, INDEP_STARTS)
    s, b, se, pm = fit(ind)
    so, _, _, pmo = fit(ov)
    out = {"p_blind": p_blind, "pow_blind": pow_blind, "anchor": anchor, "p_century": pc,
           "n_over": len(ov), "n_indep": len(ind), "rate": s / pm if np.isfinite(s) else np.nan,
           "rate_se": se / pm if np.isfinite(se) else np.nan, "rate_over": so / pmo if np.isfinite(so) else np.nan,
           "gaia_rate": np.nan, "gaia_pred_resid": np.nan, "p_mid": np.nan, "y_mid": np.nan,
           "blocks_indep": ind, "blocks_over": ov}
    ydas = float(np.median(yr))
    out["y_dasch"] = ydas
    out["rate_gd"] = float(np.log(p_gaia / pc) / (GAIA_EPOCH - ydas))
    for lab, m in (("early", yr < 1953.0), ("late", yr >= 1968.0)):
        if m.sum() >= MIN_BLOCK:
            pe, _ = ls_peak(jd[m], mag[m], err[m], 0.75 * pc, 1.25 * pc)
            out.update({f"p_{lab}": pe, f"y_{lab}": float(np.median(yr[m])), f"n_{lab}": int(m.sum())})
        else:
            out.update({f"p_{lab}": np.nan, f"y_{lab}": np.nan, f"n_{lab}": int(m.sum())})
    if np.isfinite(s):
        ymid = float(np.mean([q[0] for q in ind]))
        pmid = s * ymid + b
        out.update(p_mid=pmid, y_mid=ymid, gaia_rate=(p_gaia - pmid) / (pm * (GAIA_EPOCH - ymid)),
                   gaia_pred_resid=(p_gaia - (s * GAIA_EPOCH + b)) / p_gaia)
    return out


EPOCHS = (("early", -np.inf, 1953.0), ("late", 1968.0, np.inf))


def epoch_period(jd, mag, err, p_gaia, rng, n_boot=20, spread="sd"):
    lo, hi = 0.75 * p_gaia, 1.25 * p_gaia
    freq = np.linspace(1 / hi, 1 / lo, 5000)
    pw = LombScargle(jd, mag, err).power(freq)
    i = int(np.argmax(pw))
    p = float(1 / freq[i])
    far = np.abs(1 / freq / p - 1) > 0.02
    ratio = float(pw[i] / pw[far].max()) if far.any() else np.inf
    boots = []
    for _ in range(n_boot):
        k = rng.integers(0, len(jd), len(jd))
        boots.append(1 / freq[int(np.argmax(LombScargle(jd[k], mag[k], err[k]).power(freq)))])
    edge = bool(p < 1.02 * lo or p > 0.98 * hi)
    bt = np.asarray(boots)
    sd = float(np.std(bt))
    mad = float(1.4826 * np.median(np.abs(bt - np.median(bt))))
    if spread == "all":
        q5, q95 = np.quantile(bt, [0.05, 0.95])
        return p, ratio, {"sd": sd, "mad": mad, "q90": float((q95 - q5) / 2 / 1.645)}, edge
    return p, ratio, (sd if spread == "sd" else mad), edge


def measure_v2(jd, mag, err, p_gaia, seed=SEED, n_boot=20, spread="sd"):
    rng = np.random.default_rng(seed)
    yr = 1900.0 + (jd - JD_1900) / 365.25
    out = {}
    for lab, a, b in EPOCHS:
        m = (yr >= a) & (yr < b)
        out[f"n2_{lab}"] = int(m.sum())
        if m.sum() < MIN_BLOCK:
            out.update({f"P_{lab}": np.nan, f"Y_{lab}": np.nan, f"ratio_{lab}": np.nan, f"boot_{lab}": np.nan,
                        f"edge_{lab}": False, f"rate_{lab}": np.nan})
            if spread == "all":
                out.update({f"boot_{k}_{lab}": np.nan for k in ("sd", "mad", "q90")})
            continue
        p, ratio, bsd, edge = epoch_period(jd[m], mag[m], err[m], p_gaia, rng, n_boot, spread)
        if spread == "all":
            out.update({f"boot_{k}_{lab}": v for k, v in bsd.items()})
            bsd = bsd["sd"]
        y = float(np.median(yr[m]))
        out.update({f"P_{lab}": p, f"Y_{lab}": y, f"ratio_{lab}": ratio, f"boot_{lab}": bsd, f"edge_{lab}": edge,
                    f"rate_{lab}": float(np.log(p_gaia / p) / (GAIA_EPOCH - y))})
    return out
