"""手順4: Kepler 光度曲線で周期を測り、(a) 既知変光星の文献周期を再現できるか確かめ、
(b) DR3 だけが変光とした候補星を同じ手順で解析する。
使い方: python scripts/04_kepler_periods.py results/NGC_6811_literature_xmatch.csv
出力: results/<cluster>_step4_kepler.csv と .meta.json、results/step4_plots/*.png
      光度曲線ファイルは data/kepler_cache/ に保存（MAST から取得）。

対象の選び方（xmatch 表から機械的に選ぶ。p≥0.5 のみ）:
  rot  : Meibom+2011 と Curtis+2019 の両方に周期がある星を Curtis の周期順に並べ、5 分位点の 5 星
  puls : Uytterhoeven+2011 の dSct / gDor / hybrid のうち、主周波数が長時間露出のナイキスト（24.47 c/d）未満の星
  eb   : Kepler 食連星カタログ（KEBC）の星のうち、周期 < 60 d（4 四半期で食が十分入る）
  cand : DR3 で VARIABLE だが既知変光星の文献に載っていない星（Kepler データがある星のみ）

解析:
  Kepler long cadence（30 分）、PDCSAP flux、四半期ごとに正規化して連結、上側 4σ のみ外れ値除去。
  Lomb–Scargle で 2 つの範囲を見る：周期 0.1–40 d（自転・食連星）、周波数 0.2–24.4 c/d（脈動）。
  文献値との一致判定：相対差 ≤ 2% で "match"、P/2 か 2P に一致すれば "harmonic"（食連星は LS で P/2 が出やすい）。
"""
import sys, json, datetime, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import lightkurve as lk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
QUARTERS = [2, 3, 4, 5]
NYQ = 24.47          # c/d, Kepler long cadence
TOL = 0.02
CACHE = Path("data/kepler_cache")
PLOTS = Path("results/step4_plots")

xm_path = Path(sys.argv[1])
d = pd.read_csv(xm_path)
xm_meta = json.loads(Path(str(xm_path).replace(".csv", ".meta.json")).read_text(encoding="utf-8"))
cluster = xm_meta["cluster"]
mem = pd.read_csv(Path("data") / f"{cluster}_members_p0.0.csv")[["GaiaDR3", "RA_ICRS", "DE_ICRS"]]
d = d.merge(mem.rename(columns={"GaiaDR3": "source_id"}), on="source_id", how="left")
p = d[d.Prob >= 0.5].copy()

targets = []
r = p[p.meibom2011 & p.curtis2019].sort_values("curtis2019_per").reset_index(drop=True)
ROT_LIT = ["curtis2019_per", "meibom2011_per", "mcquillan2014_per", "santos2021_per"]
for i in sorted(set([0, len(r) // 4, len(r) // 2, 3 * len(r) // 4, len(r) - 1])):
    x = r.iloc[i]
    lits = {c.split("_")[0]: float(x[c]) for c in ROT_LIT if pd.notna(x[c])}
    targets.append((x, "rot", lits, "rotation: " + ", ".join(f"{k}={v:g}" for k, v in lits.items())))
for _, x in p[p.uytterhoeven2011 & (p.uytterhoeven2011_f < NYQ)].iterrows():
    if len([t for t in targets if t[1] == "puls"]) < 5:
        targets.append((x, "puls", 1.0 / float(x.uytterhoeven2011_f), f"uytterhoeven2011 f={x.uytterhoeven2011_f} c/d"))
for _, x in p[p.kebc & (p.kebc_per < 60)].iterrows():
    targets.append((x, "eb", float(x.kebc_per), "KEBC Per (d)"))
for _, x in p[(p.dr3_flag == "VARIABLE") & (p.n_lit == 0)].iterrows():
    targets.append((x, "cand", np.nan, ""))


def find_kic(x):
    if pd.notna(x.kic) and str(x.kic) not in ("", "nan"):
        return int(float(x.kic))
    sr = lk.search_lightcurve(f"{x.RA_ICRS} {x.DE_ICRS}", radius=2, mission="Kepler", author="Kepler")
    kics = sorted(set(int(str(t).replace("kplr", "")) for t in sr.table["target_name"])) if len(sr) else []
    return kics[0] if len(kics) == 1 else (None if not kics else -1)


def judge1(meas, lit):
    if not np.isfinite(lit) or not np.isfinite(meas):
        return ""
    for ratio, lab in ((1, "match"), (0.5, "harmonic(P/2)"), (2, "harmonic(2P)")):
        if abs(meas / (lit * ratio) - 1) <= TOL:
            return lab
    return "mismatch"


def judge(meas, lits):
    """lits: {文献名: 周期}。一致 > 調和 > 不一致 の順で最良の文献を返す。"""
    rank = {"match": 0, "harmonic(P/2)": 1, "harmonic(2P)": 1, "mismatch": 2, "": 3}
    best = min(((judge1(meas, v), k, v) for k, v in lits.items()), key=lambda t: (rank[t[0]], abs(meas / t[2] - 1)),
               default=("", "", np.nan))
    return best


def snr_at(pg, x0, half=1.0, use_period=False):
    """ピーク高さ / 周辺（周波数 ±half c/d）の中央値。"""
    f = pg.frequency.value
    pw = pg.power.value
    f0 = 1.0 / x0 if use_period else x0
    w = (np.abs(f - f0) <= half)
    return float(pw[np.argmin(np.abs(f - f0))] / np.median(pw[w])) if w.sum() > 10 else np.nan


CACHE.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)
rows = []
for x, kind, p_lit, lit_note in targets:
    kic = find_kic(x)
    row = {"source_id": int(x.source_id), "kind": kind, "kic": kic, "Prob": round(float(x.Prob), 3),
           "Gmag": round(float(x.Gmag), 2), "BP_RP": round(float(x.BP_RP), 3), "dr3_class": x.dr3_class,
           "lit_note": lit_note}
    lits = p_lit if isinstance(p_lit, dict) else ({"lit": p_lit} if np.isfinite(p_lit) else {})
    if kic is None or kic == -1:
        row["status"] = "no Kepler LC" if kic is None else "multiple KIC within 2 arcsec"
        rows.append(row); print(row["source_id"], kind, row["status"]); continue
    sr = lk.search_lightcurve(f"KIC {kic}", mission="Kepler", author="Kepler", exptime=1800, quarter=QUARTERS)
    row["quarter_note"] = "Q2-Q5"
    if not len(sr):
        # Q2–Q5 に無ければ、観測のある最初の 4 四半期を使う
        sr_all = lk.search_lightcurve(f"KIC {kic}", mission="Kepler", author="Kepler", exptime=1800)
        if not len(sr_all):
            row["status"] = "no Kepler LC (long cadence)"; rows.append(row); continue
        sr = sr_all[:4]
        row["quarter_note"] = "fallback: first 4 available"
    lcs = sr.download_all(flux_column="pdcsap_flux", download_dir=str(CACHE))
    lc = lcs.stitch().remove_nans().remove_outliers(sigma_upper=4, sigma_lower=np.inf)
    t_span = float(lc.time.value.max() - lc.time.value.min())
    pg_p = lc.to_periodogram(method="lombscargle", minimum_period=0.1, maximum_period=40, oversample_factor=10)
    pg_f = lc.to_periodogram(method="lombscargle", minimum_frequency=0.2, maximum_frequency=NYQ - 0.07, oversample_factor=10)
    P_best = float(pg_p.period_at_max_power.value)
    f_best = float(pg_f.frequency_at_max_power.value)
    # 脈動範囲の上位 3 ピーク（隣接ビンを除くため 0.05 c/d 以内は同じピーク扱い）
    fr, pw = pg_f.frequency.value, pg_f.power.value
    peaks = []
    for k in np.argsort(pw)[::-1]:
        if all(abs(fr[k] - q) > 0.05 for q, _ in peaks):
            peaks.append((fr[k], pw[k]))
        if len(peaks) == 3:
            break
    meas = 1.0 / f_best if kind == "puls" else P_best
    P_bls, bls_depth = np.nan, np.nan
    if kind in ("eb", "cand"):
        # 食連星向け：BLS（箱型の減光）。周期は対数等間隔、刻みは継続時間/観測期間の 1/3 程度
        # BLS は「最大継続時間 < 最小周期」が必要なので、短周期と長周期の 2 区間に分けて探す
        best = (-np.inf, np.nan, np.nan)
        for pmin, pmax, durs in ((0.15, 1.0, [0.02, 0.04, 0.08, 0.12]), (1.0, 40.0, [0.04, 0.08, 0.15, 0.3])):
            n = min(int(np.log(pmax / pmin) / (min(durs) / t_span / 3)), 300000)
            periods = np.exp(np.linspace(np.log(pmin), np.log(pmax), n))
            bls = lc.to_periodogram(method="bls", period=periods, duration=durs)
            k = int(np.argmax(bls.power.value))
            if bls.power.value[k] > best[0]:
                best = (bls.power.value[k], float(bls.period.value[k]), float(bls.depth[k].value))
        _, P_bls, bls_depth = best
        if kind == "eb":
            meas = P_bls
    verdict, lit_used, p_used = judge(meas, lits)
    row.update({"status": "ok", "quarters": ",".join(str(q) for q in sorted(set(int(l.meta.get("QUARTER", -1)) for l in lcs))),
                "n_points": len(lc), "span_d": round(t_span, 1),
                "rms_ppt": round(float(np.nanstd(lc.flux.value)) * 1e3, 3),
                "P_best_0.1-40d": round(P_best, 5), "f_best_0.2-24c/d": round(f_best, 5),
                "top3_f_c/d": ";".join(f"{q:.4f}" for q, _ in peaks),
                "snr_P_best": round(snr_at(pg_p, P_best, use_period=True), 1),
                "snr_f_best": round(snr_at(pg_f, f_best), 1),
                "P_bls_d": round(P_bls, 5) if np.isfinite(P_bls) else np.nan,
                "bls_depth_ppt": round(bls_depth * 1e3, 3) if np.isfinite(bls_depth) else np.nan,
                "method": "BLS" if kind == "eb" else ("LS frequency" if kind == "puls" else "LS period"),
                "P_measured_d": round(meas, 5),
                "lit_used": lit_used, "p_lit_d": p_used,
                "rel_diff": round(meas / p_used - 1, 4) if np.isfinite(p_used) else np.nan,
                "verdict": verdict})
    rows.append(row)
    print(row["source_id"], kind, f"KIC {kic}", row["P_measured_d"], lit_used, p_used, row["verdict"])
    p_lit = p_used

    fig, ax = plt.subplots(3, 1, figsize=(9, 9))
    lc.plot(ax=ax[0], lw=0.3); ax[0].set_title(f"{cluster} Gaia DR3 {x.source_id} / KIC {kic} [{kind}]")
    pg_p.plot(ax=ax[1], view="period", scale="log"); ax[1].axvline(P_best, c="r", ls=":", lw=0.8)
    if np.isfinite(p_lit) and kind != "puls":
        ax[1].axvline(p_lit, c="g", ls="--", lw=0.8)
    pg_f.plot(ax=ax[2]); ax[2].axvline(f_best, c="r", ls=":", lw=0.8)
    if np.isfinite(p_lit) and kind == "puls":
        ax[2].axvline(1 / p_lit, c="g", ls="--", lw=0.8)
    fig.tight_layout(); fig.savefig(PLOTS / f"{x.source_id}_{kind}.png", dpi=90); plt.close(fig)

out = pd.DataFrame(rows)
stem = f"{cluster}_step4_kepler"
out.to_csv(Path("results") / f"{stem}.csv", index=False)
val = out[out.kind != "cand"]
meta = {"cluster": cluster, "input": str(xm_path).replace("\\", "/"), "lightkurve_version": lk.__version__,
        "data": "Kepler long cadence PDCSAP, author=Kepler (MAST)", "quarters_requested": QUARTERS,
        "tolerance": TOL, "selection_rules": __doc__.split("対象の選び方")[1].split("解析:")[0].strip(),
        "n_targets": len(out), "verdicts_validation": val["verdict"].value_counts().to_dict() if "verdict" in val else {},
        "fetched_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
Path("results", f"{stem}.meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
print(json.dumps(meta["verdicts_validation"], ensure_ascii=False))
