"""手順5の後半: 最終候補の星団について、混み具合と CMD を所属星ごとに確かめる。
使い方: python scripts/05b_finalist_checks.py Collinder_463 NGC_2287 IC_2488 NGC_6811
  （先に scripts/01_fetch_members.py <星団> 0.5 で data/<星団>_members_p0.5.csv を作っておく）
出力:
  results/finalist_crowding_<星団>.csv   … TESS で測れる所属星（G≤15.5）全員の近傍星の光の比
  results/finalist_cmd_<星団>.png        … p≥0.5 の所属星の CMD
  results/finalist_checks.json            … 星団ごとのまとめ
  results/finalist_checks.log             … 進み具合

混み: 04b_tess_check.py と同じ定義。半径 63″（TESS の 3 画素）以内で本星より 3 等以内（G < G本星+3）の
      星の光を足し、本星の光で割る（flux_ratio）。所属星かどうかは問わない（TESS の画素にはどの星も入る）。
CMD: G の 0.5 等ごとに BP−RP の中央値をとって並びの線とし、そこからのずれを見る。
     赤い側へのずれは連星や巨星でもありうるので、青い側へ 0.15 等以上ずれた星（主系列の手前に落ちる星。
     星団と関係ない手前の星や測光の失敗が多い）を「疑わしい」と数える。目安であって判定ではない。
"""
import sys, json, datetime
from pathlib import Path
import numpy as np
import pandas as pd
import pyvo
from astropy.table import Table
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAP = [("ESA", "https://gea.esac.esa.int/tap-server/tap"),
       ("ARI-Heidelberg", "https://gaia.ari.uni-heidelberg.de/tap")]
G_TESS = 15.5
R_ARCSEC = 63.0
LOG = Path("results/finalist_checks.log")

QUERY = f"""
SELECT m.sid AS target_id, g.source_id, g.phot_g_mean_mag,
       DISTANCE(POINT('ICRS', m.mra, m.mdec), POINT('ICRS', g.ra, g.dec)) * 3600.0 AS sep
FROM tap_upload.m AS m
JOIN gaiadr3.gaia_source AS g
  ON 1 = CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', m.mra, m.mdec, {R_ARCSEC / 3600.0}))
WHERE g.phot_g_mean_mag < m.mg + 3.0 AND g.source_id <> m.sid
"""


def log(msg):
    line = f"{datetime.datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def neighbours(t):
    up = Table({"sid": np.asarray(t.GaiaDR3, dtype="int64"), "mra": t.RA_ICRS.values,
                "mdec": t.DE_ICRS.values, "mg": t.Gmag.values})
    for name, url in TAP:
        try:
            return pyvo.dal.TAPService(url).run_sync(QUERY, uploads={"m": up}).to_table().to_pandas(), name
        except Exception as e:
            log(f"  [warn] {name}: {str(e)[:120]}")
    raise RuntimeError("TAP がどこも使えない")


summary = {}
summary_path = Path("results/finalist_checks.json")
if summary_path.exists():
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

for cl in sys.argv[1:]:
    m = pd.read_csv(f"data/{cl}_members_p0.5.csv")
    tess = m[m.Gmag <= G_TESS].copy()
    log(f"{cl}: p≥0.5 {len(m)} 星、うち G≤{G_TESS} {len(tess)} 星の近傍を問い合わせ")

    # --- 混み ---
    nb, server = neighbours(tess)
    gmap = dict(zip(tess.GaiaDR3.astype("int64"), tess.Gmag))
    nb["ratio"] = 10 ** (-0.4 * (nb.phot_g_mean_mag - nb.target_id.map(gmap)))
    agg = nb.groupby("target_id").agg(n_neighbors=("source_id", "size"), flux_ratio=("ratio", "sum"))
    tess["n_neighbors"] = tess.GaiaDR3.map(agg.n_neighbors).fillna(0).astype(int)
    tess["flux_ratio"] = tess.GaiaDR3.map(agg.flux_ratio).fillna(0.0)
    # 1 画素（21″）以内だけの比。QLP の測光範囲（1〜2 画素）に近く、星を分けられるかの目安になる
    r21 = nb[nb.sep <= 21.0].groupby("target_id").ratio.sum()
    tess["flux_ratio_21"] = tess.GaiaDR3.map(r21).fillna(0.0)
    tess[["GaiaDR3", "Prob", "Gmag", "BP-RP", "n_neighbors", "flux_ratio", "flux_ratio_21"]].to_csv(
        f"results/finalist_crowding_{cl}.csv", index=False)
    fr = tess.flux_ratio
    f21 = tess.flux_ratio_21
    crowd = {"n_tess": len(tess), "tap_server": server,
             "flux_ratio_21_median": round(float(f21.median()), 3),
             "n_flux_ratio_21_le_0.1": int((f21 <= 0.1).sum()),
             "frac_flux_ratio_21_le_0.1": round(float((f21 <= 0.1).mean()), 3),
             "n_flux_ratio_21_gt_1": int((f21 > 1.0).sum()),
             "flux_ratio_median": round(float(fr.median()), 3),
             "flux_ratio_p90": round(float(fr.quantile(0.9)), 3),
             "n_flux_ratio_gt_0.1": int((fr > 0.1).sum()),
             "n_flux_ratio_gt_0.5": int((fr > 0.5).sum()),
             "n_flux_ratio_gt_1": int((fr > 1.0).sum()),
             "frac_flux_ratio_le_0.1": round(float((fr <= 0.1).mean()), 3)}
    log(f"  混み: 中央値 {crowd['flux_ratio_median']}、90% 点 {crowd['flux_ratio_p90']}、"
        f">0.5 が {crowd['n_flux_ratio_gt_0.5']} 星、>1 が {crowd['n_flux_ratio_gt_1']} 星  [{server}]")
    log(f"  混み(21″): 比≤0.1 の星 {crowd['n_flux_ratio_21_le_0.1']}（{crowd['frac_flux_ratio_21_le_0.1']:.0%}）、"
        f">1 の星 {crowd['n_flux_ratio_21_gt_1']}")

    # --- CMD ---
    c = m.dropna(subset=["Gmag", "BP-RP"]).copy()
    bins = np.arange(np.floor(c.Gmag.min()), np.ceil(c.Gmag.max()) + 0.5, 0.5)
    c["bin"] = np.digitize(c.Gmag, bins)
    med = c.groupby("bin")["BP-RP"].median()
    cnt = c.groupby("bin").size()
    c["ridge"] = c.bin.map(med.where(cnt >= 5))
    c["resid"] = c["BP-RP"] - c.ridge
    ct = c[c.Gmag <= G_TESS]
    blue = ct[ct.resid < -0.15]
    cmd = {"n_with_color": len(c), "n_tess_with_ridge": int(ct.resid.notna().sum()),
           "n_tess_blue_outliers_0.15": len(blue),
           "frac_tess_blue_outliers": round(len(blue) / max(1, ct.resid.notna().sum()), 3),
           "resid_mad_tess": round(float(np.nanmedian(np.abs(ct.resid - np.nanmedian(ct.resid)))), 3),
           "n_tess_low_prob_0.5_0.7": int(((ct.Prob >= 0.5) & (ct.Prob < 0.7)).sum())}
    log(f"  CMD: G≤{G_TESS} で青側へ 0.15 等以上ずれた星 {len(blue)}（{cmd['frac_tess_blue_outliers']:.1%}）、"
        f"ずれの MAD {cmd['resid_mad_tess']}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 6))
    sc = ax[0].scatter(c["BP-RP"], c.Gmag, c=c.Prob, s=8, cmap="viridis", vmin=0.5, vmax=1)
    ax[0].scatter(blue["BP-RP"], blue.Gmag, s=40, facecolors="none", edgecolors="r", label="blue outlier (G≤15.5)")
    rb = [(bins[i - 1] + 0.25, med[i]) for i in med.index if cnt[i] >= 5 and 0 < i < len(bins)]
    if rb:
        ax[0].plot([x[1] for x in rb], [x[0] for x in rb], "k-", lw=1, label="median ridge")
    ax[0].axhline(G_TESS, color="gray", ls="--", lw=0.8)
    ax[0].invert_yaxis(); ax[0].set_xlabel("BP-RP"); ax[0].set_ylabel("G"); ax[0].legend(fontsize=8)
    ax[0].set_title(f"{cl}  HR23 p≥0.5  N={len(c)}")
    plt.colorbar(sc, ax=ax[0], label="Prob")
    ax[1].hist(np.log10(fr.clip(lower=1e-3)), bins=30)
    ax[1].axvline(np.log10(0.1), color="gray", ls="--"); ax[1].axvline(0, color="r", ls="--")
    ax[1].set_xlabel("log10 flux_ratio (63\", G<G*+3)"); ax[1].set_ylabel("members G≤15.5")
    ax[1].set_title(f"crowding: median {crowd['flux_ratio_median']}, >1: {crowd['n_flux_ratio_gt_1']}")
    fig.tight_layout(); fig.savefig(f"results/finalist_cmd_{cl}.png", dpi=110); plt.close(fig)

    summary[cl] = {"crowding": crowd, "cmd": cmd,
                   "run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

log("完了")
