"""手順4b: Kepler データが無い星を TESS（QLP の FFI 光度曲線）で確認する。
使い方: python scripts/04b_tess_check.py <Gaia DR3 source_id> [<source_id> ...]
出力: results/step4_plots/<source_id>_tess.png と results/<source_id>_tess.json

注意: TESS の画素は 21″ と大きいので、近くの星の光が混ざる（Gaia で近傍を確認して併記する）。
      QLP は 30 分 / 10 分 / 200 秒のフルフレーム画像から作られた光度曲線。
"""
import sys, json, datetime, warnings
from pathlib import Path
import numpy as np
import lightkurve as lk
import pyvo
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
CACHE = Path("data/tess_cache"); CACHE.mkdir(parents=True, exist_ok=True)
PLOTS = Path("results/step4_plots"); PLOTS.mkdir(parents=True, exist_ok=True)
tap = pyvo.dal.TAPService("https://gaia.ari.uni-heidelberg.de/tap")

for sid in sys.argv[1:]:
    me = tap.run_sync(f"SELECT ra, dec, phot_g_mean_mag FROM gaiadr3.gaia_source WHERE source_id={int(sid)}").to_table()[0]
    nb = tap.run_sync(f"""SELECT source_id, phot_g_mean_mag,
        DISTANCE(POINT('ICRS',ra,dec), POINT('ICRS',{me['ra']},{me['dec']}))*3600.0 AS sep
        FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{me['ra']},{me['dec']},0.0175))
        AND phot_g_mean_mag < {me['phot_g_mean_mag'] + 3.0}""").to_table()
    # 半径 63″（3 画素）内の、本星より 3 等以内の星の光の比
    others = nb[nb["sep"] > 0.5]
    flux_ratio = float(np.sum(10 ** (-0.4 * (np.array(others["phot_g_mean_mag"]) - me["phot_g_mean_mag"])))) if len(others) else 0.0

    sr = lk.search_lightcurve(f"{me['ra']} {me['dec']}", radius=10, mission="TESS", author="QLP")
    info = {"source_id": int(sid), "G": float(me["phot_g_mean_mag"]),
            "neighbors_within_63arcsec_brighter_than_G+3": [(int(r["source_id"]), round(float(r["phot_g_mean_mag"]), 2), round(float(r["sep"]), 1)) for r in others],
            "neighbor_flux_ratio": round(flux_ratio, 3), "n_qlp_products": len(sr)}
    if not len(sr):
        info["status"] = "no QLP light curve"
    else:
        # セクターごとに 1 本（露出時間が複数あれば最短を使う）
        tab = sr.table
        pick = {}
        for i, (sec, exp) in enumerate(zip(tab["mission"], tab["exptime"])):
            if sec not in pick or exp < tab["exptime"][pick[sec]]:
                pick[sec] = i
        lcs = sr[sorted(pick.values())].download_all(download_dir=str(CACHE), flux_column="sap_flux")
        lcs = lk.LightCurveCollection([l[l.quality == 0] for l in lcs])   # 品質フラグ 0 のみ（視野全体の不良フレームを除く）
        lc = lcs.stitch().remove_nans().remove_outliers(sigma_upper=4, sigma_lower=np.inf)
        dt_min = float(np.nanmedian(np.diff(lc.time.value))) * 1440
        nyq = 0.5 / (dt_min / 1440)
        pg = lc.to_periodogram(method="lombscargle", minimum_frequency=0.05, maximum_frequency=min(nyq, 48) - 0.1, oversample_factor=10)
        f, pw = pg.frequency.value, pg.power.value
        k = int(np.argmax(pw))
        w = np.abs(f - f[k]) <= 1.0
        info.update({"status": "ok", "sectors": [str(s) for s in sorted(pick)],
                     "n_points": len(lc), "median_cadence_min": round(dt_min, 1),
                     "rms_ppt": round(float(np.nanstd(lc.flux.value)) * 1e3, 3),
                     "f_best_c/d": round(float(f[k]), 5), "amp_best_ppt": round(float(pw[k]) * 1e3, 3),
                     "snr_best": round(float(pw[k] / np.median(pw[w])), 1)})
        fig, ax = plt.subplots(2, 1, figsize=(9, 6))
        lc.plot(ax=ax[0], lw=0.3); ax[0].set_title(f"Gaia DR3 {sid} TESS QLP")
        pg.plot(ax=ax[1]); ax[1].axvline(f[k], c="r", ls=":", lw=0.8)
        fig.tight_layout(); fig.savefig(PLOTS / f"{sid}_tess.png", dpi=90); plt.close(fig)
    info["fetched_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    Path("results", f"{sid}_tess.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False))
