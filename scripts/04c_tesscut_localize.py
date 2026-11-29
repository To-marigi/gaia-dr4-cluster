"""手順4c: TESS のフルフレーム画像の切り出し（TESScut）で、周期信号がどの星から来ているかを画素ごとに調べる。
使い方: python scripts/04c_tesscut_localize.py <Gaia DR3 source_id> <周波数 c/d> [セクター ...]
  例: python scripts/04c_tesscut_localize.py 2128110669737395200 1.34923 14 15 40
出力: results/step4_plots/<source_id>_tesscut_s<セクター>_f<周波数>.png、results/<source_id>_tesscut_f<周波数>.json

方法:
  1. 11x11 画素を切り出し、品質フラグ 0 のフレームだけ使う。
  2. 各フレームで暗い画素（下位 20%）の中央値を背景として引く。
  3. 各画素の光度曲線から 3 日幅の移動中央値を引いて散乱光などのゆっくりした変動を除き、
     指定周波数の正弦波を最小二乗で当てて振幅（電子/秒）を出す。
  4. 振幅マップの重心と、指定周波数から少し離れた周波数での振幅（雑音の目安）を比べる。
  5. Gaia の星の位置（G<17）を WCS で画素に変換して重ね、重心が最も近い星を出す。
  天体が信号源なら、振幅マップはその星の像（PSF）の形に広がり、重心はその星の位置に来る。
"""
import sys, json, datetime, warnings
from pathlib import Path
import numpy as np
import lightkurve as lk
import pyvo
from scipy.ndimage import median_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
sid, f0 = int(sys.argv[1]), float(sys.argv[2])
sectors = [int(s) for s in sys.argv[3:]] or None
SIZE = 11
CACHE = Path("data/tess_cache"); CACHE.mkdir(parents=True, exist_ok=True)
PLOTS = Path("results/step4_plots"); PLOTS.mkdir(parents=True, exist_ok=True)
tap = pyvo.dal.TAPService("https://gaia.ari.uni-heidelberg.de/tap")

me = tap.run_sync(f"SELECT ra, dec, phot_g_mean_mag FROM gaiadr3.gaia_source WHERE source_id={sid}").to_table()[0]
stars = tap.run_sync(f"""SELECT source_id, ra, dec, phot_g_mean_mag FROM gaiadr3.gaia_source
    WHERE 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{me['ra']},{me['dec']},0.04)) AND phot_g_mean_mag < 17""").to_table()


def amp_at(t, y, f):
    """y = a sin + b cos + c を最小二乗、振幅 sqrt(a^2+b^2) を返す（y は 2 次元: 時刻 x 画素）。"""
    X = np.column_stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t), np.ones_like(t)])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return np.hypot(coef[0], coef[1]), coef


sr = lk.search_tesscut(f"{me['ra']} {me['dec']}", sector=sectors)
results = {"source_id": sid, "f0_c/d": f0, "cutout_size": SIZE, "sectors": []}
for i in range(len(sr)):
    tpf = sr[i].download(cutout_size=SIZE, download_dir=str(CACHE), quality_bitmask="hard")
    sec = int(tpf.sector)
    good = np.isfinite(tpf.flux.value).all(axis=(1, 2)) & (tpf.quality == 0)
    t = tpf.time.value[good]
    cube = tpf.flux.value[good].astype(float)            # (時刻, y, x)
    nt = len(t)
    flat = cube.reshape(nt, -1)
    bkg = np.array([np.median(np.sort(r)[: max(3, r.size // 5)]) for r in flat])
    flat = flat - bkg[:, None]
    mean_img = flat.mean(axis=0).reshape(SIZE, SIZE)
    # 3 日幅の移動中央値を引く（散乱光・軌道ごとの変動を除く。0.74 d 周期の信号は残る）
    dt = np.median(np.diff(t))
    win = max(3, int(round(3.0 / dt)) | 1)
    det = flat - median_filter(flat, size=(win, 1), mode="nearest")
    amp, coef = amp_at(t, det, f0)
    amp_img = amp.reshape(SIZE, SIZE)
    # 雑音の目安: f0 から ±(0.3–0.5) c/d ずらした周波数での振幅の中央値
    offs = [f0 + d for d in (-0.5, -0.4, -0.3, 0.3, 0.4, 0.5)]
    noise_img = np.median([amp_at(t, det, f)[0] for f in offs], axis=0).reshape(SIZE, SIZE)
    snr_img = amp_img / noise_img
    # 位相が揃っているか（信号源の像なら隣接画素は同位相）
    phase_img = np.arctan2(coef[1], coef[0]).reshape(SIZE, SIZE)

    # 重心: 雑音を引いた振幅のうち S/N>3 の画素で重み付け
    w = np.clip(amp_img - noise_img, 0, None) * (snr_img > 3)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    cx, cy = (float((w * xx).sum() / w.sum()), float((w * yy).sum() / w.sum())) if w.sum() > 0 else (np.nan, np.nan)
    px, py = tpf.wcs.all_world2pix(np.array(stars["ra"]), np.array(stars["dec"]), 0)
    inside = (px > -0.5) & (px < SIZE - 0.5) & (py > -0.5) & (py < SIZE - 0.5)
    d = np.hypot(px - cx, py - cy)
    order = np.argsort(np.where(inside, d, np.inf))
    me_px = tpf.wcs.all_world2pix([[me["ra"], me["dec"]]], 0)[0]
    pk = np.unravel_index(np.argmax(snr_img), snr_img.shape)
    srec = {"sector": sec, "n_frames": nt, "cadence_min": round(dt * 1440, 1),
            "peak_snr_pixel_xy": [int(pk[1]), int(pk[0])], "peak_snr": round(float(snr_img[pk]), 1),
            "n_pixels_snr_gt3": int((snr_img > 3).sum()),
            "amp_centroid_xy": [round(cx, 2), round(cy, 2)],
            "target_xy": [round(float(me_px[0]), 2), round(float(me_px[1]), 2)],
            "centroid_to_target_px": round(float(np.hypot(cx - me_px[0], cy - me_px[1])), 2),
            "nearest_stars_to_centroid": [
                {"source_id": int(stars["source_id"][k]), "G": round(float(stars["phot_g_mean_mag"][k]), 2),
                 "xy": [round(float(px[k]), 2), round(float(py[k]), 2)], "dist_px": round(float(d[k]), 2)}
                for k in order[:4] if inside[k]]}
    results["sectors"].append(srec)
    print(json.dumps(srec, ensure_ascii=False))

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.6))
    for a, img, title in ((ax[0], np.log10(np.clip(mean_img, 1, None)), "mean image (log e-/s)"),
                          (ax[1], amp_img, f"amplitude at {f0:.4f} c/d (e-/s)"),
                          (ax[2], snr_img, "amplitude S/N")):
        im = a.imshow(img, origin="lower", cmap="viridis"); plt.colorbar(im, ax=a, fraction=0.046)
        for k in np.where(inside)[0]:
            g = stars["phot_g_mean_mag"][k]
            a.plot(px[k], py[k], "o", mfc="none", mec="w", ms=max(3, 16 - g))
        a.plot(me_px[0], me_px[1], "r+", ms=14, mew=2)
        a.plot(cx, cy, "mx", ms=10, mew=2)
        a.set_title(title, fontsize=9)
    fig.suptitle(f"Gaia DR3 {sid} TESS S{sec}  red+=target, magenta x=amplitude centroid, circles=Gaia G<17")
    fig.tight_layout(); fig.savefig(PLOTS / f"{sid}_tesscut_s{sec}_f{f0:.4f}.png", dpi=90); plt.close(fig)

results["fetched_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
Path("results", f"{sid}_tesscut_f{f0:.4f}.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
