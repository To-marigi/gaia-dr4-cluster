"""手順4e（Collinder 463 で追加）: 使い方: python scripts/04e_hf_limits.py <source_id> ...  出力: results/col463_hf_limits.json
10 分（S52）と 200 秒（S58 以降）の組で、24 c/d からナイキストまでの S/N≥4 のピークと、帯ごとの検出限界（4×平均振幅）を出す。
04d とほぼ同じ前処理（セクターごとに正規化〈04d は軌道ごと〉、3 日幅の移動中央値を引く、5σ クリップ）。"""
import sys, json, warnings
import numpy as np
import lightkurve as lk
import pyvo
from scipy.ndimage import median_filter
from astropy.timeseries import LombScargle
warnings.filterwarnings("ignore")
tap = pyvo.dal.TAPService("https://gaia.ari.uni-heidelberg.de/tap")
res = {}
for sid in sys.argv[1:]:
    me = tap.run_sync(f"SELECT ra, dec FROM gaiadr3.gaia_source WHERE source_id={sid}").to_table()[0]
    sr = lk.search_lightcurve(f"{me['ra']} {me['dec']}", radius=10, mission="TESS", author="QLP")
    print("==", sid); res[sid] = {}
    for grp in ([18, 19], [24, 25], [52], [58, 59], [78, 79], [85, 86]):
        idx = [i for i, m in enumerate(sr.table["mission"]) if int(str(m).split()[-1]) in grp]
        if not idx:
            continue
        lcs = sr[idx].download_all(download_dir="data/tess_cache", flux_column="sap_flux")
        T, Y = [], []
        for l in lcs:
            l = l[l.quality == 0].remove_nans()
            t = l.time.value; y = l.flux.value / np.nanmedian(l.flux.value) - 1
            dt = np.median(np.diff(t)); y = y - median_filter(y, size=max(3, int(round(3 / dt)) | 1), mode="nearest")
            k = np.abs(y - np.median(y)) < 5 * 1.4826 * np.median(np.abs(y - np.median(y)))
            T.append(t[k]); Y.append(y[k])
        t, y = np.concatenate(T), np.concatenate(Y)
        cad = np.median(np.diff(t)); nyq = 0.5 / cad
        f = np.arange(0.4, nyq - 0.5, 0.2 / (t.max() - t.min()))
        p = LombScargle(t, y, normalization="psd").power(f, method="fast")
        amp = np.sqrt(4 * p / len(t)) * 1e3
        lim = {}
        for lo, hi in ((0.4, 5), (5, 24), (24, nyq - 0.5)):
            w = (f >= lo) & (f < hi)
            if w.sum():
                lim[f"{lo:g}-{hi:.0f}"] = round(4 * float(np.mean(amp[w])), 3)
        # 24 c/d より上の S/N≥4 のピーク（局所 ±1 c/d の平均振幅で割る）
        peaks = []
        w = np.where(f >= 24)[0]
        if len(w):
            a = amp[w]; ff = f[w]
            loc = np.convolve(a, np.ones(int(2 / (ff[1] - ff[0]))) / int(2 / (ff[1] - ff[0])), mode="same")
            snr = a / loc
            cand = np.where((snr >= 4) & (a == np.maximum.reduce([a, np.roll(a, 1), np.roll(a, -1)])))[0]
            for j in cand[np.argsort(-a[cand])][:5]:
                peaks.append((round(float(ff[j]), 4), round(float(a[j]), 3), round(float(snr[j]), 1)))
        g = "+".join(map(str, grp))
        res[sid][g] = {"cadence_min": round(cad * 1440, 1), "nyquist_c/d": round(nyq, 1), "limit_4x_mean_amp_ppt": lim, "peaks_above_24_snr4": peaks}
        print(f"  S{g} cad {cad*1440:.1f} min nyq {nyq:.0f} | 検出限界 {lim} | >24 c/d S/N≥4: {peaks}")
json.dump(res, open("results/col463_hf_limits.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
