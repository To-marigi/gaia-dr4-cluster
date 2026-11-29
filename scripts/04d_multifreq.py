"""手順4d: TESS QLP 光度曲線の多周波数解析（プリホワイトニング）。
使い方: python scripts/04d_multifreq.py <Gaia DR3 source_id>
出力: results/<source_id>_multifreq.csv（セクター組ごとの周波数）、results/<source_id>_multifreq.json（要約）、
      results/step4_plots/<source_id>_multifreq.png

方法:
  - QLP の sap_flux を使う（kspsap_flux は 0.5 d 程度のスプラインで変動を消すので、0.74 d 周期の信号が弱まる）。
  - 軌道（orbitid）ごとに正規化し、3 日幅の移動中央値を引いてゆっくりした系統変動を除く。
    このため 0.4 c/d より低い周波数は解析しない。
  - 連続したセクターをまとめた組ごとにプリホワイトニング:
      振幅スペクトルの最大ピークを取る → 全周波数を同時に非線形最小二乗で当て直す → 残差で繰り返す。
      停止条件: S/N < 4（S/N = ピーク振幅 / 残差スペクトルの ±1 c/d の平均振幅、Breger+1993 の目安）。
  - 組をまたいで同じ周波数（許容 1.5/T、T は組の観測期間）が 3 組以上で出たものを「再現した周波数」とする。
    年をまたいで全データをつなぐと 1 年ごとの空白でエイリアスが出るので、つなげた解析はしない。
"""
import sys, json, datetime, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import lightkurve as lk
import pyvo
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from astropy.timeseries import LombScargle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
sid = int(sys.argv[1])
FMIN, FMAX = 0.4, 24.0
SNR_STOP, MAXF = 4.0, 20
MIN_GROUPS = 3
CACHE = Path("data/tess_cache"); PLOTS = Path("results/step4_plots")
tap = pyvo.dal.TAPService("https://gaia.ari.uni-heidelberg.de/tap")
me = tap.run_sync(f"SELECT ra, dec FROM gaiadr3.gaia_source WHERE source_id={sid}").to_table()[0]
sr = lk.search_lightcurve(f"{me['ra']} {me['dec']}", radius=10, mission="TESS", author="QLP")
secs = sorted(int(str(m).split()[-1]) for m in sr.table["mission"])

# 連続したセクター（番号が 1 違い）を組にする
groups, cur = [], [secs[0]]
for s in secs[1:]:
    if s == cur[-1] + 1:
        cur.append(s)
    else:
        groups.append(cur); cur = [s]
groups.append(cur)


def load(sectors):
    ts, ys = [], []
    for i, m in enumerate(sr.table["mission"]):
        if int(str(m).split()[-1]) not in sectors:
            continue
        lc = sr[i].download(download_dir=str(CACHE), flux_column="sap_flux")
        lc = lc[(lc.quality == 0)].remove_nans()
        for orb in np.unique(lc["orbitid"]):
            o = lc[lc["orbitid"] == orb]
            t = o.time.value; y = o.flux.value / np.nanmedian(o.flux.value) - 1
            dt = np.median(np.diff(t)); win = max(3, int(round(3.0 / dt)) | 1)
            y = y - median_filter(y, size=win, mode="nearest")
            k = np.abs(y - np.median(y)) < 5 * 1.4826 * np.median(np.abs(y - np.median(y)))
            ts.append(t[k]); ys.append(y[k])
    return np.concatenate(ts), np.concatenate(ys)


def model(p, t):
    n = len(p) // 3
    out = np.full_like(t, p[-1] if len(p) % 3 else 0.0)
    for i in range(n):
        f, a, ph = p[3 * i: 3 * i + 3]
        out += a * np.sin(2 * np.pi * (f * t + ph))
    return out


def amp_spec(t, y, freq):
    ls = LombScargle(t, y, fit_mean=True, center_data=True, normalization="psd")
    pw = ls.power(freq, method="fast")
    return np.sqrt(4 * pw / len(t))          # 正弦波の半振幅に換算


rows, spectra = [], {}
for g in groups:
    t, y = load(g)
    T = t.max() - t.min()
    t0 = t.min(); tt = t - t0
    df = 1.0 / T / 10
    freq = np.arange(FMIN, FMAX, df)
    params, resid = [], y.copy()
    spec0 = amp_spec(tt, y, freq)
    for it in range(MAXF):
        A = amp_spec(tt, resid, freq)
        # 既に取った周波数から 1.5/T 以内（分解できない範囲、Loumos & Deeming 1978）のピークは選ばない
        Am = A.copy()
        for q in params[0::3]:
            Am[np.abs(freq - q) <= 1.5 / T] = 0
        k = int(np.argmax(Am))
        win = np.abs(freq - freq[k]) <= 1.0
        snr = A[k] / np.mean(A[win])
        if snr < SNR_STOP:
            break
        # 初期位相は残差への線形当てはめから
        X = np.column_stack([np.sin(2 * np.pi * freq[k] * tt), np.cos(2 * np.pi * freq[k] * tt)])
        c, *_ = np.linalg.lstsq(X, resid, rcond=None)
        params += [freq[k], np.hypot(*c), np.arctan2(c[1], c[0]) / (2 * np.pi)]
        p0 = np.array(params + [0.0])
        # 周波数は初期値 ±0.5/T、振幅は 0–0.1 に制限（近い周波数どうしの発散を防ぐ）
        lo, hi = [], []
        for q in range(len(params) // 3):
            f_, a_, _ = params[3 * q: 3 * q + 3]
            lo += [f_ - 0.5 / T, 0.0, -np.inf]; hi += [f_ + 0.5 / T, 0.1, np.inf]
        p0[1::3][:len(params) // 3] = np.clip(p0[1::3][:len(params) // 3], 1e-6, 0.099)
        fit = least_squares(lambda p: model(p, tt) - y, p0, x_scale="jac", bounds=(lo + [-1], hi + [1]))
        params = list(fit.x[:-1])
        resid = y - model(fit.x, tt)
    sigma = np.std(resid); N = len(tt)
    for i in range(len(params) // 3):
        f, a, ph = params[3 * i: 3 * i + 3]
        if a < 0:
            a = -a
        A = amp_spec(tt, resid, freq); win = np.abs(freq - f) <= 1.0
        rows.append({"group": "+".join(map(str, g)), "T_days": round(T, 1), "n_points": N,
                     "order": i + 1, "freq_c/d": round(f, 5), "amp_ppt": round(a * 1e3, 3),
                     "snr": round(a / np.mean(A[win]), 1),
                     # Montgomery & O'Donoghue (1999) の周波数誤差
                     "freq_err_c/d": round(np.sqrt(6) / (np.pi * T) * sigma / (a * np.sqrt(N)), 5),
                     "resolution_1.5/T": round(1.5 / T, 4)})
    spectra["+".join(map(str, g))] = (freq, spec0, [r for r in rows if r["group"] == "+".join(map(str, g))])
    print(f"S{'+'.join(map(str, g))}: T={T:.1f} d, N={N}, {len(params)//3} 周波数, 残差 rms {sigma*1e3:.2f} ppt")

df_ = pd.DataFrame(rows)
# 当て直しで 1.5/T 以内に寄った周波数の組は「分解しきれていない」印を付ける
df_["unresolved_with"] = ""
for g, sub in df_.groupby("group"):
    for i in sub.index:
        near = sub[(sub.index != i) & ((sub["freq_c/d"] - sub.loc[i, "freq_c/d"]).abs() <= sub.loc[i, "resolution_1.5/T"])]
        df_.loc[i, "unresolved_with"] = ";".join(f"{x:.5f}" for x in near["freq_c/d"])
# 組をまたいだ照合: 強い順に代表周波数を取り、許容内の他組の周波数を束ねる
clusters = []
used = set()
for i in df_.sort_values("amp_ppt", ascending=False).index:
    if i in used:
        continue
    f = df_.loc[i, "freq_c/d"]
    members = [i]
    for g in df_.group.unique():
        if g == df_.loc[i, "group"]:
            continue
        sub = df_[(df_.group == g) & (~df_.index.isin(used | {i}))]
        tol = max(df_.loc[i, "resolution_1.5/T"], sub["resolution_1.5/T"].max() if len(sub) else 0)
        if len(sub):
            j = (sub["freq_c/d"] - f).abs().idxmin()
            if abs(sub.loc[j, "freq_c/d"] - f) <= tol:
                members.append(j)
    used |= set(members)
    m = df_.loc[members]
    clusters.append({"freq_mean_c/d": round(float(m["freq_c/d"].mean()), 4),
                     "freq_std_c/d": round(float(m["freq_c/d"].std(ddof=0)), 4),
                     "n_groups": int(m.group.nunique()), "groups": sorted(m.group.tolist()),
                     "amp_ppt_median": round(float(m["amp_ppt"].median()), 2),
                     "amp_ppt_range": [float(m["amp_ppt"].min()), float(m["amp_ppt"].max())]})
clusters = sorted(clusters, key=lambda c: (-c["n_groups"], -c["amp_ppt_median"]))
robust = [c for c in clusters if c["n_groups"] >= MIN_GROUPS]

# 再現した周波数どうしの結合（n f_i ± m f_j）を確認
fr = [c["freq_mean_c/d"] for c in robust]
combos = []
for k, fk in enumerate(fr):
    for i, fi in enumerate(fr):
        for j, fj in enumerate(fr):
            if len({i, j, k}) < 3 and not (i == j != k):
                continue
            for n, m in ((2, 0), (1, 1), (1, -1)):
                if i == j and m != 0:
                    continue
                val = n * fi + m * fj
                if abs(val - fk) <= 0.03 and k not in (i, j):
                    combos.append(f"f{k+1}≈{n}f{i+1}{'+' if m > 0 else '-' if m < 0 else ''}{'' if m == 0 else f'f{j+1}'}")
combos = sorted(set(combos))

stem = f"{sid}_multifreq"
df_.to_csv(Path("results") / f"{stem}.csv", index=False)
summary = {"source_id": sid, "data": "TESS QLP sap_flux", "sector_groups": ["+".join(map(str, g)) for g in groups],
           "freq_range_c/d": [FMIN, FMAX], "snr_stop": SNR_STOP, "min_groups_for_robust": MIN_GROUPS,
           "robust_frequencies": robust, "combination_candidates": combos, "all_clusters": clusters,
           "note": "TESS の 21″ 画素では近傍星の光が混ざるので、振幅は下限（薄められている）",
           "fetched_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
Path("results", f"{stem}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

fig, axes = plt.subplots(len(groups), 1, figsize=(10, 2.2 * len(groups)), sharex=True)
for ax, (g, (freq, spec, rr)) in zip(np.atleast_1d(axes), spectra.items()):
    ax.plot(freq, spec * 1e3, lw=0.5, c="k")
    for r in rr:
        ax.axvline(r["freq_c/d"], c="r", lw=0.6, ls=":")
    for c in robust:
        ax.axvline(c["freq_mean_c/d"], c="b", lw=0.8, alpha=0.4)
    ax.set_ylabel("amp (ppt)"); ax.set_title(f"S{g}", fontsize=8, loc="left"); ax.set_xlim(FMIN, 6)
axes[-1].set_xlabel("frequency (c/d)")
fig.suptitle(f"Gaia DR3 {sid} TESS QLP: red=prewhitened per group, blue=robust (>= {MIN_GROUPS} groups)")
fig.tight_layout(); fig.savefig(PLOTS / f"{sid}_multifreq.png", dpi=90); plt.close(fig)
print(json.dumps({"robust": robust, "combos": combos}, ensure_ascii=False, indent=1))
