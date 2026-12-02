"""手順7（試作、2026-11-30）: TESS で「本星の変光」と確かめた周波数が、Gaia 自身の時系列（G 等級の各通過）でも見えるかを調べる。
周期を探し直すのではなく、TESS で決まった周波数に正弦波を当てはめる（Gaia は 5 年で数十〜数百点しかないので、
決まった周波数での当てはめのほうが小さい振幅まで拾える）。

いまは DR3 で試す。DR3 の時系列（epoch photometry）は変光と判定された星にしか出ていないので、対象は
「台帳で帰属確認済み（attributed）かつ DR3 の時系列がある星」だけ（Collinder 463 では 5 星の見込み）。
DR4 では全天体の時系列が出る予定（推測）なので、取り出し口を --epoch-dir（自分で落としたファイル）に切り替えて 43 星全部に回す。

使い方:
  python scripts/07_gaia_epoch_fit.py Collinder_463                       # DR3（VizieR I/355/epphot、CfA ミラー）
  python scripts/07_gaia_epoch_fit.py Collinder_463 --epoch-dir data/gaia_epoch_dr4 --tag _dr4
        （<dir>/<source_id>.csv に time[日], flux[e-/s], flux_error 列があるもの。DR4 の形式が出たら合わせる）
出力:
  results/<cl>_gaia_epoch_fit<tag>.csv  … 星 × TESS の周波数ごとの Gaia での振幅・誤差・偶然に出る確率
  results/<cl>_gaia_epoch_fit<tag>.meta.json
  results/gaia_epoch_plots/<source_id><tag>.png … 一番強い TESS の周波数で畳んだ Gaia の光度曲線
  data/gaia_epoch_dr3/<source_id>.tsv … 取ってきた DR3 の時系列（取り直せるので gitignore）

方法:
  - G の各通過のうち、変光解析で外された点（GrVFlag=1）と、流量が無いものを除く。noisyFlag の点は残し、件数を記録する。
  - 相対流量 y = FG / 中央値 − 1（ppt）。時刻は TimeG（JD−2455197.5）。
  - その星の TESS で再現した周波数（振幅が不安定なものを除く）ごとに、1 周波数ずつ重み付き最小二乗で当てる（定数＋sin・cos）。
    これを主な値（gaia_amp_ppt）にする。点が 50 前後しかないので、周波数を全部同時に当てると自由度が足りず、
    弱い周波数の振幅が膨らむ（試作の 1 回目で、全部同時だと TESS との比が 5〜8 倍になるものが出た）。
    参考として、TESS で強い順に上位 N_SIM=3 個だけを同時に当てた振幅も gaia_amp_sim_ppt に残す。
  - 誤差は最小二乗の形式誤差を残差のばらつきで補正したもの。
  - Gaia の間引かれた観測では形式誤差は当てにならないので、0.4〜25 c/d から無作為に選んだ 500 個の周波数で同じ当てはめをして、
    TESS の周波数での振幅以上が偶然に出る割合（p_random）も出す。p_random < 0.01 を「Gaia でも見える」の目安にする。
  - Gaia の G は TESS より青い帯域なので、脈動の振幅は TESS より大きく出るのが普通（推測）。比 amp_ratio_gaia_tess も出す。
注意:
  - 時刻の系（Gaia は TCB の JD、TESS は BTJD）が違うので、位相は比べない。周波数と振幅だけを見る。
  - 25 c/d を超える周波数は、Gaia の 1 回の通過の中での平均化（約 40 秒×9 CCD）で弱まることは少ないが、間引きが強いので p_random は甘めに読む。
"""
import sys, io, json, argparse, datetime
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("cluster")
ap.add_argument("--epoch-dir", default=None)
ap.add_argument("--tag", default="")
ap.add_argument("--ids", nargs="*", type=int, default=None)
ap.add_argument("--n-random", type=int, default=500)
ap.add_argument("--local-df", type=float, default=0.0,
                help="0 なら TESS の周波数そのもの。>0 なら ±local-df c/d の範囲で振幅が最大の周波数を取る（無作為な周波数も同じ扱い）")
args = ap.parse_args()
cl = args.cluster
rng = np.random.default_rng(463)
N_SIM = 3
VIZ = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
CACHE = Path("data/gaia_epoch_dr3"); CACHE.mkdir(parents=True, exist_ok=True)
PLOTS = Path("results/gaia_epoch_plots"); PLOTS.mkdir(parents=True, exist_ok=True)

fin = pd.read_csv(f"results/{cl}_tess_census_final.csv")
frq = pd.read_csv(f"results/{cl}_tess_freqs.csv")
targets = fin[fin.final_class == "attributed"]
if args.ids:
    targets = targets[targets.source_id.isin(args.ids)]


def load_dr3(sid):
    p = CACHE / f"{sid}.tsv"
    if not p.exists():
        r = requests.get(VIZ, params={"-source": "I/355/epphot", "Source": str(sid), "-out.max": "unlimited",
                                      "-out": "Source,TimeG,FG,e_FG,noisyFlag,GrVFlag"}, timeout=120)
        r.raise_for_status()
        p.write_text(r.text, encoding="utf-8")
    lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l and not l.startswith("#")]
    if len(lines) <= 3:
        return None
    df = pd.read_csv(io.StringIO("\n".join([lines[0]] + lines[3:])), sep="\t")
    df.columns = [c.strip() for c in df.columns]
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    n_all = len(df)
    df = df[np.isfinite(df.TimeG) & np.isfinite(df.FG) & np.isfinite(df.e_FG) & (df.GrVFlag != 1)]
    return pd.DataFrame({"t": df.TimeG, "f": df.FG, "e": df.e_FG, "noisy": df.noisyFlag}).reset_index(drop=True), n_all


def load_dir(sid):
    p = Path(args.epoch_dir) / f"{sid}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    for c in ("time", "flux", "flux_error"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[np.isfinite(df.time) & np.isfinite(df.flux)]
    return pd.DataFrame({"t": df.time, "f": df.flux, "e": df.get("flux_error", pd.Series(np.ones(len(df)))),
                         "noisy": 0}).reset_index(drop=True), len(df)


def fit(t, y, w, fs):
    cols = [np.ones_like(t)]
    for f in fs:
        cols += [np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t)]
    X = np.column_stack(cols)
    Xw, yw = X * np.sqrt(w)[:, None], y * np.sqrt(w)
    coef, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    res = yw - Xw @ coef
    dof = max(1, len(t) - X.shape[1])
    s2 = float(res @ res) / dof
    cov = np.linalg.pinv(Xw.T @ Xw) * s2
    amps, errs = [], []
    for k in range(len(fs)):
        a, b = coef[1 + 2 * k], coef[2 + 2 * k]
        A = float(np.hypot(a, b))
        va, vb, cab = cov[1 + 2 * k, 1 + 2 * k], cov[2 + 2 * k, 2 + 2 * k], cov[1 + 2 * k, 2 + 2 * k]
        eA = float(np.sqrt(max((a * a * va + b * b * vb + 2 * a * b * cab) / max(A * A, 1e-30), 0)))
        amps.append(A); errs.append(eA)
    return amps, errs, coef


def amp_many(t, y, w, freqs, chunk=4000):
    """1 周波数ずつの重みつき最小二乗（定数 + sin + cos）の振幅を、多数の周波数でまとめて計算する。"""
    out = np.empty(len(freqs))
    W, Y = w.sum(), (w * y).sum()
    for i in range(0, len(freqs), chunk):
        ph = 2 * np.pi * np.outer(freqs[i:i + chunk], t)
        S, C = np.sin(ph), np.cos(ph)
        Sw, Cw = S * w, C * w
        M = np.empty((len(ph), 3, 3)); b = np.empty((len(ph), 3))
        M[:, 0, 0] = W; M[:, 0, 1] = M[:, 1, 0] = Sw.sum(1); M[:, 0, 2] = M[:, 2, 0] = Cw.sum(1)
        M[:, 1, 1] = (Sw * S).sum(1); M[:, 2, 2] = (Cw * C).sum(1); M[:, 1, 2] = M[:, 2, 1] = (Sw * C).sum(1)
        b[:, 0] = Y; b[:, 1] = Sw @ y; b[:, 2] = Cw @ y
        x = np.linalg.solve(M, b[..., None])[..., 0]
        out[i:i + chunk] = np.hypot(x[:, 1], x[:, 2])
    return out


def local_best(t, y, w, f0, df, step=5e-5):
    """f0 ± df の格子で振幅が最大の周波数と振幅。"""
    g = np.arange(f0 - df, f0 + df + step / 2, step)
    a = amp_many(t, y, w, g)
    k = int(np.argmax(a))
    return g[k], a[k]


rows, skipped = [], []
for _, s in targets.iterrows():
    sid = int(s.source_id)
    got = load_dir(sid) if args.epoch_dir else load_dr3(sid)
    if got is None:
        skipped.append(sid); continue
    d, n_all = got
    fs_tab = frq[(frq.source_id == sid) & (~frq.unstable_amp.astype(bool))].sort_values("amp_ppt_median", ascending=False)
    if d is None or len(d) < 15 or fs_tab.empty:
        skipped.append(sid); continue
    med = np.median(d.f)
    t, y = d.t.to_numpy(), (d.f.to_numpy() / med - 1) * 1e3
    w = 1 / ((d.e.to_numpy() / med * 1e3) ** 2)
    fs = fs_tab.freq.to_list()
    sim_amps, _, _ = fit(t, y, w, fs[:N_SIM])
    # 偶然に出る振幅の分布（1 周波数ずつ、無作為な周波数で）
    rcen = rng.uniform(0.4, 25, args.n_random)
    if args.local_df > 0:
        rand = np.array([local_best(t, y, w, f, args.local_df)[1] for f in rcen])
    else:
        rand = np.array([fit(t, y, w, [f])[0][0] for f in rcen])
    for k, (f, (_, r)) in enumerate(zip(fs, fs_tab.iterrows())):
        f_used = local_best(t, y, w, f, args.local_df)[0] if args.local_df > 0 else f
        (A,), (eA,), c1 = fit(t, y, w, [f_used])  # 1 周波数ずつ（無作為分布と同じ条件）
        if k == 0:
            coef = c1
        rows.append({"source_id": sid, "Gmag": round(float(s.Gmag), 3), "dr3_flag": s.dr3_flag, "n_epochs": len(d),
                     "n_epochs_raw": n_all, "n_noisy": int(np.nansum(d.noisy)), "freq": f, "freq_used": round(float(f_used), 6),
                     "tess_amp_ppt": r.amp_ppt_median, "gaia_amp_ppt": round(A, 3), "gaia_amp_err_ppt": round(eA, 3),
                     "gaia_snr": round(A / eA, 2) if eA > 0 else None,
                     "gaia_amp_sim_ppt": round(sim_amps[k], 3) if k < N_SIM else None,
                     "p_random": round(float(np.mean(rand >= A)), 4),
                     "rand_amp_p99_ppt": round(float(np.percentile(rand, 99)), 3),
                     "amp_ratio_gaia_tess": round(A / r.amp_ppt_median, 2),
                     "rms_ppt": round(float(np.std(y)), 3)})
    # 図: 一番強い TESS の周波数で畳む
    f0 = rows[-len(fs)]["freq_used"]
    ph = (t * f0) % 1
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.errorbar(np.r_[ph, ph + 1], np.r_[y, y], yerr=np.r_[1 / np.sqrt(w), 1 / np.sqrt(w)], fmt=".", ms=4, alpha=0.6, lw=0.5)
    xx = np.linspace(0, 2, 400)
    a, b = coef[1], coef[2]
    ax.plot(xx, coef[0] + a * np.sin(2 * np.pi * xx) + b * np.cos(2 * np.pi * xx), "r-", lw=1.5)
    ax.invert_yaxis(); ax.set_xlabel(f"phase at TESS f={f0:.4f} c/d"); ax.set_ylabel("Gaia G flux (ppt, brighter down)")
    A0, eA0 = rows[-len(fs)]["gaia_amp_ppt"], rows[-len(fs)]["gaia_amp_err_ppt"]
    ax.set_title(f"Gaia {sid}  N={len(d)}  A_gaia={A0:.2f}±{eA0:.2f} ppt  A_TESS={fs_tab.amp_ppt_median.iloc[0]:.2f} ppt", fontsize=8)
    fig.tight_layout(); fig.savefig(PLOTS / f"{sid}{args.tag}.png", dpi=110); plt.close(fig)

out = pd.DataFrame(rows)
dst = Path(f"results/{cl}_gaia_epoch_fit{args.tag}.csv")
out.to_csv(dst, index=False)
meta = {"script": "07_gaia_epoch_fit.py", "run_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "source": args.epoch_dir or "VizieR I/355/epphot (vizier.cfa.harvard.edu)", "n_targets_attributed": len(targets),
        "n_with_epochs": int(out.source_id.nunique()) if len(out) else 0, "n_skipped_no_epochs": len(skipped),
        "n_freqs": len(out), "n_freqs_p_random_lt_0.01": int((out.p_random < 0.01).sum()) if len(out) else 0,
        "n_random": args.n_random, "random_freq_range": [0.4, 25], "seed": 463, "local_df": args.local_df}
Path(str(dst).replace(".csv", ".meta.json")).write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(meta, ensure_ascii=False))
pd.set_option("display.width", 220)
if len(out):
    print(out[["source_id", "Gmag", "dr3_flag", "n_epochs", "freq", "tess_amp_ppt", "gaia_amp_ppt", "gaia_amp_err_ppt",
               "gaia_snr", "p_random", "amp_ratio_gaia_tess"]].to_string(index=False))
