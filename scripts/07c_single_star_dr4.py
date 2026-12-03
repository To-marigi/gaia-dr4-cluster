"""手順7c（2026-12-03）: 帰属確認済みの 43 星に入らない 1 星について、DR4 の時系列に TESS の周波数を当てる（07 と同じ方法）。
最初の用途: Liu et al. 2026 のコンパクト天体候補 534269879805569280（台帳では低確度）。
  0.4650 c/d（04l で本星と判定）、0.4708 c/d（04f の値）、0.2299 c/d（04k で見つけ、04l で帰属未定）を当てる。
使い方:
  python scripts/07c_single_star_dr4.py 534269879805569280 0.4650 0.4708 0.2299
方法（07 の --local-df 0.005 と同じ）:
  各周波数の ±0.005 c/d（5e-5 c/d 刻み）で振幅が最大のところを取る。偶然に出る振幅は、無作為な 500 周波数（0.4〜25 c/d、seed 463）の
  それぞれで同じ範囲の最大を取って見積もる（p_random）。参考として、低い周波数だけ（0.1〜1.0 c/d）の無作為な周波数で見積もった
  p_random_low も出す（低い周波数は Gaia の走査のくせや長い変動で雑音が大きいかもしれないので、推測）。
  DR4 の source_id は 02b の対応（results/Collinder_463_members_p0.0_dr4vari.csv）から引く。この星団の外の星では使えない。
出力: results/Collinder_463_gaia_epoch_fit_dr4_local_<sid>.csv / .json、results/gaia_epoch_plots/<sid>_dr4_local.png
"""
import sys, json, time, datetime
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

cl = "Collinder_463"
sid = int(sys.argv[1])
freqs = [float(x) for x in sys.argv[2:]]
DF, STEP, NR = 0.005, 5e-5, 500

x = pd.read_csv(f"results/{cl}_members_p0.0_dr4vari.csv")
s4 = int(x.loc[x.dr3_source_id == sid, "dr4_source_id"].iloc[0])
raw = Path(f"data/gaia_epoch_dr4_raw/{sid}.csv")
raw.parent.mkdir(parents=True, exist_ok=True)
if not raw.exists():
    for k in range(5):
        try:
            r = requests.get("https://gea.esac.esa.int/data-server/data",
                             params={"RETRIEVAL_TYPE": "EPOCH_PHOTOMETRY", "ID": f"Gaia DR4 {s4}", "FORMAT": "CSV",
                                     "RELEASE": "Gaia DR4"}, timeout=180)
            if r.status_code == 200 and r.text.startswith("solution_id"):
                raw.write_text(r.text, encoding="utf-8"); break
            print("応答", r.status_code, flush=True)
        except Exception as e:
            print("失敗", str(e)[:100], flush=True)
        time.sleep(10 * (k + 1))
d = pd.read_csv(raw)
for c in ("g_obs_time", "g_flux", "g_flux_error"):
    d[c] = pd.to_numeric(d[c], errors="coerce")
d = d[np.isfinite(d.g_obs_time) & np.isfinite(d.g_flux)]
t = d.g_obs_time.to_numpy()
med = np.median(d.g_flux)
y = (d.g_flux.to_numpy() / med - 1) * 1e3
w = 1 / ((d.g_flux_error.to_numpy() / med * 1e3) ** 2)


def amp_many(fr):
    out = np.empty(len(fr)); W, Y = w.sum(), (w * y).sum()
    for i in range(0, len(fr), 4000):
        ph = 2 * np.pi * np.outer(fr[i:i + 4000], t); S, C = np.sin(ph), np.cos(ph); Sw, Cw = S * w, C * w
        M = np.empty((len(ph), 3, 3)); b = np.empty((len(ph), 3))
        M[:, 0, 0] = W; M[:, 0, 1] = M[:, 1, 0] = Sw.sum(1); M[:, 0, 2] = M[:, 2, 0] = Cw.sum(1)
        M[:, 1, 1] = (Sw * S).sum(1); M[:, 2, 2] = (Cw * C).sum(1); M[:, 1, 2] = M[:, 2, 1] = (Sw * C).sum(1)
        b[:, 0] = Y; b[:, 1] = Sw @ y; b[:, 2] = Cw @ y
        xx = np.linalg.solve(M, b[..., None])[..., 0]; out[i:i + 4000] = np.hypot(xx[:, 1], xx[:, 2])
    return out


def local_best(f0):
    g = np.arange(f0 - DF, f0 + DF + STEP / 2, STEP); a = amp_many(g); k = int(np.argmax(a)); return g[k], a[k]


def fit1(f):
    X = np.c_[np.ones_like(t), np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t)]
    Xw, yw = X * np.sqrt(w)[:, None], y * np.sqrt(w)
    c, *_ = np.linalg.lstsq(Xw, yw, rcond=None); res = yw - Xw @ c
    cov = np.linalg.pinv(Xw.T @ Xw) * float(res @ res) / max(1, len(t) - 3)
    A = float(np.hypot(c[1], c[2]))
    eA = float(np.sqrt(max((c[1] ** 2 * cov[1, 1] + c[2] ** 2 * cov[2, 2] + 2 * c[1] * c[2] * cov[1, 2]) / A ** 2, 0)))
    return A, eA, c


rng = np.random.default_rng(463)
rand = np.array([local_best(f)[1] for f in rng.uniform(0.4, 25, NR)])
rand_low = np.array([local_best(f)[1] for f in np.random.default_rng(463).uniform(0.1, 1.0, NR)])
rows = []
for f in freqs:
    fu, _ = local_best(f); A, eA, c = fit1(fu)
    rows.append({"source_id": sid, "dr4_source_id": s4, "n_epochs": len(t), "freq": f, "freq_used": round(float(fu), 6),
                 "gaia_amp_ppt": round(A, 3), "gaia_amp_err_ppt": round(eA, 3),
                 "p_random": round(float(np.mean(rand >= A)), 4), "rand_amp_p99_ppt": round(float(np.percentile(rand, 99)), 3),
                 "p_random_low": round(float(np.mean(rand_low >= A)), 4),
                 "rand_low_amp_p99_ppt": round(float(np.percentile(rand_low, 99)), 3)})
    ph = (t * fu) % 1
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.errorbar(np.r_[ph, ph + 1], np.r_[y, y], yerr=np.r_[w, w] ** -0.5, fmt=".", ms=4, alpha=0.6, lw=0.5)
    xx = np.linspace(0, 2, 400); ax.plot(xx, c[0] + c[1] * np.sin(2 * np.pi * xx) + c[2] * np.cos(2 * np.pi * xx), "r-")
    ax.invert_yaxis(); ax.set_xlabel(f"phase at f={fu:.5f} c/d"); ax.set_ylabel("Gaia G flux (ppt, brighter down)")
    ax.set_title(f"Gaia DR3 {sid}  N={len(t)}  A={A:.2f}±{eA:.2f} ppt", fontsize=8); fig.tight_layout()
    fig.savefig(f"results/gaia_epoch_plots/{sid}_dr4_local_{f:.4f}.png", dpi=110); plt.close(fig)
out = pd.DataFrame(rows)
base = f"results/{cl}_gaia_epoch_fit_dr4_local_{sid}"
out.to_csv(base + ".csv", index=False)
Path(base + ".json").write_text(json.dumps({"script": "07c_single_star_dr4.py", "run_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
                                            "local_df": DF, "step": STEP, "n_random": NR, "random_range": [0.4, 25], "random_range_low": [0.1, 1.0],
                                            "seed": 463, "rms_ppt": round(float(np.std(y)), 3)}, indent=1), encoding="utf-8")
print(out.to_string(index=False)); print("rms", round(float(np.std(y)), 3), "ppt")
