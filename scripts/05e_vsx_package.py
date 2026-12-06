"""手順5e（2026-12-06）: VSX 提出用の数字を星ごとに揃える（Collinder 463、05d の段 A の 4 星）。
提出そのものはユーザーが自分で行う。ここでは数字と添付ファイルを作るだけ。台帳の分類は変えない。
使い方:
  python scripts/05e_vsx_package.py                 # 段 A の 4 星
  python scripts/05e_vsx_package.py --ids 5344...   # 星を指定
出力（results/vsx/）:
  Collinder_463_vsx_submission.csv / .meta.json … 星ごとの提出項目
  <sid>_tess_lc.csv  … 添付用の TESS 光度曲線（BJD_TDB、相対フラックス）
  <sid>_gaia_dr4_epochs.csv … 添付用の Gaia DR4 G 時系列（BJD、G 等級）
  <sid>_phase.png … TESS と Gaia DR4 を同じ周期・同じエポックで畳んだ図
方法（結果を見る前に決めた）:
  - TESS: QLP の sap_flux、品質フラグ 0、セクターごとに中央値で割り、10 日幅の移動中央値を引く（04k で 10 日と 30 日の
    振幅がほぼ同じだった。周期 2.3 日の星もいるので 04f の 3 日より長くする）。全セクターをまとめて使う。
  - 周波数（2026-12-06 に一度やり直した。下の「変更」）: 季節（2 セクター以内の間隔で続くセクターの塊）ごとに、
    05d の top_freq の ±0.02 c/d を探して振幅最大を取り、基本＋倍音（2f）を非線形最小二乗で当てて f と誤差（共分散から、
    白色雑音の仮定なので過小の可能性、推測）を出す。周期と極大のエポックは、f の誤差がいちばん小さい季節（基準の季節）の値を使う。
    季節ごとの周期のばらつき（誤差 0.001 c/d 未満の季節の標準偏差）を period_scatter_d として並べ、周期の本当の不確かさの目安にする。
  - 変更: 最初は全セクター（約 1870 日）を一括で当てた。形式誤差は 1e-6 日になったが、季節ごとの周波数が誤差の 10 倍以上ばらつき
    （例 534294210800172160 で 1.0686〜1.0744 c/d）、隣のエイリアスの山も主の山の 0.88〜0.91 倍あった。信号の位相が年をまたいで
    保たれていない（斑点の自転や近い周波数のうなり、推測）ので、一括の周期は使わず季節ごとに変えた。
  - 振幅: 基準の季節の基本波の半振幅 A（ppt、相対フラックス）と、季節ごとの半振幅の中央値。両振幅は基準の季節のモデル（f＋2f）の最大−最小。
    等級の範囲: 平均 G に、モデルの最大・最小のフラックスを等級に直した差を足したもの（TESS 帯の振幅を G に当てはめた
    近似。TESS の画素は隣の星の光も含むので振幅は薄まりうる。Gaia 時系列の振幅も並べて書く）。
  - 極大のエポック: 基準の季節のモデルが最も明るくなる時刻のうち、その季節のデータの中央に一番近いもの（BJD_TDB）。
    位相が年をまたいで保たれないので、このエポックと周期で畳めるのは基準の季節の前後だけ（推測）。
  - Gaia DR4: data/gaia_epoch_dr4/<sid>.csv（07b で取得、時刻は Gaia の BJD−2455197.5、TCB。TDB との差は数十秒で無視）。
    基準の f の ±0.005 c/d を探し直して（07 の --local-df 0.005 と同じ）f と 2f を当て、G の半振幅を出す。図の Gaia 側の位相は TESS と揃わない。
  - V 等級は観測値ではなく、Gaia G と BP−RP からの換算（Riello et al. 2021 の多項式）。
  - 座標は Gaia DR3（元期 2016.0）。J2000 元期 2000.0 へ固有運動で戻した値も出す。
"""
import argparse, json, datetime, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
CL = "Collinder_463"
CACHE_DIR = "data/tess_cache"
OUT = Path("results/vsx"); OUT.mkdir(parents=True, exist_ok=True)
HP_DAYS, DF, STEP = 10.0, 0.005, 1e-6
TAPS = ["https://gea.esac.esa.int/tap-server/tap", "https://gaia.ari.uni-heidelberg.de/tap"]
TYPE_NOTE = {  # 型の見立て（推測）。光度曲線と色から。ユーザーが最終的に決める
    534451647121364608: "ROT: or ELL:（P=2.28 d、倍音 2f が強い非正弦の形、BP−RP 0.46。δ Sct/γ Dor の周期ではない）",
    534294210800172160: "GDOR:（1.07 c/d と 1.20 c/d の近い 2 周波数、BP−RP 0.86 は γ Dor 帯より赤め。DR4 の分類は SOLARLIKE なので ROT の可能性も）",
    534355233695381632: "GDOR:（2.87 c/d ほか複数周波数。10.4・11.6 c/d もあり δ Sct との混成の可能性。DR4 の分類は SOLARLIKE）",
    534354409061667072: "GDOR: or ROT:（3.12 c/d の 1 周波数。BP−RP 0.96。DR4 の分類は SOLARLIKE）",
}


def tap_query(q):
    import pyvo
    err = None
    for url in TAPS:
        for _ in range(2):
            try:
                return pyvo.dal.TAPService(url).run_sync(q).to_table().to_pandas()
            except Exception as e:
                err = e
    raise err


def model(p, t, nh):
    f, c0 = p[0], p[1]
    y = np.full_like(t, c0)
    for k in range(nh):
        y += p[2 + 2 * k] * np.sin(2 * np.pi * (k + 1) * f * t) + p[3 + 2 * k] * np.cos(2 * np.pi * (k + 1) * f * t)
    return y


def lin_fit(t, y, f, nh, w=None):
    cols = [np.ones_like(t)]
    for k in range(nh):
        cols += [np.sin(2 * np.pi * (k + 1) * f * t), np.cos(2 * np.pi * (k + 1) * f * t)]
    X = np.column_stack(cols)
    sw = np.ones_like(t) if w is None else np.sqrt(w)
    c, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    res = (y - X @ c) * sw
    cov = np.linalg.pinv((X * sw[:, None]).T @ (X * sw[:, None])) * float(res @ res) / max(1, len(t) - X.shape[1])
    return c, cov


def amp_grid(t, y, fr):
    out = np.empty(len(fr))
    for i, f in enumerate(fr):
        c, _ = lin_fit(t, y, f, 1); out[i] = np.hypot(c[1], c[2])
    return out


def semi_amp_err(c, cov, k):
    a, b = c[1 + 2 * k], c[2 + 2 * k]; A = np.hypot(a, b)
    va, vb, cab = cov[1 + 2 * k, 1 + 2 * k], cov[2 + 2 * k, 2 + 2 * k], cov[1 + 2 * k, 2 + 2 * k]
    return float(A), float(np.sqrt(max((a * a * va + b * b * vb + 2 * a * b * cab) / A ** 2, 0)))


def load_tess(tic, ra, dec):
    import lightkurve as lk
    from scipy.ndimage import median_filter
    sr = lk.search_lightcurve(f"{ra} {dec}", radius=10, mission="TESS", author="QLP")
    sr = sr[[str(n).endswith(str(int(tic))) for n in sr.table["target_name"]]]
    lcs = sr.download_all(download_dir=CACHE_DIR, flux_column="sap_flux")
    T, Y, S = [], [], []
    for lc in lcs:
        lc = lc[(lc.quality.value == 0) & np.isfinite(lc.flux.value)]
        t = lc.time.value; y = lc.flux.value / np.nanmedian(lc.flux.value) - 1
        dt = np.median(np.diff(t)); n = max(3, int(round(HP_DAYS / dt)) | 1)
        y = y - median_filter(y, size=n, mode="nearest")
        T.append(t); Y.append(y); S.append(np.full(len(t), lc.sector))
    return np.concatenate(T), np.concatenate(Y), np.concatenate(S)


def seasons(sec):
    us = sorted(set(sec)); out, cur = [], [us[0]]
    for s in us[1:]:
        if s - cur[-1] <= 2:
            cur.append(s)
        else:
            out.append(cur); cur = [s]
    out.append(cur)
    return out


def riello_v(g, bprp):
    x = bprp
    return g - (-0.02704 + 0.01424 * x - 0.2156 * x ** 2 + 0.01426 * x ** 3)


def process(r, astro):
    sid = int(r.source_id)
    t, y, sec = load_tess(r.tic, r.ra, r.dec)
    f0 = float(r.top_freq)
    nh = 2
    ph = np.linspace(0, 1, 2001)
    sea = []
    for ss_ in seasons(sec):
        k = np.isin(sec, ss_); tt, yy = t[k], y[k]
        gg = np.arange(f0 - 0.02, f0 + 0.02, 1e-5); aa = amp_grid(tt, yy, gg); fs = gg[int(np.argmax(aa))]
        cc, _ = lin_fit(tt, yy, fs, nh)
        rr = least_squares(lambda p: model(p, tt, nh) - yy, np.r_[fs, cc])
        JJ = rr.jac; s2 = float(rr.fun @ rr.fun) / (len(tt) - len(rr.x))
        ef_ = float(np.sqrt(np.linalg.pinv(JJ.T @ JJ)[0, 0] * s2))
        cs, covs = lin_fit(tt, yy, rr.x[0], nh)
        sea.append({"secs": ss_, "f": float(rr.x[0]), "ef": ef_, "A": semi_amp_err(cs, covs, 0)[0], "k": k})
    ref = min(sea, key=lambda d: d["ef"])
    f, ef, k = ref["f"], ref["ef"], ref["k"]
    tr, yr = t[k], y[k]
    cf, covf = lin_fit(tr, yr, f, nh)
    A1, eA1 = semi_amp_err(cf, covf, 0); A2, _ = semi_amp_err(cf, covf, 1)
    m = model(np.r_[f, cf], ph / f, nh) - cf[0]
    p2p = float(m.max() - m.min())
    tmid = float(np.median(tr)); phmax = ph[int(np.argmax(m))]
    n = np.round(tmid * f - phmax); tmax = (n + phmax) / f
    good = [d for d in sea if d["ef"] < 1e-3]
    pscat = float(np.std([1 / d["f"] for d in good], ddof=1)) if len(good) > 1 else np.nan
    sea_txt = ";".join(f"S{d['secs'][0]}-{d['secs'][-1]}:{d['f']:.6f}±{d['ef']:.6f}({d['A']*1e3:.2f}ppt)" for d in sea)
    # Gaia DR4
    g = pd.read_csv(f"data/gaia_epoch_dr4/{sid}.csv")
    for col in ("time", "flux", "flux_error"):
        g[col] = pd.to_numeric(g[col], errors="coerce")
    g = g[np.isfinite(g.time) & np.isfinite(g.flux)]
    gt = g.time.to_numpy() + 2455197.5 - 2457000  # BTJD 相当
    gm = np.median(g.flux); gy = g.flux.to_numpy() / gm - 1; gw = 1 / (g.flux_error.to_numpy() / gm) ** 2
    gg = np.arange(f - 0.005, f + 0.005 + 2.5e-5, 5e-5)
    ga = [np.hypot(*lin_fit(gt, gy, x, 1, gw)[0][1:3]) for x in gg]
    gf = float(gg[int(np.argmax(ga))])
    gc, gcov = lin_fit(gt, gy, gf, nh, gw)
    GA1, eGA1 = semi_amp_err(gc, gcov, 0)
    gmod = model(np.r_[gf, gc], ph / gf, nh) - gc[0]; gp2p = float(gmod.max() - gmod.min())
    # 添付ファイル
    pd.DataFrame({"BJD_TDB": np.round(t + 2457000, 6), "rel_flux": np.round(y, 6), "sector": sec}).to_csv(OUT / f"{sid}_tess_lc.csv", index=False)
    G0 = float(astro.loc[sid, "phot_g_mean_mag"])
    gmag = G0 - 2.5 * np.log10(g.flux.to_numpy() / gm)
    pd.DataFrame({"BJD_TCB": np.round(gt + 2457000, 6), "G_mag": np.round(gmag, 5),
                  "G_mag_err": np.round(1.0857 * g.flux_error.to_numpy() / g.flux.to_numpy(), 5)}).to_csv(OUT / f"{sid}_gaia_dr4_epochs.csv", index=False)
    # 図
    fig, ax = plt.subplots(2, 1, figsize=(6.4, 6), sharex=True)
    pt = ((tr - tmax) * f) % 1
    ax[0].plot(np.r_[pt, pt + 1], np.r_[yr, yr] * 1e3, ",", color="0.6", alpha=0.5)
    bins = np.linspace(0, 1, 51); bc = 0.5 * (bins[1:] + bins[:-1])
    by = [np.median(yr[(pt >= bins[i]) & (pt < bins[i + 1])]) * 1e3 for i in range(50)]
    ax[0].plot(np.r_[bc, bc + 1], np.r_[by, by], "o", ms=3, color="C0")
    xx = np.linspace(0, 2, 800); ax[0].plot(xx, model(np.r_[f, cf], tmax + xx / f, nh) * 1e3, "r-", lw=1)
    ax[0].set_ylim(np.percentile(yr * 1e3, 0.5) - 1, np.percentile(yr * 1e3, 99.5) + 1)
    ax[0].set_ylabel(f"TESS QLP S{ref['secs'][0]}-{ref['secs'][-1]} (ppt)")
    ax[0].set_title(f"Gaia DR3 {sid}  P={1/f:.5f} d  T0(max)=BJD {tmax + 2457000:.4f}", fontsize=9)
    gp = (gt * gf) % 1
    ax[1].errorbar(np.r_[gp, gp + 1], np.r_[gy, gy] * 1e3, yerr=np.r_[gw, gw] ** -0.5 * 1e3, fmt=".", ms=4, alpha=0.7, lw=0.5)
    ax[1].plot(xx, model(np.r_[gf, gc], xx / gf, nh) * 1e3, "r-", lw=1)
    ax[1].set_ylabel(f"Gaia DR4 G (ppt), f={gf:.5f}"); ax[1].set_xlabel("phase (TESS panel: 0 = maximum; Gaia panel: own zero point)")
    for a_ in ax:
        a_.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / f"{sid}_phase.png", dpi=130); plt.close(fig)

    A = astro.loc[sid]
    dt = 2000.0 - 2016.0
    dec2000 = A.dec + A.pmdec * dt / 3.6e6
    ra2000 = A.ra + A.pmra * dt / 3.6e6 / np.cos(np.radians(A.dec))
    bright, faint = G0 - 2.5 * np.log10(1 + m.max()), G0 - 2.5 * np.log10(1 + m.min())
    return {"source_id": str(sid), "name": f"Gaia DR3 {sid}", "other_id": r.main_id, "tic": int(r.tic),
            "ra_deg_ep2016": round(float(A.ra), 7), "dec_deg_ep2016": round(float(A.dec), 7),
            "ra_deg_J2000_ep2000": round(float(ra2000), 7), "dec_deg_J2000_ep2000": round(float(dec2000), 7),
            "pmra_masyr": round(float(A.pmra), 3), "pmdec_masyr": round(float(A.pmdec), 3),
            "G_mean": round(G0, 3), "BP_RP": round(float(A.bp_rp), 3), "V_est_from_G": round(float(riello_v(G0, A.bp_rp)), 2),
            "ref_season": f"S{ref['secs'][0]}-{ref['secs'][-1]}",
            "freq_cd": round(f, 6), "freq_err_cd": round(ef, 6), "period_d": round(1 / f, 6), "period_err_d": round(ef / f ** 2, 6),
            "period_scatter_d": round(pscat, 6), "n_seasons": len(sea), "season_freqs": sea_txt,
            "tess_semi_amp_median_seasons_ppt": round(float(np.median([d["A"] for d in sea])) * 1e3, 3),
            "tess_semi_amp_ppt": round(A1 * 1e3, 3), "tess_semi_amp_err_ppt": round(eA1 * 1e3, 3),
            "tess_harmonic2_semi_amp_ppt": round(A2 * 1e3, 3), "tess_peak_to_peak_ppt": round(p2p * 1e3, 3),
            "tess_peak_to_peak_mag": round(float(2.5 * np.log10((1 + m.max()) / (1 + m.min()))), 4),
            "mag_max_G_approx": round(float(bright), 3), "mag_min_G_approx": round(float(faint), 3),
            "epoch_max_BJD_TDB": round(float(tmax + 2457000), 5),
            "tess_sectors": " ".join(str(s) for s in sorted(set(sec))), "tess_n_points": int(len(t)),
            "tess_baseline_d": round(float(t.max() - t.min()), 1), "ref_season_n_points": int(k.sum()),
            "type_guess": TYPE_NOTE.get(sid, ""), "dr4_vari_flag": r.in_dr4,
            "gaia_dr4_n_epochs": int(len(gt)), "gaia_dr4_freq_local_cd": round(gf, 5), "gaia_dr4_semi_amp_ppt_at_tess_f": round(GA1 * 1e3, 3),
            "gaia_dr4_semi_amp_err_ppt": round(eGA1 * 1e3, 3), "gaia_dr4_peak_to_peak_ppt": round(gp2p * 1e3, 3),
            "discoverer": ""}  # 提出時にユーザーが記入（公開リポジトリに名前を残さない）


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ids", nargs="*", type=int); a = ap.parse_args()
    sl = pd.read_csv(f"results/{CL}_vsx_shortlist.csv")
    sl = sl[sl.source_id.isin(a.ids)] if a.ids else sl[sl.tier == "A"]
    ids = ",".join(str(int(s)) for s in sl.source_id)
    astro = tap_query(f"SELECT source_id, ra, dec, pmra, pmdec, phot_g_mean_mag, bp_rp FROM gaiadr3.gaia_source WHERE source_id IN ({ids})")
    astro["source_id"] = astro.source_id.astype("int64"); astro = astro.set_index("source_id")
    # DR4 の変光の分類（02b の対応表から）
    d4 = pd.read_csv(f"results/{CL}_members_p0.0_dr4vari.csv", dtype={"dr3_source_id": "int64"}).set_index("dr3_source_id")
    rows = []
    for r in sl.itertuples():
        d = process(r, astro)
        d["dr4_best_class"] = d4.loc[int(r.source_id), "phot_variable_best_class"] if int(r.source_id) in d4.index else None
        rows.append(d); print(json.dumps(d, ensure_ascii=False), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"{CL}_vsx_submission.csv", index=False)
    (OUT / f"{CL}_vsx_submission.meta.json").write_text(json.dumps({
        "script": "05e_vsx_package.py", "run_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "tess": "QLP sap_flux, quality==0, per-sector median normalisation, 10 d moving-median high-pass",
        "freq": "per season (sectors within 2 of each other): grid ±0.02 c/d step 1e-5 around 05d top_freq, nonlinear LSQ f+2f; ephemeris from season with smallest freq error; period_scatter_d = std of seasonal periods (seasons with err<1e-3 c/d). All-data fit was tried first and dropped (seasonal freqs differ by >10 sigma).",
        "amp_definition": "tess_semi_amp = semi-amplitude of fundamental (relative flux, ppt); peak_to_peak = max-min of f+2f model",
        "mag_range": "G_mean + model extrema converted to mag (TESS-band amplitude applied to G; approximate, may be diluted by neighbours in TESS pixels)",
        "epoch": "time of model maximum nearest the median time of the reference season, BJD_TDB",
        "gaia": "DR4 epoch G flux, local search ±0.005 c/d around TESS ref freq (step 5e-5), then f+2f weighted LSQ; time BJD(TCB)",
        "V_est": "Riello et al. 2021 G-V polynomial in BP-RP (not a measured V)",
        "coords": "Gaia DR3 ep2016.0; J2000 ep2000.0 propagated with pm (no RV term)"}, indent=1), encoding="utf-8")
    print(out.drop(columns=["type_guess", "season_freqs"]).T.to_string())


if __name__ == "__main__":
    main()
