"""手順8: AAVSO VSX への提出用の表・図・光度曲線データ（Collinder 463）。提出そのものはしない（ユーザーの作業）。
使い方:
  python scripts/08_vsx_package.py
出力（results/vsx_package/）:
  Collinder_463_vsx_submission.csv  … 1 星 1 行。列の出どころは README.md
  Collinder_463_vsx_excluded.csv    … 候補から外した星と理由
  figs/<id>_phase.png               … TESS（上）と Gaia DR4 G（下）の位相折り畳み図
  lc/<id>_tess_qlp.csv              … TESS QLP の光度曲線（04f と同じセクター・前処理）
  lc/<id>_gaia_dr4_G.csv            … Gaia DR4 の G の時系列（data/gaia_epoch_dr4 の写し + 列の追加）
  package.meta.json                 … 実行日時・星ごとの中間値

対象の星（8）: 帰属確認済み 43 星のうち、
  (1) Gaia DR4 の時系列で、TESS で一番強い周波数が p_random<0.01（07 --local-df 0.005、results/*_gaia_epoch_fit_dr4_local.csv）
  (2) 当たりの位置が範囲の端でない（|freq_used − freq| ≤ 0.004 c/d。ブログ図 3 の輪と同じ基準）
  (3) Gaia DR3 で VARIABLE でない（DR3 VARIABLE の星は VSX に Gaia 由来の登録がある。03 の vsx_gaia 列で確認）
方法:
  - 周期 = 1 / 04f の周波数（組ごとの周波数の平均）。誤差 = 04f の freq_std（組ごとの周波数の標準偏差）/ f²。
    標準誤差（÷√n）ではなく、組ごとのばらつきそのもの（控えめな値）。
  - 振幅 = 04f の amp_ppt_median：組ごとの正弦波の係数 hypot(a_sin, a_cos)。つまり半振幅（semi-amplitude）、
    相対フラックス × 1000、TESS 帯域、3 日幅の移動中央値でハイパスをかけた後の値。
  - 最大光度のエポック: 観測点がいちばん多い組（その周波数のナイキストを超える組だけ）で、その組で 04f が測った周波数を使い、
    基本 + 2 倍音 + その星の他の再現周波数（主周波数から 1/T 以上離れたもの）を同時に線形最小二乗で当てる。
    主周波数の成分（基本 + 2 倍音）が最大になる時刻のうち、組の中央にいちばん近いものを取る。時刻は BJD_TDB（QLP の BTJD + 2457000）。
  - 図の折り畳みの周波数: 全セクターをまとめて、04f の周波数 ±0.005 c/d を 5e-6 c/d 刻みで探し、正弦波の振幅が最大のところ
    （06b の図 5 と同じ）。年をまたぐので別名（1 年の数え違い）を拾う可能性があり、周期の値としては使わない（別の列に記録）。
  - Gaia: 07 と同じく、04f の周波数 ±0.005 c/d を 5e-5 c/d 刻みで探した最大（freq_used）。振幅・p は 07 の CSV から写す。
    Gaia と TESS は時刻の系が違うので、Gaia の位相 0 は Gaia 自身の正弦波の最大に置く（TESS のエポックとは揃えていない）。
"""
import importlib.util, json, datetime, os, shutil, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
CL = "Collinder_463"
OUT = Path("results/vsx_package"); (OUT / "figs").mkdir(parents=True, exist_ok=True); (OUT / "lc").mkdir(parents=True, exist_ok=True)
DISCOVERER = os.environ.get("VSX_DISCOVERER", "")  # 発見者名は環境変数で渡す（公開リポジトリに本名を残さないため）

spec = importlib.util.spec_from_file_location("c04f", "scripts/04f_tess_census.py")
c04f = importlib.util.module_from_spec(spec); spec.loader.exec_module(c04f)

# ---------- 対象の選び方 ----------
ep = pd.read_csv(f"results/{CL}_gaia_epoch_fit_dr4_local.csv")
top = ep.loc[ep.groupby("source_id").tess_amp_ppt.idxmax()].copy()
top["dev"] = (top.freq_used - top.freq).abs()
lit = pd.read_csv(f"results/{CL}_literature_xmatch.csv").set_index("source_id")
hit = top[top.p_random < 0.01]
excluded, targets = [], []
for _, r in hit.iterrows():
    sid = int(r.source_id)
    if r.dr3_flag == "VARIABLE":
        excluded.append({"source_id": sid, "reason": f"Gaia DR3 VARIABLE。VSX に Gaia 由来の登録あり（{lit.loc[sid, 'vsx_gaia_id']}、"
                         f"{lit.loc[sid, 'vsx_gaia_type']}）。新規の提出ではないので外す"})
    elif r.dev > 0.004:
        excluded.append({"source_id": sid, "reason": f"Gaia で当たった周波数が探した範囲の端（ずれ {r.dev:.4f} c/d）、Gaia/TESS の振幅比 "
                         f"{r.amp_ratio_gaia_tess}。notes で「境目の扱い」とした星"})
    else:
        targets.append(sid)
pd.DataFrame(excluded).to_csv(OUT / f"{CL}_vsx_excluded.csv", index=False, encoding="utf-8-sig")

mem = pd.read_csv(f"data/{CL}_members_p0.0.csv").set_index("GaiaDR3")
short = pd.read_csv(f"results/{CL}_vsx_shortlist.csv").set_index("source_id")
dr4 = pd.read_csv(f"results/{CL}_members_p0.0_dr4vari.csv").set_index("dr3_source_id")
frq = pd.read_csv(f"results/{CL}_tess_freqs.csv")
grp = pd.read_csv(f"results/{CL}_tess_groups.csv")
cen = pd.read_csv(f"results/{CL}_tess_census.csv").set_index("source_id")


def design(t, fs):
    cols = [np.ones_like(t)]
    for f in fs:
        cols += [np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t)]
    return np.vstack(cols).T


def lsq(t, y, fs, w=None):
    X = design(t, fs)
    if w is None:
        w = np.ones_like(t)
    c, *_ = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)
    return c


def best_f(t, y, w, f0, step):
    g = np.arange(f0 - 0.005, f0 + 0.005 + step / 2, step)
    a = [np.hypot(*lsq(t, y, [f], w)[1:3]) for f in g]
    return float(g[int(np.argmax(a))]), float(max(a))


def load_tess(sid):
    """04f の process_star と同じ選び方（最寄りの TIC、セクターごとに最短の露出）・同じ前処理（prep_orbit）。"""
    import lightkurve as lk
    r = mem.loc[sid]
    sr = lk.search_lightcurve(f"{r.RA_ICRS} {r.DE_ICRS}", radius=10, mission="TESS", author="QLP")
    tab = sr.table
    dist = np.asarray(tab["distance"], float); tics = np.asarray([str(x) for x in tab["target_name"]])
    best = tics[int(np.argmin(dist))]
    assert dist.min() <= c04f.TIC_MAX_ARCSEC
    pick = {}
    for i in range(len(tab)):
        if tics[i] != best:
            continue
        sec = int(str(tab["mission"][i]).split()[-1])
        if sec not in pick or tab["exptime"][i] < tab["exptime"][pick[sec]]:
            pick[sec] = i
    lcs = sr[[pick[s] for s in sorted(pick)]].download_all(download_dir=c04f.CACHE_DIR, flux_column="sap_flux")
    rows = []
    for l in lcs:
        sec = int(l.meta.get("SECTOR", 0))
        l = l[l.quality == 0].remove_nans()
        if len(l) < 100:
            continue
        t = np.asarray(l.time.value, float); y = np.asarray(l.flux.value, float)
        cad = float(np.median(np.diff(t)))
        orb = np.asarray(l["orbitid"]) if "orbitid" in l.colnames else np.zeros(len(t))
        for o in np.unique(orb):
            m = orb == o
            if m.sum() < 50:
                continue
            raw_norm = y[m] / np.nanmedian(y[m]) - 1
            to, yo = c04f.prep_orbit(t[m], y[m])
            keep = np.isin(t[m], to)
            rows.append(pd.DataFrame({"btjd": t[m][keep], "sector": sec, "orbitid": int(o), "cadence_s": round(cad * 86400),
                                      "sap_flux_norm_ppt": raw_norm[keep] * 1e3, "flux_hp_ppt": yo * 1e3}))
    return best, pd.concat(rows, ignore_index=True)


def gaia_lc(sid):
    d = pd.read_csv(f"data/gaia_epoch_dr4/{sid}.csv")
    med = np.median(d.flux)
    return d, d.time.to_numpy(), (d.flux.to_numpy() / med - 1) * 1e3, d.flux_error.to_numpy() / med * 1e3


def comp(c, ph):
    """主周波数の成分（基本 + 2 倍音）を位相 ph で。c は design([f, 2f, ...]) の係数。"""
    return (c[1] * np.sin(2 * np.pi * ph) + c[2] * np.cos(2 * np.pi * ph)
            + c[3] * np.sin(4 * np.pi * ph) + c[4] * np.cos(4 * np.pi * ph))


# 型についての記録（05d の type_guess は周波数だけで付けた目安で、notes でも推測としている。ここに書くのは事実と、その目安の限り）
TYPE_NOTE = {
    534451647121364608: "05d の目安 DSCT+GDOR は 0.18 ppt の 7.25 c/d を拾っただけで当てにならない（notes）。0.4379 c/d に 2 倍の 0.8759 c/d（2.0 ppt）が 6/6 組で付く正弦波でない形。"
                        "斑点による自転、または周期 4.57 日（2 倍）の楕円体変光・食連星の可能性（notes の推測）。型は未定。振幅はハイパスの幅で 7.4〜9.65 ppt と変わる（04k）",
    534294210800172160: "周波数の目安で GDOR 候補（推測）。1.069 c/d と 1.203 c/d、4.95 c/d。DR4 の best_class は SOLARLIKE で、目安とは一致しない",
    534355233695381632: "周波数の目安で DSCT+GDOR 候補（推測）。2.87〜3.27 c/d の複数と 10.42・11.55 c/d。DR4 の best_class は SOLARLIKE",
    534354409061667072: "周波数の目安で GDOR 候補（推測）。再現した周波数は 3.12 c/d の 1 つだけ（3.06 c/d は振幅が不安定で除外）。DR4 の best_class は SOLARLIKE",
    534269093831472640: "周波数の目安で DSCT+GDOR 候補（推測）。3.279 と 3.158 c/d がほぼ同じ振幅で並ぶ（多周期、うなりがある）。6.556 c/d は 3.279 の 2 倍に近い",
    534334957151722112: "周波数の目安で DSCT 候補（推測）。30.43 c/d は 24 c/d を超えるので短い露出のセクター（52・58+59・78+79 の 3 組）でしか見られず、その 3/3 組で再現",
    534369802224109568: "周波数の目安で DSCT+GDOR 候補（推測）。2.5〜4.1 c/d の複数と 20.26 c/d",
    534296341103901824: "周波数の目安で DSCT 候補（推測）。17.47・31.65・16.43・16.14 c/d",
}

EPH_NOTE = {
    534269093831472640: "全データの折り畳みでは山が組のエポックから位相 0.11 ずれる。組 78+79 だけを組の周波数で畳むと山は位相 0 にくる。"
                        "ほぼ同じ振幅の 3.158 c/d とのうなりがあり、組をまたいだ位相が揃わない。エポックは組の中では正しい",
    534369802224109568: "全データの折り畳みでは山が組のエポックから位相 −0.20 ずれる（畳んだ形の山が平ら）。組 85+86 だけを組の周波数で畳むと山は位相 0 にくる。"
                        "多周期の星で、組をまたいだ位相が揃わない",
    534334957151722112: "全セクターの折り畳み周波数が Gaia と 0.0021 c/d ずれる（他の 7 星は 0.00016 以内）。年をまたぐ数え違いの可能性があるので、"
                        "この星は 04f の周期（対1）を使う",
}

rows, meta = [], {"script": "08_vsx_package.py", "run_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
                  "discoverer_name_for_vsx": DISCOVERER, "targets": targets, "excluded": excluded, "stars": {}}
ph = np.linspace(0, 1, 2001)[:-1]
for sid in targets:
    print("star", sid, flush=True)
    m, s, d4, g7 = mem.loc[sid], short.loc[sid], dr4.loc[sid], top.set_index("source_id").loc[sid]
    fr = frq[(frq.source_id == sid) & (~frq.unstable_amp.astype(bool))].sort_values("amp_ppt_median", ascending=False)
    f0r = fr.iloc[0]; F = float(f0r.freq)
    tic, lc = load_tess(sid)
    # ナイキストが 1.05 F を超えるセクターだけ（30 分のセクターで 24 c/d より上の周波数を折り畳まない）
    lc["nyq"] = 0.5 * 86400 / lc.cadence_s
    lcu = lc[lc.nyq > 1.05 * F]
    # --- エポック: 点がいちばん多い組 ---
    groups = cen.loc[sid, "groups"].split(";")
    gsz = {g: int(lcu.sector.isin([int(x) for x in g.split("+")]).sum()) for g in groups}
    gbest = max(gsz, key=gsz.get)
    gl = lcu[lcu.sector.isin([int(x) for x in gbest.split("+")])]
    tg_, yg_ = gl.btjd.to_numpy(), gl.flux_hp_ppt.to_numpy()
    Tg = tg_.max() - tg_.min()
    gg = grp[(grp.source_id == sid) & (grp.group == gbest)]
    gg = gg.iloc[(gg.freq - F).abs().argsort()]
    fg = float(gg.freq.iloc[0]) if len(gg) and abs(gg.freq.iloc[0] - F) < 1.5 / Tg else F
    others = [float(x) for x in fr.freq.iloc[1:] if abs(x - F) > 1 / Tg and abs(x - 2 * F) > 1 / Tg and x < 0.98 * lcu.nyq.max()]
    sel = []
    for x in others:  # 互いに 1/T 未満の近い周波数は、強い方だけ
        if all(abs(x - y) > 1 / Tg for y in sel):
            sel.append(x)
    c = lsq(tg_, yg_, [fg, 2 * fg] + sel)
    phmax = float(ph[np.argmax(comp(c, ph))])
    tmid = 0.5 * (tg_.min() + tg_.max())
    # t = (phmax + k)/fg の中で tmid に最も近いもの（位相は sin(2π f t) の t=0 基準）
    k = np.round(tmid * fg - phmax)
    E_btjd = (phmax + k) / fg
    A1 = float(np.hypot(c[1], c[2])); A2 = float(np.hypot(c[3], c[4]))
    ptp_model = float(comp(c, ph).max() - comp(c, ph).min())
    # 組の中の全周波数（主＋2 倍音＋他の再現周波数）のモデルの最大−最小。うなりを含む実際の変動幅の目安
    fmax_all = max([2 * fg] + sel)
    tt_ = np.arange(tg_.min(), tg_.max(), 1 / (40 * fmax_all))
    mall = design(tt_, [fg, 2 * fg] + sel) @ c - c[0]
    ptp_all = float(mall.max() - mall.min())
    # --- 全セクターで折り畳み用の周波数 ---
    T_all, Y_all = lcu.btjd.to_numpy(), lcu.flux_hp_ppt.to_numpy()
    FT, AT = best_f(T_all, Y_all, None, F, 5e-6)
    phT = ((T_all - E_btjd) * FT) % 1
    bins = np.linspace(0, 1, 41); mid = 0.5 * (bins[1:] + bins[:-1])
    bY = np.array([np.median(Y_all[(phT >= a) & (phT < b)]) for a, b in zip(bins[:-1], bins[1:])])
    cT = lsq(phT / FT, Y_all, [FT, 2 * FT])  # 位相の上で当てる（t' = phase/FT）
    peak_phase_fold = float(ph[np.argmax(comp(cT, ph))])
    # 図は全データの折り畳みで山が位相 0 に来るよう、折り畳み用のエポックを別に持つ（E_fold、組のエポックの近く）
    peak_c = peak_phase_fold if peak_phase_fold <= 0.5 else peak_phase_fold - 1
    E_fold = E_btjd + peak_c / FT
    phT = ((T_all - E_fold) * FT) % 1
    bY = np.array([np.median(Y_all[(phT >= a) & (phT < b)]) for a, b in zip(bins[:-1], bins[1:])])
    cT = lsq(phT / FT, Y_all, [FT, 2 * FT])
    # --- Gaia ---
    gd, tG, yG, eG = gaia_lc(sid)
    FG, AG = best_f(tG, yG, 1 / eG ** 2, F, 5e-5)
    cG = lsq(tG, yG, [FG], 1 / eG ** 2)
    phG0 = float(ph[np.argmax(cG[1] * np.sin(2 * np.pi * ph) + cG[2] * np.cos(2 * np.pi * ph))])
    phG = (tG * FG - phG0) % 1
    # --- 図 ---
    fig, axs = plt.subplots(2, 1, figsize=(6.6, 6.6), sharex=True)
    xx = np.linspace(0, 2, 400)
    axs[0].plot(np.r_[phT, phT + 1], np.r_[Y_all, Y_all], ",", color="#b8c2cc", alpha=0.25, rasterized=True)
    axs[0].plot(np.r_[mid, mid + 1], np.r_[bY, bY], "o", ms=4, color="#2a6fdb", label="median in 40 phase bins")
    axs[0].plot(xx, cT[0] + comp(cT, xx % 1), color="#d1495b", lw=1.8, label="fundamental + 1st harmonic")
    lo, hi = np.nanmin(bY), np.nanmax(bY); pad = max(hi - lo, 1e-3)
    axs[0].set_ylim(lo - 1.2 * pad, hi + 1.2 * pad)
    secs = "+".join(map(str, sorted(lcu.sector.unique())))
    axs[0].set_title(f"TESS QLP (TIC {int(float(tic))}), sectors {secs}, N={len(T_all):,}\n"
                     f"fold: P={1 / FT:.6f} d, T0(max)=BJD_TDB {E_fold + 2457000:.4f}; semi-amp {AT:.2f} ppt (3-d high-pass)", fontsize=8)
    axs[0].legend(fontsize=7, loc="lower right", frameon=False)
    axs[1].errorbar(np.r_[phG, phG + 1], np.r_[yG, yG], yerr=np.r_[eG, eG], fmt=".", ms=4, color="#5a6570", alpha=0.75, lw=0.5)
    axs[1].plot(xx, cG[0] + cG[1] * np.sin(2 * np.pi * (xx + phG0) ) + cG[2] * np.cos(2 * np.pi * (xx + phG0)), color="#d1495b", lw=1.8)
    axs[1].set_title(f"Gaia DR4 G epoch photometry, N={len(tG)}, P={1 / FG:.6f} d, semi-amp {g7.gaia_amp_ppt:.2f}±{g7.gaia_amp_err_ppt:.2f} ppt, "
                     f"p_random{'<0.002' if g7.p_random == 0 else '=' + format(g7.p_random, '.3f')}\nDR4 phot_variable_flag={d4.phot_variable_flag}; phase 0 = Gaia's own sine maximum (not aligned to TESS)", fontsize=8)
    q1, q99 = np.percentile(yG, [1, 99]); padG = 0.25 * (q99 - q1)
    nout = int(((yG < q1 - padG) | (yG > q99 + padG)).sum())
    axs[1].set_ylim(q1 - padG, q99 + padG)
    if nout:
        axs[1].text(0.01, 0.02, f"{nout} point(s) outside the plotted range (kept in the fit)", transform=axs[1].transAxes, fontsize=7, color="#555")
    for ax in axs:
        ax.grid(alpha=0.25); ax.set_ylabel("relative flux (ppt), brighter up")
    axs[1].set_xlabel("phase (two cycles)")
    fig.suptitle(f"Gaia DR3 {sid} ({s.main_id})", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "figs" / f"{sid}_phase.png", dpi=150); plt.close(fig)
    # --- 光度曲線データ ---
    lo_ = lc.drop(columns="nyq").copy()
    lo_.insert(1, "bjd_tdb", lo_.btjd + 2457000)
    lo_["used_in_fold"] = lo_.sector.isin(lcu.sector.unique())
    lo_.round({"bjd_tdb": 6, "btjd": 6, "sap_flux_norm_ppt": 4, "flux_hp_ppt": 4}).to_csv(OUT / "lc" / f"{sid}_tess_qlp.csv", index=False)
    go = gd.copy()
    go.insert(1, "bjd_tcb_assumed", go.time + 2455197.5)
    go["g_flux_rel_ppt"] = yG.round(4); go["g_flux_rel_err_ppt"] = eG.round(4)
    go.to_csv(OUT / "lc" / f"{sid}_gaia_dr4_G.csv", index=False)
    # --- 行 ---
    oth = ";".join(f"{x.freq:.5f}({x.amp_ppt_median:.2f}ppt,{x.n_groups}/{x.n_eligible})" for x in fr.iloc[1:].itertuples())
    rows.append({
        "gaia_dr3_source_id": sid, "gaia_dr4_source_id": int(d4.dr4_source_id), "other_id": s.main_id, "tic": int(float(tic)),
        "ra_j2000_deg": round(float(m["_RA.icrs"]), 7), "dec_j2000_deg": round(float(m["_DE.icrs"]), 7),
        "coord_note": "Gaia DR3 位置（元期 2016.0）を固有運動で元期・分点 J2000.0 に戻した値（VizieR の計算列 _RA.icrs/_DE.icrs）",
        "mean_G_dr3": round(float(m.Gmag), 4), "mean_G_dr4": round(float(d4.phot_g_mean_mag), 4), "bp_rp_dr3": round(float(m["BP-RP"]), 4),
        "mean_V": "", "mean_V_note": "プロジェクト内に V の測定値なし（HR23 の所属星表・Gaia DR3/DR4 の取得列に V はない）。推測で埋めない",
        "tess_freq_cd": F, "tess_period_d": round(1 / F, 8), "tess_period_err_d": float(f"{float(f0r.freq_std) / F ** 2:.2g}"),
        "tess_period_err_def": "04f の組ごとの周波数の標準偏差 freq_std / f^2（標準誤差ではない）",
        "tess_n_groups": f"{int(f0r.n_groups)}/{int(f0r.n_eligible)}",
        "tess_fold_freq_cd": round(FT, 6), "tess_fold_period_d": round(1 / FT, 8),
        "tess_fold_minus_gaia_freq_cd": round(FT - float(g7.freq_used), 6),
        "tess_amp_ppt": float(f0r.amp_ppt_median), "tess_amp_ppt_range_groups": f"{f0r.amp_ppt_min}-{f0r.amp_ppt_max}",
        "tess_amp_def": "半振幅（semi-amplitude）。組ごとの正弦波 hypot(a_sin,a_cos) の中央値、相対フラックス×1000、TESS 帯域、3 日ハイパス後。開口内の隣の星の光による薄まりは補正していない。30 分露出の組では高い周波数ほど振幅が目減りする（sinc、17.5 c/d で約 2 割）",
        "tess_amp_mmag_approx": round(2.5 * np.log10(1 + f0r.amp_ppt_median / 1e3), 3),
        "tess_model_ptp_ppt": round(ptp_model, 3),
        "tess_model_ptp_def": "エポックを測った組での、主周波数の基本 + 2 倍音のモデルの最大−最小（両振幅、ppt）。他の周波数は含まない",
        "tess_multifreq_model_ptp_ppt": round(ptp_all, 3),
        "tess_multifreq_model_ptp_def": "エポックを測った組での、主＋2 倍音＋他の再現周波数を全部入れたモデルの最大−最小（両振幅、ppt）。組の期間内で、うなりの最も大きいところを含む。3 日ハイパス後、雑音は含まない",
        "tess_harmonic_amp_ppt": round(A2, 3),
        "tess_other_freqs": oth,
        "ephemeris_pairs": "対1: tess_period_d + epoch_max_bjd_tdb（04f の周期、組 1 つのエポック）／対2: tess_fold_period_d + tess_fold_epoch_bjd_tdb（図の題名と同じ）",
        "epoch_max_bjd_tdb": round(E_btjd + 2457000, 5), "epoch_time_system": "BJD_TDB（QLP の BTJD + 2457000）",
        "epoch_group": gbest, "epoch_group_freq_cd": fg,
        "epoch_check_peak_phase_in_fold": round(peak_c, 3),
        "tess_fold_epoch_bjd_tdb": round(E_fold + 2457000, 5),
        "ephemeris_note": EPH_NOTE.get(sid, ""),
        "project_type_guess": s.type_guess, "type_note": TYPE_NOTE[sid],
        "dr3_phot_variable_flag": m.VarFlag,
        "dr4_phot_variable_flag": d4.phot_variable_flag, "dr4_best_class": d4.phot_variable_best_class if isinstance(d4.phot_variable_best_class, str) else "",
        "dr4_variable_score": round(float(d4.phot_variable_score), 5),
        "dr4_epoch_n": int(g7.n_epochs), "dr4_epoch_freq_cd": float(g7.freq_used), "dr4_epoch_amp_ppt": float(g7.gaia_amp_ppt),
        "dr4_epoch_amp_err_ppt": float(g7.gaia_amp_err_ppt), "dr4_epoch_p_random": float(g7.p_random),
        "dr4_epoch_amp_ratio_gaia_tess": float(g7.amp_ratio_gaia_tess),
        "dr4_epoch_amp_def": "半振幅、Gaia G 帯域、相対フラックス×1000",
        "vsx_tier_05d": s.tier, "discoverer": DISCOVERER,
        "fig": f"figs/{sid}_phase.png", "lc_tess": f"lc/{sid}_tess_qlp.csv", "lc_gaia": f"lc/{sid}_gaia_dr4_G.csv",
    })
    meta["stars"][str(sid)] = {"tic": tic, "sectors_fold": secs, "n_tess": int(len(T_all)), "fold_semi_amp_ppt": round(AT, 3),
                               "gaia_FG_recomputed": round(FG, 6), "gaia_amp_recomputed": round(AG, 3),
                               "epoch_group_npts": gsz[gbest], "epoch_fit_other_freqs": sel, "A1_epoch_group": round(A1, 3)}

out = pd.DataFrame(rows)
out.to_csv(OUT / f"{CL}_vsx_submission.csv", index=False, encoding="utf-8-sig")
(OUT / "package.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(out[["gaia_dr3_source_id", "tess_period_d", "tess_fold_period_d", "tess_amp_ppt", "epoch_max_bjd_tdb", "epoch_check_peak_phase_in_fold",
           "dr4_epoch_freq_cd"]].to_string())
print(json.dumps(meta["stars"], indent=0, default=str))
