"""手順6b: ブログ DR4 編の図（日本語ラベル）。Collinder 463 用。
使い方:
  python scripts/06b_blog_figures_dr4.py
出力（results/blog_figs/）:
  fig3_dr4_flag_vs_tess_amp.png … TESS で帰属を確かめ、DR3 で判定なしだった 38 星の TESS の最大振幅を、DR4 の判定ごとに並べる。
                                  Gaia 自身の時系列（07 --local-df 0.005）で、TESS で一番強い周波数が p<0.01 で出て、
                                  範囲の端（ずれ 0.004 c/d 超）でない星に輪を付ける（notes で「はっきりしている」とした基準）。
  fig4_dephase.png             … 558517585831295744 の DR4 の時系列を TESS の周波数（1.47256 c/d、固定）で畳む。
                                  期間を 3 つに分けるとどれも波が見えるが、全期間をまとめると打ち消し合う。実データ。
  fig5_tess_vs_gaia.png        … 534269093831472640（DR4 は NON_VARIABLE）の TESS（QLP）と Gaia DR4 を、それぞれの周波数で畳んだもの。
                                  どちらも 04f の 3.27887 c/d の ±0.005 c/d で振幅が最大の周波数を使う（Gaia は 07 と同じ 5e-5 刻み、
                                  TESS は全セクターをまとめて 5e-6 刻み）。TESS も数年分あるので、04f の値で固定すると打ち消し合う（0.6 ppt）。
                                  時刻の基準が違うので、2 つの波の位相（山の位置）は揃えていない。
  fig6_pixel_scale.png         … 概念図。TESS の 1 画素（21″）と、04j/04l の像の当てはめで区別できない範囲（0.6 画素）。
                                  中の「暗い星」は仮の例で、実際に見つかった星ではない。
"""
import importlib.util, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

warnings.filterwarnings("ignore")
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
cl = "Collinder_463"
OUT = Path("results/blog_figs"); OUT.mkdir(parents=True, exist_ok=True)


def gaia_lc(sid):
    d = pd.read_csv(f"data/gaia_epoch_dr4/{sid}.csv")
    med = np.median(d.flux)
    return d.time.to_numpy(), (d.flux.to_numpy() / med - 1) * 1e3, d.flux_error.to_numpy() / med * 1e3


def sinefit(t, y, e, f):
    w = 1 / e ** 2
    X = np.c_[np.ones_like(t), np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t)]
    c, *_ = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)
    return c


def model(c, ph):
    return c[0] + c[1] * np.sin(2 * np.pi * ph) + c[2] * np.cos(2 * np.pi * ph)


# ---- 図 3: DR4 の判定 × TESS の振幅 ----
t = pd.read_csv(f"results/{cl}_dr4_vs_ledger.csv")
s = t[(t.final_class == "attributed") & (t.dr3_flag != "VARIABLE")].copy()
ep = pd.read_csv(f"results/{cl}_gaia_epoch_fit_dr4_local.csv")
top = ep.loc[ep.groupby("source_id").tess_amp_ppt.idxmax()]
hit = set(top[(top.p_random < 0.01) & ((top.freq_used - top.freq).abs() <= 0.004)].source_id)
cats = [("VARIABLE", "変光あり", "#d1495b"), ("POSSIBLE", "たぶん変光", "#e0a82f"), ("NON_VARIABLE", "変光なし", "#7a8794")]
rng = np.random.default_rng(1)
fig, ax = plt.subplots(figsize=(6.4, 5.0))
for i, (k, lab, col) in enumerate(cats):
    sub = s[s.dr4_flag == k]
    x = i + rng.uniform(-0.18, 0.18, len(sub))
    ax.scatter(x, sub.max_amp_ppt, s=46, c=col, edgecolors="white", linewidths=0.6, zorder=3, label=f"{lab}（{len(sub)}）")
    h = sub.source_id.isin(hit).to_numpy()
    ax.scatter(x[h], sub.max_amp_ppt.to_numpy()[h], s=170, facecolors="none", edgecolors="#2a6fdb", linewidths=1.6, zorder=4)
ax.scatter([], [], s=170, facecolors="none", edgecolors="#2a6fdb", linewidths=1.6, label="Gaia の生データにも同じ周期（一番強い周期）")
ax.set_yscale("log")
ax.set_xticks(range(3)); ax.set_xticklabels([f"DR4 の判定\n{lab}" for _, lab, _ in cats])
ax.set_ylabel("TESS で測った揺れの大きさ（ppt＝0.1%）")
ax.set_title(f"TESS で揺れを確かめた {len(s)} 星を、Gaia DR4 はどう判定したか", fontsize=10)
ax.axhline(2, color="#999", lw=0.8, ls=":"); ax.text(2.45, 2.1, "2 ppt", fontsize=8, color="#777", ha="right")
ax.grid(alpha=0.25, axis="y"); ax.legend(fontsize=8, loc="upper right", frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig3_dr4_flag_vs_tess_amp.png", dpi=150); plt.close(fig)
print("fig3", s.dr4_flag.value_counts().to_dict(), "輪", int(s.source_id.isin(hit).sum()))

# ---- 図 4: 長い期間で波が打ち消し合う（実データ） ----
SID, F = 558517585831295744, 1.47256
tt, yy, ee = gaia_lc(SID)
segs = [(1700, 2400, "1〜2 年目"), (2400, 3000, "3〜4 年目"), (3000, 3700, "5〜6 年目"), (0, 9999, "全期間まとめて")]
fig, axs = plt.subplots(1, 4, figsize=(11, 3.2), sharey=True)
xx = np.linspace(0, 2, 300)
for ax, (lo, hi, lab) in zip(axs, segs):
    m = (tt >= lo) & (tt < hi)
    c = sinefit(tt[m], yy[m], ee[m], F)
    ph = (tt[m] * F) % 1
    ax.plot(np.r_[ph, ph + 1], np.r_[yy[m], yy[m]], ".", ms=4, color="#7a8794", alpha=0.7)
    ax.plot(xx, model(c, xx), color="#d1495b" if hi < 9999 else "#2a6fdb", lw=2)
    ax.set_title(f"{lab}（{m.sum()} 点）\n波の大きさ {np.hypot(c[1], c[2]):.0f} ppt", fontsize=9)
    ax.set_xlabel("周期の中の位置（2 周期ぶん）"); ax.grid(alpha=0.25)
axs[0].set_ylabel("明るさの変化（ppt）"); axs[0].invert_yaxis()
fig.suptitle("同じ星・同じ周期でも、5 年分まとめると山と谷の位置がずれて波が消える（Gaia DR4 の実データ）", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig4_dephase.png", dpi=150); plt.close(fig)
print("fig4 ok")

# ---- 図 5: TESS と Gaia DR4 で同じ周期 ----
SID2, F04F = 534269093831472640, 3.27887
spec = importlib.util.spec_from_file_location("c04f", "scripts/04f_tess_census.py")
c04f = importlib.util.module_from_spec(spec); spec.loader.exec_module(c04f)
import lightkurve as lk
mem = pd.read_csv(f"data/{cl}_members_p0.0.csv"); r = mem[mem.GaiaDR3 == SID2].iloc[0]
sr = lk.search_lightcurve(f"{r.RA_ICRS} {r.DE_ICRS}", radius=10, mission="TESS", author="QLP")
tab = sr.table; best = str(tab["target_name"][int(np.argmin(np.asarray(tab["distance"], float)))])
idx = [i for i in range(len(tab)) if str(tab["target_name"][i]) == best]
lcs = sr[idx].download_all(download_dir=c04f.CACHE_DIR, flux_column="sap_flux")
T, Y = [], []
for l in lcs:
    l = l[l.quality == 0].remove_nans()
    tl, yl = np.asarray(l.time.value, float), np.asarray(l.flux.value, float)
    orb = np.asarray(l["orbitid"]) if "orbitid" in l.colnames else np.zeros(len(tl))
    for o in np.unique(orb):
        m = orb == o
        if m.sum() >= 50:
            a, b = c04f.prep_orbit(tl[m], yl[m]); T.append(a); Y.append(b * 1e3)
T, Y = np.concatenate(T), np.concatenate(Y)


def best_f(t, y, e, f0, step):
    g = np.arange(f0 - 0.005, f0 + 0.005 + step / 2, step)
    a = [np.hypot(*sinefit(t, y, e, f)[1:]) for f in g]
    return float(g[int(np.argmax(a))])


FT = best_f(T, Y, np.ones_like(T), F04F, 5e-6)
phT = (T * FT) % 1
bins = np.linspace(0, 1, 41); mid = 0.5 * (bins[1:] + bins[:-1])
bY = np.array([np.median(Y[(phT >= a) & (phT < b)]) for a, b in zip(bins[:-1], bins[1:])])
cT = sinefit(T, Y, np.ones_like(T), FT)
tg, yg, eg = gaia_lc(SID2)
FG = best_f(tg, yg, eg, F04F, 5e-5)
cG = sinefit(tg, yg, eg, FG); phG = (tg * FG) % 1
fig, axs = plt.subplots(2, 1, figsize=(6.4, 6.4), sharex=True)
axs[0].plot(np.r_[mid, mid + 1], np.r_[bY, bY], "o", ms=4, color="#2a6fdb")
axs[0].plot(xx, model(cT, xx), color="#d1495b", lw=2)
axs[0].set_title(f"TESS（{len(T):,} 点を 40 区切りで平均）　周期 {1 / FT * 24:.2f} 時間・波の大きさ {np.hypot(cT[1], cT[2]):.1f} ppt", fontsize=9)
print("fig5 FT", round(FT, 6))
axs[1].errorbar(np.r_[phG, phG + 1], np.r_[yg, yg], yerr=np.r_[eg, eg], fmt=".", ms=5, color="#7a8794", alpha=0.7, lw=0.5)
axs[1].plot(xx, model(cG, xx), color="#d1495b", lw=2)
axs[1].set_title(f"Gaia DR4 の生データ（{len(tg)} 点、判定は「変光なし」）　周期 {1 / FG * 24:.2f} 時間・波の大きさ {np.hypot(cG[1], cG[2]):.1f} ppt", fontsize=9)
print("fig5 FG", round(FG, 6))
for ax in axs:
    ax.invert_yaxis(); ax.grid(alpha=0.25); ax.set_ylabel("明るさの変化（ppt）")
axs[1].set_xlabel("周期の中の位置（2 周期ぶん）")
fig.suptitle("Gaia DR3 534269093831472640：同じ周期で畳むと、どちらにも波がある\n（2 つの衛星で時刻の基準が違うので、山の位置は揃えていない）", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "fig5_tess_vs_gaia.png", dpi=150); plt.close(fig)
print("fig5", len(T), round(float(np.hypot(cT[1], cT[2])), 2), len(tg), round(float(np.hypot(cG[1], cG[2])), 2))

# ---- 図 6: 画素の粗さ（概念図） ----
PX = 21.0
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.8))
ax = axs[0]
for i in range(-2, 3):
    for j in range(-2, 3):
        ax.add_patch(Rectangle(((i - 0.5) * PX, (j - 0.5) * PX), PX, PX, fill=False, ec="#b0b7bf", lw=1))
ax.add_patch(Circle((0, 0), 0.6 * PX, fill=True, fc="#2a6fdb", alpha=0.10, ec="#2a6fdb", ls="--", lw=1.2))
ax.plot(0, 0, "*", ms=18, color="#2a6fdb", mec="#13306b")
ax.plot(7, -5, "o", ms=5, color="#d1495b")
ax.annotate("主役の星", (0, 0), (-38, 34), fontsize=9, arrowprops=dict(arrowstyle="-", color="#555"))
ax.annotate("もし暗い星がここにいたら\n（仮の例）", (7, -5), (14, -44), fontsize=9, arrowprops=dict(arrowstyle="-", color="#555"))
ax.text(0, 15.5, "この円（約 13″）の中は\nTESS では区別できない", ha="center", fontsize=8, color="#2a6fdb")
ax.set_xlim(-52, 52); ax.set_ylim(-52, 52); ax.set_aspect("equal")
ax.set_title("TESS：1 マス＝21″（月の幅の約 90 分の 1）", fontsize=10)
ax.set_xlabel("角度（″）")
ax = axs[1]
ax.add_patch(Rectangle((-0.5 * PX, -0.5 * PX), PX, PX, fill=False, ec="#b0b7bf", lw=1))
ax.add_patch(Circle((0, 0), 0.6 * PX, fill=False, ec="#2a6fdb", ls="--", lw=1.2))
ax.plot(0, 0, "*", ms=18, color="#2a6fdb", mec="#13306b")
ax.plot(7, -5, "o", ms=5, color="#d1495b")
ax.add_patch(Rectangle((-1.0, -1.0), 2.0, 2.0, fill=False, ec="#d1495b", lw=1.5))
ax.annotate("Gaia が明るさを測る範囲\n（2″ くらい、目安）", (-1.0, 1.0), (-11, 6.5), fontsize=9, arrowprops=dict(arrowstyle="-", color="#555"))
ax.text(7, -8, "外にいるので\n入らない", fontsize=8, color="#d1495b", ha="center", va="top")
ax.set_xlim(-12, 12); ax.set_ylim(-12, 12); ax.set_aspect("equal")
ax.set_title("同じ場所を Gaia で見ると（右は拡大）", fontsize=10)
ax.set_xlabel("角度（″）")
fig.suptitle("概念図：TESS の画像は粗いので、すぐ近くの暗い星の揺れが混ざっても見分けられない", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig6_pixel_scale.png", dpi=150); plt.close(fig)
print("fig6 ok")
