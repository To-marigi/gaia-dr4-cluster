"""手順6: ブログ用の図を 2 枚作る（日本語ラベル）。
使い方:
  python scripts/06_blog_figures.py Collinder_463
出力:
  results/blog_figs/fig1_cmd.png          … CMD。TESS で調べた結果（最終分類）で色分け
  results/blog_figs/fig2_contamination.png … 光の混入の例（534352072599168384、S58、3.1615 c/d）。
                                             平均画像と、その周波数の振幅を画素ごとに出したマップ
図 2 の計算は 04c と同じ（11×11 画素、品質フラグ 0、暗い画素 20% の中央値を背景、3 日の移動中央値を引いて正弦波を当てる）。
"""
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
cl = sys.argv[1] if len(sys.argv) > 1 else "Collinder_463"
OUT = Path("results/blog_figs"); OUT.mkdir(parents=True, exist_ok=True)

# ---- 図 1: CMD ----
mem = pd.read_csv(f"data/{cl}_members_p0.0.csv")
fin = pd.read_csv(f"results/{cl}_tess_census_final.csv")
base = mem[(mem.Prob >= 0.5) & (mem.Gmag <= 15.5)]
style = [  # (final_class, 表示名, 色, 印, 大きさ)
    ("no_qlp", "TESS の光度曲線なし", "#c8c8c8", "o", 14),
    ("no_detection", "変化なし", "#7a8794", "o", 18),
    ("low_conf_below_0.5", "自信がないもの", "#b9a24a", "s", 22),
    ("ambiguous", "どちらか決められず", "#e0912f", "D", 24),
    ("contaminated", "隣の星の光だった", "#d1495b", "X", 40),
    ("attributed", "その星自身の変化", "#2a6fdb", "*", 70),
]
fig, ax = plt.subplots(figsize=(6.2, 7.2))
ax.scatter(base["BP-RP"], base.Gmag, s=6, c="#e6e6e6", zorder=0)
for key, label, col, mk, sz in style:
    s = fin[fin.final_class == key]
    ax.scatter(s.BP_RP, s.Gmag, s=sz, c=col, marker=mk, label=f"{label}（{len(s)}）",
               edgecolors="none" if mk != "*" else "#13306b", linewidths=0.4, zorder=2)
ax.invert_yaxis()
ax.set_xlabel("色（Gaia BP−RP）　← 青い　赤い →")
ax.set_ylabel("明るさ（Gaia G 等級）　↑ 明るい")
ax.set_title(f"Collinder 463 の所属星 {len(fin)} 星（所属確率 0.5 以上、G≤15.5）", fontsize=10)
ax.legend(fontsize=8, loc="lower left", frameon=False)
ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(OUT / "fig1_cmd.png", dpi=150); plt.close(fig)
print("fig1", {k: int((fin.final_class == k).sum()) for k, *_ in style})

# ---- 図 2: 光の混入の例 ----
import lightkurve as lk
import pyvo
from scipy.ndimage import median_filter
SID, F0, SEC, SIZE = 534352072599168384, 3.1615, 58, 11
SRC = 534352106958902784  # 信号が実際に来ていた星（04c で重心から 0.16 画素）
tap = pyvo.dal.TAPService("https://gaia.ari.uni-heidelberg.de/tap")
me = tap.run_sync(f"SELECT ra, dec, phot_g_mean_mag FROM gaiadr3.gaia_source WHERE source_id={SID}").to_table()[0]
stars = tap.run_sync(f"""SELECT source_id, ra, dec, phot_g_mean_mag FROM gaiadr3.gaia_source
    WHERE 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{me['ra']},{me['dec']},0.04)) AND phot_g_mean_mag < 17""").to_table()
tpf = lk.search_tesscut(f"{me['ra']} {me['dec']}", sector=SEC)[0].download(
    cutout_size=SIZE, download_dir="data/tess_cache", quality_bitmask="hard")
good = np.isfinite(tpf.flux.value).all(axis=(1, 2)) & (tpf.quality == 0)
t = tpf.time.value[good]; flat = tpf.flux.value[good].astype(float).reshape(good.sum(), -1)
flat = flat - np.array([np.median(np.sort(r)[: max(3, r.size // 5)]) for r in flat])[:, None]
mean_img = flat.mean(axis=0).reshape(SIZE, SIZE)
win = max(3, int(round(3.0 / np.median(np.diff(t)))) | 1)
det = flat - median_filter(flat, size=(win, 1), mode="nearest")
X = np.column_stack([np.sin(2 * np.pi * F0 * t), np.cos(2 * np.pi * F0 * t), np.ones_like(t)])
coef, *_ = np.linalg.lstsq(X, det, rcond=None)
amp_img = np.hypot(coef[0], coef[1]).reshape(SIZE, SIZE)
px, py = tpf.wcs.all_world2pix(np.array(stars["ra"]), np.array(stars["dec"]), 0)
ids = np.array(stars["source_id"]); gm = np.array(stars["phot_g_mean_mag"])
inside = (px > -0.5) & (px < SIZE - 0.5) & (py > -0.5) & (py < SIZE - 0.5)
it, isrc = np.where(ids == SID)[0][0], np.where(ids == SRC)[0][0]
sep_px = float(np.hypot(px[it] - px[isrc], py[it] - py[isrc]))

fig, axs = plt.subplots(1, 2, figsize=(10, 4.9))
for a, img, title, cmap in ((axs[0], np.sqrt(np.clip(mean_img - np.percentile(mean_img, 5), 0, None)), "TESS の画像（1 マス＝21″、明るいほど星の光が多い）", "gray"),
                            (axs[1], amp_img, f"{F0:.2f} 回/日 の明るさの揺れの大きさ", "magma")):
    a.imshow(img, origin="lower", cmap=cmap)
    for k in np.where(inside)[0]:
        a.plot(px[k], py[k], "o", mfc="none", mec="#7fd3ff", ms=max(3, 2 * (17 - gm[k])), mew=0.8)
    a.plot(px[it], py[it], "+", c="#2a9df4", ms=18, mew=2.5)
    a.plot(px[isrc], py[isrc], "o", mfc="none", mec="#ff4d6d", ms=16, mew=2)
    a.set_title(title, fontsize=10); a.set_xticks([]); a.set_yticks([])
axs[1].annotate(f"調べたかった星（G {me['phot_g_mean_mag']:.1f}）", (px[it], py[it]), (px[it] + 0.6, py[it] + 3.2),
                color="#2a9df4", fontsize=9, arrowprops=dict(arrowstyle="-", color="#2a9df4"))
axs[1].annotate(f"揺れの出どころ（G {gm[isrc]:.1f}、所属星ではない）", (px[isrc], py[isrc]), (0.2, -0.9),
                color="#ff4d6d", fontsize=9, annotation_clip=False, arrowprops=dict(arrowstyle="-", color="#ff4d6d"))
fig.suptitle(f"隣の星の光が混ざっていた例：{sep_px:.1f} マス（約 {sep_px * 21:.0f}″）離れた暗い星の変光が乗っていた", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig2_contamination.png", dpi=150); plt.close(fig)
print("fig2 sep_px", round(sep_px, 2))
