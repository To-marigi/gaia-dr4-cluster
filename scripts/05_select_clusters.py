"""手順5: 本番の星団候補を選ぶ（夜間に回せる単位）。
使い方: python scripts/05_select_clusters.py
出力: results/cluster_candidates.csv と .meta.json、進み具合 results/cluster_candidates.log、
      星団ごとのキャッシュ results/cluster_candidates_cache.jsonl（途中で止めても次回はそこから再開）

1. HR23 の星団表（data/hr23_clusters.csv。無ければ VizieR から取得）を条件で絞る:
   Type=o、CST≥5、CMDCl50≥0.5（HR23 の推奨する信頼できる星団）、所属星 N 300–1500、
   距離 ≤1500 pc（F 型主系列が G≲15 に入る）、AV≤1.5、
   logAge 8.0–9.3（1–20 億年。下限: A–F 型が主系列に乗っている。上限: 転向点より上の A–F 型 γ Dor/δ Sct が抜け切らない。
   9.0 にすると練習台の NGC 6811（9.03）自体が外れるので 9.3 とした）、
   r50 ≤0.5°（全件を見切れる広さ）。
2. 各星団について調べる:
   - n_p05: HR23 members で所属確率 ≥0.5 の星数（完全性の主張の母数）
   - TESS の観測セクター数（TESScut で中心が入るセクター）
   - 混み具合: r50 内の Gaia DR3 G<16 の星数 ÷ 面積（TESS 1 画素=21″ あたりの星数に換算）
   - VSX の既知変光星数（r50 内、Gaia 由来を除く）
   - arXiv の要旨に星団名を含む論文数と、そのうち変光関連の語を含む論文数
3. 明らかに研究され尽くした星団（Kepler/K2 の主要星団、近傍の有名星団）は除外リストで落とす。
注意: arXiv は 1990 年代以前の論文を拾えない。最終判断は ADS で個別に確認する。
"""
import json, time, datetime, warnings, re
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import pyvo
import lightkurve as lk
from astroquery.vizier import Vizier
from astropy.coordinates import SkyCoord
import astropy.units as u

warnings.filterwarnings("ignore")
VIZ = "vizier.cfa.harvard.edu"
EXCLUDE = {  # よく研究された星団（Kepler/K2 視野・近傍の有名星団）
    "NGC_6811", "NGC_6866", "NGC_6819", "NGC_6791", "NGC_2632", "NGC_6475", "NGC_1039", "IC_4651",
    "NGC_752", "IC_4756", "NGC_6633", "Blanco_1", "Melotte_25", "Melotte_22", "NGC_2682", "NGC_188",
    "NGC_2516", "NGC_2168", "NGC_2158", "Ruprecht_147", "NGC_3532", "NGC_2451A", "IC_2602", "IC_2391",
}
VAR_WORDS = ["variable", "variables", "variability", "pulsating", "pulsator", "pulsators", "eclipsing",
             "Scuti", "Doradus", "rotation period", "rotation periods", "light curves", "TESS", "Kepler"]

p = Path("data/hr23_clusters.csv")
if not p.exists():
    v = Vizier(columns=["Name", "Type", "CST", "N", "RA_ICRS", "DE_ICRS", "GLON", "GLAT", "r50", "rt", "dist50",
                        "logAge50", "AV50", "CMDCl50", "Plx", "pmRA", "pmDE", "isMerged"], row_limit=-1)
    v.VIZIER_SERVER = VIZ
    v.get_catalogs("J/A+A/673/A114/clusters")[0].write(p, format="csv")
t = pd.read_csv(p)
s = t[(t.Type == "o") & (t.CST >= 5) & (t.CMDCl50 >= 0.5) & t.N.between(300, 1500) & (t.dist50 <= 1500)
      & (t.AV50 <= 1.5) & t.logAge50.between(8.0, 9.3) & (t.r50 <= 0.5)].copy()
n_filtered = len(s)
s["excluded_well_studied"] = s.Name.isin(EXCLUDE)
s = s[~s.excluded_well_studied].copy()
s["ELAT"] = SkyCoord(s.RA_ICRS.values * u.deg, s.DE_ICRS.values * u.deg).barycentrictrueecliptic.lat.deg
print(f"条件で {n_filtered} 星団 → 除外後 {len(s)}")

tap = pyvo.dal.TAPService("https://gaia.ari.uni-heidelberg.de/tap")
vm = Vizier(columns=["Name", "Prob", "Gmag"], row_limit=-1); vm.VIZIER_SERVER = VIZ
G_TESS = 15.5   # QLP の光度曲線が使い物になる目安の明るさ


def tess_breakdown(sectors):
    """セクター番号 → 露出（FFI のケイデンス）とサイクル。S1–26: 30 分、S27–55: 10 分、S56 以降: 200 秒。"""
    cyc_start = [1, 14, 27, 40, 56, 70, 84, 97, 110]
    cyc = lambda s: max(i for i, c0 in enumerate(cyc_start, 1) if s >= c0)
    return {"tess_sector_list": ";".join(map(str, sectors)),
            "tess_n_30min": sum(1 for s in sectors if s <= 26),
            "tess_n_10min": sum(1 for s in sectors if 27 <= s <= 55),
            "tess_n_200s": sum(1 for s in sectors if s >= 56),
            "tess_n_cycles": len({cyc(s) for s in sectors})}
vv = Vizier(columns=["Name", "Type"], row_limit=-1); vv.VIZIER_SERVER = VIZ


def arxiv_count(query):
    for _ in range(3):
        try:
            # max_results=0 はエラー応答（件数 1 の "Error" エントリ）になるので 1 にする
            r = requests.get("https://export.arxiv.org/api/query", params={"search_query": query, "max_results": 1}, timeout=30)
            m = re.search(r"<opensearch:totalResults[^>]*>(\d+)<", r.text)
            if m and "arxiv.org/api/errors" not in r.text:
                return int(m.group(1))
        except Exception:
            pass
        time.sleep(5)
    return -1


# 進み具合のログと、星団ごとのキャッシュ（途中で止めても再開できる）
LOG = Path("results/cluster_candidates.log")
CACHE = Path("results/cluster_candidates_cache.jsonl")
cache = {}
if CACHE.exists():
    for line in CACHE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line); cache.setdefault(d["Name"], {}).update(d)
NON_ARXIV = ["n_all", "n_p05", "tess_sectors", "gaia_G16_in_r50", "stars_G16_per_tess_px", "vsx_in_r50", "vsx_gaia_in_r50"]
old = Path("results/cluster_candidates.csv")
if old.exists():   # 以前の実行で取れた arXiv 以外の値を引き継ぐ（arXiv 列は以前の不具合で無効なので引き継がない）
    for _, o in pd.read_csv(old).iterrows():
        d = cache.setdefault(o.Name, {"Name": o.Name})
        for k in NON_ARXIV:
            if k in o and k not in d and pd.notna(o[k]) and o[k] >= 0:
                d[k] = o[k].item() if hasattr(o[k], "item") else o[k]


def log(msg):
    line = f"{datetime.datetime.now().strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def ok(rec, *keys):
    return all(k in rec and rec[k] is not None and rec[k] >= 0 for k in keys)


rows = []
log(f"開始: {len(s)} 星団（キャッシュ済み {sum(1 for n in s.Name if ok(cache.get(n, {}), *NON_ARXIV, 'arxiv_total', 'arxiv_variability'))}）")
for i, (_, c) in enumerate(s.iterrows(), 1):
    name = c.Name
    sp = name.replace("_", " ")
    rec = dict(cache.get(name, {"Name": name}))
    if not ok(rec, "n_all", "n_p05", "n_p05_tess"):
        try:
            m = vm.query_constraints(catalog="J/A+A/673/A114/members", Name=f"={name}")[0]
            pr, gm = np.array(m["Prob"]), np.array(m["Gmag"], float)
            rec["n_all"] = len(m); rec["n_p05"] = int((pr >= 0.5).sum())
            # TESS で実際に測れる母数: p≥0.5 かつ G≤15.5
            rec["n_p05_tess"] = int(((pr >= 0.5) & (gm <= G_TESS)).sum())
        except Exception:
            rec["n_all"] = rec["n_p05"] = rec["n_p05_tess"] = -1
    if not ok(rec, "tess_sectors", "tess_n_cycles"):
        try:
            sr = lk.search_tesscut(f"{c.RA_ICRS} {c.DE_ICRS}")
            secs = sorted(int(str(x).split()[-1]) for x in sr.table["mission"])
            rec["tess_sectors"] = len(secs)
            rec.update(tess_breakdown(secs))
        except Exception:
            rec["tess_sectors"] = rec["tess_n_cycles"] = -1
    if not ok(rec, "gaia_G16_in_r50"):
        try:
            n16 = int(tap.run_sync(f"""SELECT COUNT(*) AS n FROM gaiadr3.gaia_source WHERE phot_g_mean_mag < 16
                AND 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{c.RA_ICRS},{c.DE_ICRS},{c.r50}))""").to_table()["n"][0])
            rec["gaia_G16_in_r50"] = n16
            rec["stars_G16_per_tess_px"] = round(n16 / (np.pi * (c.r50 * 3600 / 21.0) ** 2), 4)
        except Exception:
            rec["gaia_G16_in_r50"] = rec["stars_G16_per_tess_px"] = -1
    if not ok(rec, "vsx_in_r50"):
        try:
            r = vv.query_region(SkyCoord(c.RA_ICRS * u.deg, c.DE_ICRS * u.deg), radius=c.r50 * u.deg, catalog="B/vsx/vsx")
            names = [str(x) for x in r[0]["Name"]] if len(r) else []
            rec["vsx_in_r50"] = sum(1 for x in names if not x.startswith("Gaia"))
            rec["vsx_gaia_in_r50"] = sum(1 for x in names if x.startswith("Gaia"))
        except Exception:
            rec["vsx_in_r50"] = rec["vsx_gaia_in_r50"] = -1
    # arXiv（星団名は "NGC 2360" と "NGC2360" の両方）
    alt = sp.replace(" ", "")
    nm = f'(abs:"{sp}" OR abs:"{alt}" OR ti:"{sp}" OR ti:"{alt}")' if alt != sp else f'(abs:"{sp}" OR ti:"{sp}")'
    if not ok(rec, "arxiv_total"):
        rec["arxiv_total"] = arxiv_count(nm); time.sleep(3)
    if not ok(rec, "arxiv_variability"):
        words = " OR ".join(f'abs:"{w}"' for w in VAR_WORDS)
        rec["arxiv_variability"] = arxiv_count(f"{nm} AND ({words})"); time.sleep(3)
    with CACHE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    rows.append(rec)
    log(f"[{i}/{len(s)}] {name} n_p05={rec.get('n_p05')}（G≤15.5: {rec.get('n_p05_tess')}） TESS={rec.get('tess_sectors')}（30m/10m/200s={rec.get('tess_n_30min')}/{rec.get('tess_n_10min')}/{rec.get('tess_n_200s')}、{rec.get('tess_n_cycles')}サイクル） "
        f"混み={rec.get('stars_G16_per_tess_px')} VSX={rec.get('vsx_in_r50')} arXiv={rec.get('arxiv_total')}/{rec.get('arxiv_variability')}")

r = pd.DataFrame(rows).merge(s, on="Name")
r["vsx_per_member"] = (r.vsx_in_r50 / r.n_all).round(3)
r.to_csv("results/cluster_candidates.csv", index=False)
meta = {"filters": "Type=o, CST>=5, CMDCl50>=0.5, N 300-1500, dist50<=1500 pc, AV50<=1.5, logAge50 8.0-9.3, r50<=0.5 deg", "G_tess_limit": G_TESS,
        "n_after_filters": n_filtered, "excluded_well_studied": sorted(EXCLUDE), "n_candidates": len(r),
        "var_words": VAR_WORDS, "caveat": "arXiv は 1990 年代以前を拾えない。最終判断は ADS で個別確認",
        "n_arxiv_failed": int(((r.arxiv_total < 0) | (r.arxiv_variability < 0)).sum()),
        "fetched_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
Path("results/cluster_candidates.meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
