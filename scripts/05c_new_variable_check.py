"""手順5c: TESS で帰属を確かめた変光が、既存のカタログに載っていないかを確かめる（「新しい変光星か」の下調べ）。
使い方: python scripts/05c_new_variable_check.py Collinder_463
入力:  results/<cl>_tess_census_final.csv（04i）、results/<cl>_literature_xmatch.csv（03: VSX・ZTF・ASAS-SN）
出力:
  results/new_var_check_simbad.csv            … SIMBAD の主な名前と天体の種類（otype）
  results/new_var_check_vizier.json           … TESS を使った変光星カタログとの照合
  results/<cl>_new_variable_candidates.csv    … 帰属確認済みで、DR3 で判定なし、どのカタログにも変光星として載っていない星

照合先:
  - 03 の結果: VSX（Gaia 由来の登録を含む）、ZTF 周期変光星（Chen+2020）、ASAS-SN 変光星
  - SIMBAD（CfA ミラーの TAP）: 天体の種類が「*」以外（V*, dS*, gD*, EB*, Ro* など）なら、何かのカタログで変光星とされている
    （SIMBAD の otypes 表や論文数の結合は CfA ミラーで時間切れになったので、basic 表の otype だけを見る）
  - VizieR: Fetherolf+2023（TESS 2 分ケイデンスの変光星、J/ApJS/268/4、座標と TIC の両方）、Skarka+2022（TESS 北天の A–F 型脈動星、
    J/A+A/666/A142）、IJspeert+2021（TESS の OBA 型星、J/A+A/652/A120。oba-cat は候補星の一覧で変光の判定ではない）、
    Prsa+2022（TESS 食連星 S1–26、J/ApJS/258/16）
限界: VizieR のキーワード検索が CfA ミラーでほとんど動かなかったので、照合先は名前を知っているカタログに限られる。
      SIMBAD に取り込まれていない最近の TESS の大規模カタログ（FFI からの変光星の全天カタログなど）に載っている可能性は残る。
"""
import sys, io, json, time
import numpy as np
import pandas as pd
import requests
from astropy.io.votable import parse_single_table
from astroquery.vizier import Vizier
import astropy.units as u
from astropy.coordinates import SkyCoord

cl = sys.argv[1]
SIMBAD = "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync"


def simbad(adql):
    r = requests.post(SIMBAD, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "QUERY": adql}, timeout=40)
    r.raise_for_status()
    return parse_single_table(io.BytesIO(r.content)).to_table().to_pandas()


fin = pd.read_csv(f"results/{cl}_tess_census_final.csv")
tgt = fin[fin.final_class.isin(["attributed", "ambiguous"])][["source_id", "final_class", "tic"]].reset_index(drop=True)
mem = pd.read_csv(f"data/{cl}_members_p0.0.csv").set_index("GaiaDR3")

# SIMBAD（1 星ずつ、軽い問い合わせ）
rows = []
for sid, cls in zip(tgt.source_id, tgt.final_class):
    rec = {"source_id": int(sid), "final_class": cls}
    for _ in range(3):
        try:
            r = simbad(f"SELECT b.main_id, b.otype, b.sp_type FROM ident AS i JOIN basic AS b ON b.oid=i.oidref WHERE i.id='Gaia DR3 {sid}'")
            rec.update({"in_simbad": bool(len(r)), "main_id": r.main_id.iloc[0] if len(r) else None,
                        "otype": r.otype.iloc[0] if len(r) else None, "sp_type": r.sp_type.iloc[0] if len(r) else None})
            break
        except Exception as e:
            rec["error"] = str(e)[:60]; time.sleep(5)
    rows.append(rec)
sim = pd.DataFrame(rows)
sim.to_csv("results/new_var_check_simbad.csv", index=False)
print("SIMBAD:", sim.groupby(["final_class", "otype"], dropna=False).size().to_dict())

# VizieR の TESS 変光星カタログ
mc = SkyCoord(mem.loc[tgt.source_id].RA_ICRS.values * u.deg, mem.loc[tgt.source_id].DE_ICRS.values * u.deg)
center = SkyCoord(np.mean(mc.ra), np.mean(mc.dec)); rad = mc.separation(center).max() + 2 * u.arcmin
tics = set(str(int(x)) for x in tgt.tic.dropna())
v = Vizier(columns=["**"], row_limit=-1); v.VIZIER_SERVER = "vizier.cfa.harvard.edu"
cats = {"J/ApJS/268/4": "Fetherolf+2023", "J/A+A/666/A142": "Skarka+2022", "J/A+A/652/A120": "IJspeert+2021", "J/ApJS/258/16": "Prsa+2022"}
viz = {}
for cat, name in cats.items():
    r = v.query_region(center, radius=rad, catalog=cat)
    hits, n = [], 0
    for k in r.keys():
        tb = r[k]; n += len(tb)
        if "RAJ2000" in tb.colnames:
            lc = SkyCoord(np.asarray(tb["RAJ2000"], float) * u.deg, np.asarray(tb["DEJ2000"], float) * u.deg)
            idx, d2, _ = lc.match_to_catalog_sky(mc)
            hits += [{"table": k, "source_id": int(tgt.source_id.iloc[idx[j]])} for j in np.where(d2.arcsec < 2)[0]]
        if "TIC" in tb.colnames:
            hits += [{"table": k, "tic": str(x).strip()} for x in tb["TIC"] if str(x).strip() in tics]
    viz[cat] = {"name": name, "n_in_cone": n, "hits": hits}
v2 = Vizier(columns=["TIC"], row_limit=-1); v2.VIZIER_SERVER = "vizier.cfa.harvard.edu"
tl = sorted(tics); th = []
for k in range(0, len(tl), 20):
    r = v2.query_constraints(catalog="J/ApJS/268/4/table1", TIC="|".join("=" + x for x in tl[k:k + 20]))
    if len(r):
        th += [str(x) for x in r[0]["TIC"]]
viz["J/ApJS/268/4/table1_byTIC"] = {"hits": th}
json.dump(viz, open("results/new_var_check_vizier.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("VizieR:", {k: len(x["hits"]) for k, x in viz.items()})

# 候補一覧
lit = pd.read_csv(f"results/{cl}_literature_xmatch.csv").set_index("source_id")
viz_ids = {h["source_id"] for x in viz.values() for h in x.get("hits", []) if isinstance(h, dict) and "source_id" in h
           and not h.get("table", "").endswith("oba-cat")}
k = fin[(fin.final_class == "attributed") & (fin.dr3_flag != "VARIABLE")].merge(sim[["source_id", "main_id", "otype"]], on="source_id", how="left")
k["in_vsx_ztf_asassn"] = k.source_id.map(lambda s: bool(lit.loc[s, "vsx"] or lit.loc[s, "vsx_gaia"] or lit.loc[s, "ztf_chen2020"] or lit.loc[s, "asassn_v"]))
k["in_tess_catalogs"] = k.source_id.isin(viz_ids)
k = k[(k.otype == "*") & ~k.in_vsx_ztf_asassn & ~k.in_tess_catalogs].copy()
k["ra"] = k.source_id.map(mem.RA_ICRS); k["dec"] = k.source_id.map(mem.DE_ICRS); k["Prob"] = k.source_id.map(mem.Prob)
k = k.sort_values("max_amp_ppt", ascending=False)
k[["source_id", "main_id", "tic", "ra", "dec", "Gmag", "BP_RP", "Prob", "max_amp_ppt", "top_freqs", "attribution_source"]].to_csv(
    f"results/{cl}_new_variable_candidates.csv", index=False)
print("候補:", len(k), "星")
