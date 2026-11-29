"""手順3: 既知変光星の文献カタログと、所属星（全確率）＋ Gaia DR3 変光情報を位置で突き合わせる。
使い方: python scripts/03_literature_xmatch.py results/NGC_6811_members_p0.0_dr3vari.csv data/NGC_6811_members_p0.0.csv
  第1引数: 02 の出力（全所属星について DR3 変光フラグ付き）
  第2引数: 01 の出力（座標・固有運動・所属確率。p=0 で全所属星を取ったもの）
出力: results/<cluster>_literature_xmatch.csv（所属星1行ずつ、文献ごとの一致・種類・周期）
      results/<cluster>_literature_unmatched.csv（星団専用の文献に載っているが所属星と一致しない星）
      同名の .meta.json（文献カタログ・照合半径・件数）

方針:
  - 所属星の Gaia 座標（epoch 2016.0）を固有運動で J2000 に戻してから、半径 MATCH_ARCSEC で最近傍照合。
  - VSX のうち名前が "Gaia" で始まる登録は Gaia 由来なので、DR3 との比較では循環になる。別の列に分ける。
  - Sandquist+2016 の field 表は Type=p（脈動星）だけを変光星として使う（m は変光星でない明るい星）。
  - Sandquist+2016 Table 9 の注記コード（arXiv:1608.03917 の脚注で確認）:
      B=Balona+2011 MNRAS 413, 2403 / D=Debosscher+2011 A&A 529, A89 / T=Tkachenko+2013 A&A 556, A52
      U=Uytterhoeven+2011 A&A 534, A125 / vC=van Cauteren+2005 CoAst 146, 21 / L=Luo+2009 NewA 14, 584
  - Debosscher+2011 は Kepler Q1 の全星を自動分類した表（全星に何らかの分類が付く）なので、
    「既知変光星」には数えず参考列にする（COUNTED=False）。
  - Uytterhoeven+2011 の分類は table3（KIC と Class のみ）にあるので、stars 表の座標と KIC でつなぐ。
"""
import sys, json, datetime
from pathlib import Path
import numpy as np
import astropy.units as u
from astropy.table import Table
from astropy.coordinates import SkyCoord
from astroquery.vizier import Vizier

MATCH_ARCSEC = 2.0
SERVERS = ["vizier.cds.unistra.fr", "vizier.cfa.harvard.edu"]

# key: (VizieR表, 説明, 種類の列, 周期の列, 星団専用か)
# 星団ごとに照合先を変える。NGC 6811 は Kepler 視野なので Kepler 系のカタログを使う。
# それ以外の星団は全天の変光星カタログ（DEFAULT_SOURCES）を使う。
SOURCES_NGC_6811 = {
    "sandquist2016": ("J/ApJ/831/11/field", "Sandquist+2016 NGC 6811 field の脈動星（Type=p）", "Notes", None, True),
    "curtis2019":    ("J/ApJ/879/49/table1", "Curtis+2019 NGC 6811 所属星の自転周期", None, "Per", True),
    "meibom2011":    ("J/ApJ/733/L9/table1", "Meibom+2011 NGC 6811 所属星の自転周期", None, "Per", True),
    "kebc":          ("J/AJ/151/68/catalog", "Kepler 食連星カタログ第3版（Kirk+2016）", "Morph", "Per", False),
    "mcquillan2014": ("J/ApJS/211/24/table1", "McQuillan+2014 Kepler 自転周期", None, "Prot", False),
    "santos2021":    ("J/ApJS/255/17/table1", "Santos+2021 Kepler 自転周期", None, "Prot", False),
    "uytterhoeven2011": ("J/A+A/534/A125/table3", "Uytterhoeven+2011 Kepler A–F 星の δ Sct / γ Dor / hybrid 分類", "Class", None, False),
    "tkachenko2013": ("J/A+A/556/A52/target", "Tkachenko+2013 Kepler γ Dor 候補の分類", "Class", None, False),
    "vsx":           ("B/vsx/vsx", "VSX（AAVSO）Gaia由来を除く", "Type", "Period", False),
    "vsx_gaia":      ("B/vsx/vsx", "VSX のうち Gaia 由来の登録（DR3と循環するので参考）", "Type", "Period", False),
    "debosscher2011": ("J/A+A/529/A89/q1-class", "Debosscher+2011 Kepler Q1 全星の自動分類（参考）", "V1", None, False),
}
# 全天の変光星カタログ（2026-11-29 に CfA ミラーで Collinder 463 周辺の件数と列を確認）
#   ZTF は Chen+2020 の table2（分類つきの周期変光星）だけ使う。table3 は分類の列がない別の表なので使わない。
#   ATLAS（J/AJ/156/241）は Collinder 463 の周辺で 0 件だったので入れていない。
DEFAULT_SOURCES = {
    "vsx":         ("B/vsx/vsx", "VSX（AAVSO）Gaia由来を除く", "Type", "Period", False),
    "ztf_chen2020": ("J/ApJS/249/18/table2", "ZTF 周期変光星カタログ（Chen+2020）", "Type", "Per", False),
    "asassn_v":    ("II/366/catv2021", "ASAS-SN 変光星カタログ（2021年版）", "Type", "Per", False),
    "vsx_gaia":    ("B/vsx/vsx", "VSX のうち Gaia 由来の登録（DR3と循環するので参考）", "Type", "Period", False),
}
SOURCES_BY_CLUSTER = {"NGC_6811": SOURCES_NGC_6811}
# n_lit（既知変光星として数える文献）に入れないもの
NOT_COUNTED = {"vsx_gaia", "debosscher2011"}
# 座標がない表 → KIC でつなぐ座標表
KIC_COORDS = {"J/A+A/534/A125/table3": "J/A+A/534/A125/stars"}
# 種類・周期のほかに残す列
EXTRA_COLS = {"debosscher2011": ["pV1", "Mdist1", "f1"], "uytterhoeven2011": ["f", "amp"]}

vari_path, mem_path = Path(sys.argv[1]), Path(sys.argv[2])
mem_meta = json.loads(Path(str(mem_path).replace(".csv", ".meta.json")).read_text(encoding="utf-8"))
cluster = mem_meta["cluster"]
SOURCES = SOURCES_BY_CLUSTER.get(cluster, DEFAULT_SOURCES)
mem =Table.read(mem_path, format="csv")
var = Table.read(vari_path, format="csv")
src_col = mem_meta["source_col"]

# DR3 変光情報を所属星表に付ける（02 は source_id 順が変わるので辞書で）
vdict = {int(r["source_id"]): r for r in var}
if set(vdict) != set(int(x) for x in mem[src_col]):
    sys.exit("02 の結果と所属星リストの source_id が一致しません。同じ p の組み合わせか確認してください。")

def s(x):
    return "" if np.ma.is_masked(x) else str(x).strip()

out = Table()
out["source_id"] = np.asarray(mem[src_col], dtype="int64")
out["Prob"] = mem["Prob"]
out["Gmag"] = mem["Gmag"]
out["BP_RP"] = mem["BP-RP"]
out["dr3_flag"] = [s(vdict[int(i)]["phot_variable_flag"]) for i in out["source_id"]]
out["dr3_class"] = [s(vdict[int(i)]["best_class_name"]) for i in out["source_id"]]

# epoch 2016.0 → J2000.0（固有運動は mas/yr、RA は μα* = μα cosδ）
dt = -16.0
dec = np.asarray(mem["DE_ICRS"], float)
pmra = np.nan_to_num(np.asarray(mem["pmRA"], float))
pmde = np.nan_to_num(np.asarray(mem["pmDE"], float))
ra2000 = np.asarray(mem["RA_ICRS"], float) + pmra * dt / 3.6e6 / np.cos(np.radians(dec))
de2000 = dec + pmde * dt / 3.6e6
mc = SkyCoord(ra2000 * u.deg, de2000 * u.deg)
center = SkyCoord(np.mean(mc.ra), np.mean(mc.dec))
radius = mc.separation(center).max() + 1 * u.arcmin


def query(cat):
    for server in SERVERS:
        v = Vizier(columns=["**"], row_limit=-1)
        v.VIZIER_SERVER = server
        try:
            if cat in KIC_COORDS:
                # 座標なしの表は全件取り、座標表（円内）と KIC でつなぐ
                body = v.get_catalogs(cat)[0]
                pos = v.query_region(center, radius=radius, catalog=KIC_COORDS[cat])
                pos = pos[0] if len(pos) else Table()
                kic_pos = {s(k): j for j, k in enumerate(pos["KIC"])} if len(pos) else {}
                keep = [i for i, k in enumerate(body["KIC"]) if s(k) in kic_pos]
                t = body[keep]
                for c in ("RAJ2000", "DEJ2000"):
                    t[c] = [pos[c][kic_pos[s(k)]] for k in t["KIC"]]
                return t, server
            r = v.query_region(center, radius=radius, catalog=cat)
            return (r[0] if len(r) else Table()), server
        except Exception as e:
            print(f"[warn] {server} {cat}: {str(e)[:120]}", file=sys.stderr)
    sys.exit(f"{cat} を取得できません。")


def coords(t):
    for ra, de in (("RAJ2000", "DEJ2000"), ("_RA", "_DE"), ("_RA.icrs", "_DE.icrs")):
        if ra in t.colnames:
            try:
                return SkyCoord(np.asarray(t[ra], float) * u.deg, np.asarray(t[de], float) * u.deg)
            except ValueError:   # 一部の表は六十進（"19 37 03.23"）で返る
                return SkyCoord([s(x) for x in t[ra]], [s(x) for x in t[de]], unit=(u.hourangle, u.deg))
    sys.exit(f"座標列が見つかりません: {t.colnames}")


def ident(row, t):
    for c in ("Name", "KIC", "S71", "Seq", "ID"):
        if c in t.colnames and s(row[c]):
            return f"{c} {s(row[c])}"
    return f"recno {s(row['recno'])}"


cache, meta_src, unmatched = {}, {}, []
out["kic"] = [""] * len(out)
out["kic"] = out["kic"].astype("U12")
for key, (cat, desc, tcol, pcol, cluster_specific) in SOURCES.items():
    if cat not in cache:
        cache[cat] = query(cat)
    t, server = cache[cat]
    if key == "sandquist2016":
        t = t[np.array([s(x) for x in t["Type"]]) == "p"]
    if key.startswith("vsx"):
        is_gaia = np.char.startswith(np.array([s(x) for x in t["Name"]]), "Gaia")
        t = t[is_gaia] if key == "vsx_gaia" else t[~is_gaia]
    n_in_cone = len(t)
    hit = np.zeros(len(out), bool)
    typ = np.full(len(out), "", dtype="U40")
    per = np.full(len(out), np.nan)
    sep = np.full(len(out), np.nan)
    lid = np.full(len(out), "", dtype="U40")
    extra = {c: np.full(len(out), "", dtype="U20") for c in EXTRA_COLS.get(key, [])}
    n_ambig = 0
    if n_in_cone:
        lc = coords(t)
        # 文献の各星 → 最も近い所属星
        idx, d2, _ = lc.match_to_catalog_sky(mc)
        ok = d2.arcsec <= MATCH_ARCSEC
        for j in np.where(ok)[0]:
            i = idx[j]
            if hit[i]:            # 同じ所属星に文献の星が2つ以上当たった
                n_ambig += 1
                if d2[j].arcsec >= sep[i]:
                    continue
            hit[i] = True
            sep[i] = d2[j].arcsec
            typ[i] = s(t[tcol][j]) if tcol else ""
            per[i] = float(t[pcol][j]) if pcol and s(t[pcol][j]) not in ("", "nan") else np.nan
            lid[i] = ident(t[j], t)
            for c in extra:
                extra[c][i] = s(t[c][j])
            if "KIC" in t.colnames and s(t["KIC"][j]) and not out["kic"][i]:
                out["kic"][i] = s(t["KIC"][j])
        if cluster_specific:
            for j in np.where(~ok)[0]:
                unmatched.append({"source": key, "id": ident(t[j], t),
                                  "ra_j2000": float(lc[j].ra.deg), "dec_j2000": float(lc[j].dec.deg),
                                  "nearest_member_sep_arcsec": round(float(d2[j].arcsec), 2),
                                  "type": s(t[tcol][j]) if tcol else "",
                                  "period": s(t[pcol][j]) if pcol else ""})
    out[f"{key}"] = hit
    out[f"{key}_id"] = lid
    if tcol:
        out[f"{key}_type"] = typ
    if pcol:
        out[f"{key}_per"] = per
    for c, vals in extra.items():
        out[f"{key}_{c}"] = vals
    out[f"{key}_sep"] = np.round(sep, 3)
    meta_src[key] = {"vizier_table": cat, "description": desc, "vizier_server": server,
                     "counted_in_n_lit": key not in NOT_COUNTED,
                     "n_in_cone": n_in_cone, "n_matched_members": int(hit.sum()),
                     "n_matched_members_p0.5": int((hit & (np.asarray(out["Prob"]) >= 0.5)).sum()),
                     "n_extra_hits_same_member": n_ambig}
    print(f"{key:14s} 円内 {n_in_cone:5d} / 所属星と一致 {hit.sum():3d}（p≥0.5: {meta_src[key]['n_matched_members_p0.5']}）")

lit_keys = [k for k in SOURCES if k not in NOT_COUNTED]
out["n_lit"] = np.sum([np.asarray(out[k]) for k in lit_keys], axis=0)

# Curtis+2019 は Gaia DR2 ID を持っている。DR3 ID と一致するかの確認用
if "J/ApJ/879/49/table1" in cache and "Gaia" in cache["J/ApJ/879/49/table1"][0].colnames:
    ct = cache["J/ApJ/879/49/table1"][0]
    dr2 = set(int(x) for x in ct["Gaia"] if s(x))
    both = out["curtis2019"]
    same = sum(1 for i, h in zip(out["source_id"], both) if h and int(i) in dr2)
    meta_src["curtis2019"]["n_matched_with_same_gaia_id"] = same

stem = f"{cluster}_literature"
Path("results").mkdir(exist_ok=True)
out.write(Path("results") / f"{stem}_xmatch.csv", format="csv", overwrite=True)
Table(rows=unmatched, names=list(unmatched[0].keys())).write(
    Path("results") / f"{stem}_unmatched.csv", format="csv", overwrite=True) if unmatched else None

p05 = np.asarray(out["Prob"]) >= 0.5
dr3v = np.asarray(out["dr3_flag"]) == "VARIABLE"
lit = np.asarray(out["n_lit"]) > 0
summary = {}
for name, sel in (("all", np.ones(len(out), bool)), ("p0.5", p05)):
    summary[name] = {"n": int(sel.sum()),
                     "dr3_VARIABLE_and_lit": int((sel & dr3v & lit).sum()),
                     "dr3_VARIABLE_only": int((sel & dr3v & ~lit).sum()),
                     "lit_only": int((sel & ~dr3v & lit).sum()),
                     "neither": int((sel & ~dr3v & ~lit).sum())}
meta = {"cluster": cluster, "members_meta": mem_meta, "vari_input": str(vari_path).replace("\\", "/"),
        "match_radius_arcsec": MATCH_ARCSEC, "epoch_propagation": "Gaia 2016.0 → J2000.0 linear pm",
        "cone_center_j2000_deg": [round(center.ra.deg, 5), round(center.dec.deg, 5)],
        "cone_radius_arcmin": round(radius.to(u.arcmin).value, 2),
        "literature_keys_counted_in_n_lit": lit_keys,
        "sources": meta_src, "summary": summary, "n_unmatched_cluster_specific": len(unmatched),
        "fetched_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
Path("results", f"{stem}_xmatch.meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False))
print(f"星団専用文献で所属星と一致しない星: {len(unmatched)}")
