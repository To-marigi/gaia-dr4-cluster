"""手順4i: TESS センサスの最終集計（04f の検出 ＋ 手作業の帰属判定 ＋ 04h の自動の帰属判定）。
使い方: python scripts/04i_census_summary.py Collinder_463 [--floor 0.8]
  NGC 2287（2026-12-07）: python scripts/04i_census_summary.py NGC_2287 --census-tag _bysector --auto-tag _bysector --tag _bysector
    --census-tag は 04f の出力の tag、--auto-tag は 04h・04j の出力の tag、--tag は出力の名前に付ける tag。
    手作業の帰属（_tess_attribution.csv）がない星団では、04j → 04h だけで決める。
    census に only_below_0.5 列がなければ「振幅の安定した再現周波数の最大が 0.5 c/d 未満」で作る（Collinder 463 の列と 162 星すべてで一致を確認）。
    dr3_flag 列がなければ results/<cl>_members_p0.0_dr3vari.csv の phot_variable_flag から付ける（表にない星は NOT_AVAILABLE）。
    DR4 の判定（results/<cl>_members_p0.0_dr4vari.csv があれば）を dr4_flag 列として足す。組の単位（group_unit）も列に残す。
入力:  results/<cl>_tess_census.csv、_tess_freqs.csv、_tess_attribution.csv（手作業）、_tess_attribution_auto_stars.csv（04h）、_tess_prf_localize_stars.csv（04j、あれば）
出力:  results/<cl>_tess_census_final.csv（1 星 1 行、final_class 列）、results/<cl>_tess_census_summary.json

final_class（QLP ありの星）:
  no_detection          … 再現した周波数なし
  attributed            … 信号が本星から来ていると確かめた（手作業 own、または 04h で own の周波数が 1 本以上）
  contaminated          … 信号は別の星から来ていた
  ambiguous             … 帰属を決められなかった
  low_conf_below_0.5    … 検出が 0.5 c/d 未満の周波数だけ（ハイパスの端の疑い。見出しの数から外して別掲）
  QLP なしの星は no_qlp のまま。
  判定の優先順: 手作業（_tess_attribution.csv、未定以外）→ 04j（_tess_prf_localize_stars.csv、未定以外）→ 手作業の未定 → 04h。
検出率は 3 通り並べる: 確認済みのみ（下限）、確認済み＋未定（上限）、最大振幅が --floor ppt 以上だけの版（下限・上限）。
「確認済み」の率は帰属の成功率にも左右される（帰属未定は明るい星に多い）ので、下限だけでは「変光が少ない」と「帰属を決めきれない」を分けられない。
振幅フロア: 検出限界が等級で 10 倍違うので、最大振幅が --floor ppt 以上のものだけを数えた検出率も出す
（G≤14.5 のどの等級帯でも検出限界の中央値は 0.8 ppt 以下）。
"""
import json, argparse, datetime
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("cluster")
ap.add_argument("--floor", type=float, default=0.8)
ap.add_argument("--census-tag", default="")
ap.add_argument("--auto-tag", default="")
ap.add_argument("--tag", default="")
a = ap.parse_args()
cl = a.cluster

cen = pd.read_csv(f"results/{cl}_tess_census{a.census_tag}.csv")
fr = pd.read_csv(f"results/{cl}_tess_freqs{a.census_tag}.csv"); fr = fr[~fr.unstable_amp]
if "only_below_0.5" not in cen:
    cen["only_below_0.5"] = cen.source_id.map(fr.groupby("source_id").freq.max() < 0.5).eq(True)
if "dr3_flag" not in cen:
    v3 = pd.read_csv(f"results/{cl}_members_p0.0_dr3vari.csv")
    cen["dr3_flag"] = cen.source_id.map(dict(zip(v3.source_id, v3.phot_variable_flag))).fillna("NOT_AVAILABLE")
v4p = Path(f"results/{cl}_members_p0.0_dr4vari.csv")
if v4p.exists() and "dr4_flag" not in cen:
    v4 = pd.read_csv(v4p)
    cen["dr4_flag"] = cen.source_id.map(dict(zip(v4.dr3_source_id, v4.phot_variable_flag)))
if "group_unit" not in cen:
    cen["group_unit"] = "consecutive"
manp = Path(f"results/{cl}_tess_attribution.csv")
man = pd.read_csv(manp) if manp.exists() else pd.DataFrame(columns=["source_id", "verdict"])
auto_p = Path(f"results/{cl}_tess_attribution_auto{a.auto_tag}_stars.csv")
auto = pd.read_csv(auto_p) if auto_p.exists() else pd.DataFrame(columns=["source_id", "star_verdict", "unresolved_neighbor"])

man_star = {}
for sid, g in man.groupby("source_id"):
    v = set(g.verdict)
    man_star[sid] = "attributed" if "own" in v else ("contaminated" if v == {"contaminated"} else "ambiguous")
auto_star = dict(zip(auto.source_id, auto.star_verdict))
unres = dict(zip(auto.source_id, auto.unresolved_neighbor))
# 04j（複数セクターの像の当てはめ）が未定以外を出した星は、04h より優先する
prf_p = Path(f"results/{cl}_tess_prf_localize{a.auto_tag}_stars.csv")
prf_star = {}
if prf_p.exists():
    prf = pd.read_csv(prf_p)
    prf_star = {s: v for s, v in zip(prf.source_id, prf.star_verdict) if v != "ambiguous"}


def final(r):
    if r.status != "ok":
        return r.status
    if r.n_robust == 0:
        return "no_detection"
    if r["only_below_0.5"]:
        return "low_conf_below_0.5"
    if r.source_id in man_star and man_star[r.source_id] != "ambiguous":
        return man_star[r.source_id]
    if r.source_id in prf_star:
        return prf_star[r.source_id]
    if r.source_id in man_star:
        return man_star[r.source_id]
    return auto_star.get(r.source_id, "unchecked")


def source(s):
    if s in man_star and man_star[s] != "ambiguous":
        return "manual"
    if s in prf_star:
        return "04j"
    return "manual" if s in man_star else ("04h" if s in auto_star else "")


cen["final_class"] = cen.apply(final, axis=1)
cen["attribution_source"] = cen.source_id.map(source)
cen["unresolved_neighbor"] = cen.source_id.map(lambda s: bool(unres.get(s, False)))
mx = fr.groupby("source_id").amp_ppt_median.max()
cen["max_amp_ppt"] = cen.source_id.map(mx)
cen.to_csv(f"results/{cl}_tess_census_final{a.tag}.csv", index=False)

ok = cen[cen.status == "ok"].copy()
bins = [0, 11, 12, 13, 14, 14.5]
ok["Gbin"] = pd.cut(ok.Gmag, bins).astype(str)
tab = pd.crosstab(ok.Gbin, ok.final_class, margins=True)
att = ok[ok.final_class == "attributed"]
rate = []
for gb, g in ok.groupby("Gbin", observed=True):
    n = len(g)
    # 率は 3 通り: 確認済みのみ（下限）、確認済み＋未定（上限）、振幅フロア版（下限と上限）
    # 「確認済み」の率は検出感度だけでなく帰属の成功率にも左右される（帰属未定は明るい星に多い）ので、下限と上限を並べる
    isatt = g.final_class == "attributed"
    isamb = g.final_class == "ambiguous"
    big = g.max_amp_ppt >= a.floor
    lim = float(g["best_limit_0.4-5_ppt"].median())
    rate.append({"G": gb, "n_qlp": n,
                 "attributed": int(isatt.sum()), "ambiguous": int(isamb.sum()),
                 "rate_lower": round(isatt.sum() / n, 3), "rate_upper": round((isatt | isamb).sum() / n, 3),
                 "rate_floor_lower": round((isatt & big).sum() / n, 3), "rate_floor_upper": round(((isatt | isamb) & big).sum() / n, 3),
                 "median_limit_0.4-5_ppt": round(lim, 3)})
summary = {"cluster": cl, "census_tag": a.census_tag, "auto_tag": a.auto_tag, "group_unit": str(cen.group_unit.iloc[0]),
           "n_members_p05_G155": len(cen), "status": cen.status.value_counts().to_dict(),
           "final_class": cen.final_class.value_counts().to_dict(),
           "attributed_with_unresolved_neighbor": int(att.unresolved_neighbor.sum()),
           "by_G": rate, "floor_ppt": a.floor,
           "dr3_vs_tess": pd.crosstab(ok.dr3_flag, ok.final_class).to_dict(),
           "run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
if "dr4_flag" in ok:
    summary["dr4_vs_tess"] = pd.crosstab(ok.dr4_flag, ok.final_class).to_dict()
Path(f"results/{cl}_tess_census_summary{a.tag}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(tab.to_string())
print(pd.DataFrame(rate).to_string(index=False))
print(pd.crosstab(ok.dr3_flag, ok.final_class).to_string())
if "dr4_flag" in ok:
    print(pd.crosstab(ok.dr4_flag, ok.final_class).to_string())
print("attributed のうち近接の明るい星あり:", summary["attributed_with_unresolved_neighbor"])
