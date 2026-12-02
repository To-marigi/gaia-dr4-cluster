"""手順2c（DR4 公開日、2026-12-02）: DR4 の変光の判定（02b の出力）を、TESS の台帳（04i の最終分類）と DR3 の判定に並べる。
使い方:
  python scripts/02c_dr4_vs_ledger.py Collinder_463
入力:
  results/<cl>_members_p0.0_dr4vari.csv（02b）、results/<cl>_members_p0.0_dr3vari.csv（02）、
  results/<cl>_tess_census_final.csv（04i）、results/<cl>_vsx_shortlist.csv（05d）
出力:
  results/<cl>_dr4_vs_ledger.csv（台帳の 246 星 + DR3/DR4 の判定）と _summary.json
見るところ:
  - DR3 で判定なし（NOT_AVAILABLE）だった星が DR4 で VARIABLE になったか。特に TESS で帰属確認済みの 38 星。
  - 台帳で帰属未定の 14 星、混入と判定した 20 星を DR4 がどう見たか（Gaia の像は TESS より約 100 倍細かいので、
    TESS で混入だった星を DR4 が VARIABLE とするなら、本星にも別の変光がある可能性がある、推測）。
  - TESS で検出なしの 80 星のうち DR4 が VARIABLE とした星（TESS のハイパスで見ていない長い周期などの見逃し候補）。
注意: DR4 の VARIABLE は「Gaia が変光と判定した」で、NOT_AVAILABLE は「判定していない」。非変光の証明ではない。
2026-12-03 追記: DR4 の phot_variable_flag は VARIABLE / NON_VARIABLE / POSSIBLE の 3 値だった（DR3 は VARIABLE か
  NOT_AVAILABLE）。NON_VARIABLE を「Gaia の検出限界では変光なし」と読むのは文書未確認の推測。集計は 3 値とも数える。
"""
import sys, json, datetime
from pathlib import Path
import pandas as pd

cl = sys.argv[1] if len(sys.argv) > 1 else "Collinder_463"
d4 = pd.read_csv(f"results/{cl}_members_p0.0_dr4vari.csv")
d3 = pd.read_csv(f"results/{cl}_members_p0.0_dr3vari.csv")
fin = pd.read_csv(f"results/{cl}_tess_census_final.csv")
vsx = pd.read_csv(f"results/{cl}_vsx_shortlist.csv")[["source_id", "tier"]]

cls_cols = [c for c in d4.columns if c.startswith("best_class_") or c.startswith("best_prob_")]
d4 = d4.rename(columns={"phot_variable_flag": "dr4_flag", "phot_variable_best_class": "dr4_best_class",
                        "phot_variable_score": "dr4_score", "phot_g_mean_mag": "dr4_G"})
keep4 = ["dr3_source_id", "dr4_source_id", "xmatch_dist_arcsec", "xmatch_probable", "xmatch_n_candidates",
         "dr4_G", "dr4_flag", "dr4_best_class", "dr4_score", "num_selected_g_fov"] + cls_cols
t = fin[["source_id", "Prob", "Gmag", "BP_RP", "final_class", "top_freqs", "max_amp_ppt", "dr3_flag", "dr3_class"]].copy()
t = t.merge(d4[[c for c in keep4 if c in d4.columns]], left_on="source_id", right_on="dr3_source_id", how="left")
t = t.merge(vsx, on="source_id", how="left")
for c in ("dr3_flag", "dr4_flag"):
    t[c] = t[c].fillna("NO_MATCH" if c == "dr4_flag" else "").astype(str).str.strip()
t["dr4_flag"] = t["dr4_flag"].replace({"nan": "NO_MATCH", "": "NOT_AVAILABLE"})
t["dr4_variable"] = t.dr4_flag == "VARIABLE"
t["dr3_variable"] = t.dr3_flag == "VARIABLE"
t = t.drop(columns=["dr3_source_id"])
dst = Path(f"results/{cl}_dr4_vs_ledger.csv")
t.to_csv(dst, index=False)


def cnt(mask):
    sub = t[mask]
    out = {"n": int(len(sub))}
    for k in ("VARIABLE", "POSSIBLE", "NON_VARIABLE", "NOT_AVAILABLE", "NO_MATCH"):
        out[f"dr4_{k}"] = int((sub.dr4_flag == k).sum())
    return out


att = t.final_class == "attributed"
summary = {
    "script": "02c_dr4_vs_ledger.py", "run_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
    "n_ledger": int(len(t)),
    "dr3_vs_dr4": {"DR3_VAR->DR4_VAR": int((t.dr3_variable & t.dr4_variable).sum()),
                   "DR3_VAR->DR4_not": int((t.dr3_variable & ~t.dr4_variable).sum()),
                   "DR3_NA->DR4_VAR": int((~t.dr3_variable & t.dr4_variable).sum()),
                   "DR3_NA->DR4_not": int((~t.dr3_variable & ~t.dr4_variable).sum())},
    "by_final_class": {k: cnt(t.final_class == k) for k in sorted(t.final_class.unique())},
    "attributed_dr3_NA_38": cnt(att & ~t.dr3_variable),
    "attributed_dr3_VAR_5": cnt(att & t.dr3_variable),
    "vsx_tiers": {k: cnt(t.tier == k) for k in ("A", "B", "C")},
    "dr4_best_class_counts": t[t.dr4_variable].dr4_best_class.fillna("").astype(str).str.strip().value_counts().to_dict(),
    "dr4_flag_counts_ledger": t.dr4_flag.value_counts().to_dict(),
    "dr4_flag_x_class": pd.crosstab(t.final_class, t.dr4_flag).to_dict(orient="index"),
}
# 05d の VSX 候補表の in_dr4 列を DR4 の判定で埋める（星は外さず、報告するかどうかはユーザーが決める）
vp = Path(f"results/{cl}_vsx_shortlist.csv")
vfull = pd.read_csv(vp)
vfull["in_dr4"] = vfull.source_id.map(t.set_index("source_id").dr4_flag).fillna("NO_MATCH")
vfull.to_csv(vp, index=False)
Path(str(dst).replace(".csv", "_summary.json")).write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, indent=1, ensure_ascii=False))
