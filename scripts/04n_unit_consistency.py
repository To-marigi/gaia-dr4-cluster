"""手順4n（2026-12-06）: NGC 2287 で組の単位を変えた改訂の確認。連続したセクターの組でも 3 組ある星（両方の単位で判定できる星）で、
2 つの単位の判定が一致するかを見る。
使い方: python scripts/04n_unit_consistency.py NGC_2287
入力: results/<cl>_tess_census.csv / _tess_freqs.csv（連続の組）と results/<cl>_tess_census_bysector.csv / _tess_freqs_bysector.csv（セクター）
見るもの:
  - 星ごとの判定（再現した周波数があるか）の一致。
  - 周波数ごとの一致：片方で再現した安定な周波数が、もう片方でも再現しているか（照合の幅はセクター単位の 1.5/T と連続の組の 1.5/T の大きい方）。
出力: results/<cl>_unit_consistency.csv（星ごと）と .json（まとめ）
"""
import sys, json, datetime
from pathlib import Path
import pandas as pd

cl = sys.argv[1] if len(sys.argv) > 1 else "NGC_2287"
a = pd.read_csv(f"results/{cl}_tess_census.csv"); b = pd.read_csv(f"results/{cl}_tess_census_bysector.csv")
fa = pd.read_csv(f"results/{cl}_tess_freqs.csv"); fb = pd.read_csv(f"results/{cl}_tess_freqs_bysector.csv")
fa = fa[~fa.unstable_amp.astype(bool)]; fb = fb[~fb.unstable_amp.astype(bool)]
both = a[(a.status == "ok") & (a.n_groups >= 3)][["source_id", "Gmag", "n_robust", "match_tol_c/d"]].merge(
    b[["source_id", "n_robust", "match_tol_c/d"]], on="source_id", suffixes=("_consec", "_sector"))
rows = []
# iterrows は数値だけの行を float にして 19 桁の source_id を丸めるので、列ごとに取り出す
for sid, gm, nc, tc, ns, ts in zip(both.source_id.to_numpy(), both.Gmag, both.n_robust_consec, both["match_tol_c/d_consec"],
                                   both.n_robust_sector, both["match_tol_c/d_sector"]):
    r = pd.Series({"source_id": int(sid), "Gmag": gm, "n_robust_consec": nc, "n_robust_sector": ns})
    tol = max(tc, ts)
    A = fa[fa.source_id == int(sid)].freq.to_list(); B = fb[fb.source_id == int(sid)].freq.to_list()
    a_in_b = sum(any(abs(x - y) <= tol for y in B) for x in A)
    b_in_a = sum(any(abs(x - y) <= tol for y in A) for x in B)
    rows.append({"source_id": int(sid), "Gmag": r.Gmag, "n_consec": int(r.n_robust_consec), "n_sector": int(r.n_robust_sector),
                 "consec_found_in_sector": a_in_b, "sector_found_in_consec": b_in_a, "tol": round(tol, 4),
                 "verdict_consec": r.n_robust_consec > 0, "verdict_sector": r.n_robust_sector > 0})
d = pd.DataFrame(rows)
d.to_csv(f"results/{cl}_unit_consistency.csv", index=False)
ct = pd.crosstab(d.verdict_consec, d.verdict_sector)
s = {"script": "04n_unit_consistency.py", "run_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
     "n_stars_both": len(d),
     "verdict_both_yes": int((d.verdict_consec & d.verdict_sector).sum()), "verdict_both_no": int((~d.verdict_consec & ~d.verdict_sector).sum()),
     "verdict_consec_only": int((d.verdict_consec & ~d.verdict_sector).sum()), "verdict_sector_only": int((~d.verdict_consec & d.verdict_sector).sum()),
     "freqs_consec": int(d.n_consec.sum()), "freqs_consec_also_in_sector": int(d.consec_found_in_sector.sum()),
     "freqs_sector": int(d.n_sector.sum()), "freqs_sector_also_in_consec": int(d.sector_found_in_consec.sum())}
Path(f"results/{cl}_unit_consistency.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
print(json.dumps(s, indent=1))
print(d[(d.verdict_consec != d.verdict_sector) | (d.n_consec != d.consec_found_in_sector)].to_string(index=False))
