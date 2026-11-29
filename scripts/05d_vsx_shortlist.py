"""手順5d: VSX に報告する星の候補を、05c の 38 星（帰属確認済み・既存カタログに変光星として未掲載）から選ぶ。
報告そのものはユーザーが自分で行う。DR4 公開後に、DR4 の変光星表に載った星はこの表から外す（列 in_dr4 を足す）。

使い方:
  python scripts/05d_vsx_shortlist.py Collinder_463
出力:
  results/<cl>_vsx_shortlist.csv（全 38 星に tier を付けたもの）と .meta.json

段の分け方（この企画で決めた目安。VSX 側の基準ではない）:
  A: 最大振幅 ≥2 ppt（地上の小口径でも確かめうる大きさ、推測）、かつ最大振幅の周波数が 5 組以上で再現
  B: 最大振幅 1〜2 ppt、かつ最大振幅の周波数が全組で再現（n/m の n==m）か 5 組以上
  C: それ以外（振幅が小さい、再現が 3〜4 組だけ）。TESS でしか見えない大きさなので、報告は見送る
  hold: 最大振幅の周波数が 0.5 c/d 未満（3 日ハイパスの境目。弱いハイパスでの確認が済むまで保留）
        results/<cl>_weak_highpass.csv（04k）があれば使う。04k のすべてのハイパス幅で同じ周波数（±0.005 c/d）が
        5 組以上で再現していれば保留を外して A/B で判定し、そうでなければ C（確認できず）にする。
型の目安（推測。報告するときは自分で光度曲線を見て決める）:
  すべての採用周波数が 5 c/d 未満 → GDOR 候補、5 c/d 以上の周波数だけ → DSCT 候補、両方 → DSCT+GDOR（hybrid）候補
"""
import sys, re, json, datetime
from pathlib import Path
import pandas as pd

cl = sys.argv[1] if len(sys.argv) > 1 else "Collinder_463"
src = Path(f"results/{cl}_new_variable_candidates.csv")
d = pd.read_csv(src)
pat = re.compile(r"([\d.]+)\(([\d.]+)ppt,(\d+)/(\d+)\)")


wk_path = Path(f"results/{cl}_weak_highpass.csv")
wk = pd.read_csv(wk_path) if wk_path.exists() else None


def weak_ok(sid, f0):
    if wk is None or sid not in set(wk.source_id):
        return None
    w = wk[(wk.source_id == sid) & (wk.status == "ok")]
    hits = w[(abs(w.freq - f0) < 0.005) & (w.groups.str.split("/").str[0].astype(int) >= 5)]
    return set(hits.highpass) == set(wk[wk.source_id == sid].highpass)


def classify(row):
    fs = [(float(f), float(a), int(n), int(m)) for f, a, n, m in pat.findall(row.top_freqs)]
    top = max(fs, key=lambda x: x[1])
    lo = any(f < 5 for f, *_ in fs)
    hi = any(f >= 5 for f, *_ in fs)
    typ = "DSCT+GDOR候補" if lo and hi else ("GDOR候補" if lo else "DSCT候補")
    f0, a0, n0, m0 = top
    ok = weak_ok(int(row.source_id), f0) if f0 < 0.5 else True
    if ok is None:
        tier = "hold"
    elif not ok:
        tier = "C"
    elif a0 >= 2 and n0 >= 5:
        tier = "A"
    elif a0 >= 1 and (n0 >= 5 or n0 == m0):
        tier = "B"
    else:
        tier = "C"
    return pd.Series({"top_freq": f0, "top_amp_ppt": a0, "top_groups": f"{n0}/{m0}",
                      "period_d": round(1 / f0, 5), "type_guess": typ, "tier": tier})


out = pd.concat([d, d.apply(classify, axis=1)], axis=1)
order = {"A": 0, "B": 1, "hold": 2, "C": 3}
out = out.sort_values(["tier", "top_amp_ppt"], key=lambda s: s.map(order) if s.name == "tier" else -s)
out["in_dr4"] = ""  # DR4 公開後に埋める
dst = Path(f"results/{cl}_vsx_shortlist.csv")
out.to_csv(dst, index=False)
meta = {"script": "05d_vsx_shortlist.py", "run_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "source": str(src), "weak_highpass": str(wk_path) if wk is not None else None, "n_in": len(d), "tiers": out.tier.value_counts().to_dict()}
Path(str(dst).replace(".csv", ".meta.json")).write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(meta, ensure_ascii=False))
print(out[out.tier.isin(["A", "B", "hold"])][["source_id", "Gmag", "BP_RP", "Prob", "top_freq", "top_amp_ppt",
                                               "top_groups", "type_guess", "tier"]].to_string(index=False))
