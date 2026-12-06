"""手順4m（2026-12-06）: 04f の「3 組以上で再現」が、偶然の一致でどれくらい出るかを見積もる。
NGC 2287 で組の単位をセクターに変えた（照合の幅 1.5/T が広がる）ときの確認として作った。どの単位・どの星団にも同じやり方で使う。
使い方:
  python scripts/04m_chance_matches.py NGC_2287 _bysector
  python scripts/04m_chance_matches.py NGC_2287            # 連続したセクターの組（既定の 04f）
  python scripts/04m_chance_matches.py Collinder_463       # 比べる基準
入力: results/<cl>_tess_census<tag>.csv（星ごとの組の一覧）と results/<cl>_tess_groups<tag>.csv（組ごとに検出した周波数）
方法:
  - 対象は組が 3 つ以上ある星（3 組以上の再現がそもそも起こりうる星）。
  - 本物：その星の組ごとの周波数で、04f と同じまとめ方（周波数で並べ、隣との差と先頭からの幅が 1.5/T 以内なら同じ塊、
    塊が 3 組以上にまたがれば「再現」）を数える。振幅のばらつき 4 倍以上（unstable）は数えない（04f の n_robust と同じ）。
  - 偶然：その星の組ごとの周波数の一覧を、同じ組（同じセクター）をもつ別の星から無作為に借りてきて、同じまとめ方で数える。
    組ごとに別の星から借りるので、組をまたいだ一致は偶然か、視野全体に共通の系統誤差だけになる。200 回、seed 463。
  - 0.45 c/d 以下（探す範囲の下端 0.4 c/d に張り付いた検出が多い）を除いた数も出す。下端は系統誤差が星をまたいで共通に出やすく、
    偶然の見積もりを押し上げる（推測）。
出力: results/<cl>_chance_matches<tag>.json
"""
import sys, json, datetime
from pathlib import Path
import numpy as np
import pandas as pd

cl = sys.argv[1]
tag = sys.argv[2] if len(sys.argv) > 2 else ""
NIT, MIN_GROUPS, FLO = 200, 3, 0.45
cen = pd.read_csv(f"results/{cl}_tess_census{tag}.csv")
gro = pd.read_csv(f"results/{cl}_tess_groups{tag}.csv", dtype={"group": str})  # セクター単位だと "6" が数値として読まれるので文字列に固定
cen = cen[(cen.status == "ok") & (cen.n_groups >= MIN_GROUPS)].copy()
unit = cen.group_unit.iloc[0] if "group_unit" in cen else "consecutive"

# 星 × 組 → [(freq, amp, T)]
lists = {}
for (sid, g), d in gro.groupby(["source_id", "group"]):
    lists[(sid, g)] = list(zip(d.freq, d.amp_ppt, d.T_days))
star_groups = {int(r.source_id): str(r.groups).split(";") for _, r in cen.iterrows()}
donors = {}
for sid, gs in star_groups.items():
    for g in gs:
        donors.setdefault(g, []).append(sid)
Tg = gro.groupby(["source_id", "group"]).T_days.first().to_dict()


def count(entries, flo=0.0):
    """entries: [(group, freq, amp, T)]。04f と同じまとめ方で、安定した再現の数を返す。"""
    if not entries:
        return 0
    Ts = [e[3] for e in entries]
    tol = 1.5 / float(np.median(Ts))
    fl = sorted(entries, key=lambda e: e[1])
    cl_, cur = [], []
    for e in fl:
        if cur and (e[1] - cur[-1][1] > tol or e[1] - cur[0][1] > tol):
            cl_.append(cur); cur = []
        cur.append(e)
    if cur:
        cl_.append(cur)
    n = 0
    for c in cl_:
        if len({e[0] for e in c}) >= MIN_GROUPS and np.mean([e[1] for e in c]) > flo:
            amps = [e[2] for e in c]
            if max(amps) / max(min(amps), 1e-6) <= 4:
                n += 1
    return n


def star_T(sid, g):
    return Tg.get((sid, g))


rng = np.random.default_rng(463)
real, real_hi = {}, {}
for sid, gs in star_groups.items():
    ent = [(g, f, a, T) for g in gs for (f, a, T) in lists.get((sid, g), [])]
    real[sid], real_hi[sid] = count(ent), count(ent, FLO)
null_tot, null_tot_hi, null_frac = [], [], []
for _ in range(NIT):
    tot = tot_hi = nstar = 0
    for sid, gs in star_groups.items():
        ent = []
        for g in gs:
            pool = [d for d in donors[g] if d != sid]
            if not pool:  # その組をもつ星がほかにいない（空として扱う）
                continue
            dn = int(rng.choice(pool))
            for (f, a, T) in lists.get((dn, g), []):
                ent.append((g, f, a, T))
        c, ch = count(ent), count(ent, FLO)
        tot += c; tot_hi += ch; nstar += c > 0
    null_tot.append(tot); null_tot_hi.append(tot_hi); null_frac.append(nstar / len(star_groups))
n = len(star_groups)
out = {"script": "04m_chance_matches.py", "run_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
       "cluster": cl, "tag": tag, "group_unit": unit, "n_stars_with_ge3_groups": n, "n_iter": NIT, "seed": 463,
       "real_robust_freqs": int(sum(real.values())), "real_stars_with_robust": int(sum(v > 0 for v in real.values())),
       "null_robust_freqs_mean": round(float(np.mean(null_tot)), 2), "null_robust_freqs_p95": float(np.percentile(null_tot, 95)),
       "null_stars_with_robust_frac_mean": round(float(np.mean(null_frac)), 4),
       "chance_share_of_real": round(float(np.mean(null_tot)) / max(sum(real.values()), 1), 3),
       "above_0.45": {"real_robust_freqs": int(sum(real_hi.values())), "real_stars_with_robust": int(sum(v > 0 for v in real_hi.values())),
                      "null_robust_freqs_mean": round(float(np.mean(null_tot_hi)), 2),
                      "null_robust_freqs_p95": float(np.percentile(null_tot_hi, 95)),
                      "chance_share_of_real": round(float(np.mean(null_tot_hi)) / max(sum(real_hi.values()), 1), 3)}}
dst = Path(f"results/{cl}_chance_matches{tag}.json")
dst.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=1, ensure_ascii=False))
