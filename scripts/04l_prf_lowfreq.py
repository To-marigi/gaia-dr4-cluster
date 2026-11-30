"""手順4l: 0.5 c/d 未満の信号の帰属を、04j と同じ像の当てはめで調べる（1 星ずつ、センサスの枠外）。
04j は 3 日幅の移動中央値を引き、雑音を ±0.3〜0.5 c/d ずらした周波数で見積もるので、0.5 c/d 未満では使えない。
ここでは 04j の process_star をそのまま使い、
  - 移動中央値の幅を 10 日にする（04k で、10 日でも 30 日でも信号が残ることを確かめた幅）
  - 雑音を見積もる周波数を、信号の周波数とその倍音（±0.04 c/d）と 0.1 c/d 未満（装置的な変動）を避けて、絶対値で指定する
だけ変える。判定の基準（確率 ≥0.95、Δχ²_signal ≥25、換算 χ² ≤3、0.6 画素）は 04j と同じ。
台帳（04i の最終分類）は書き換えない。結果は別ファイルに残す。
使い方:
  python scripts/04l_prf_lowfreq.py Collinder_463 534269879805569280 0.2299 0.4650
出力: results/<cl>_prf_lowfreq_<source_id>.csv（候補の星ごとの χ² と確率）と .json（判定）
"""
import sys, json, datetime, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("prf", Path(__file__).with_name("04j_prf_localize.py"))
prf = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(prf)

cl, sid, freqs = sys.argv[1], int(sys.argv[2]), [float(x) for x in sys.argv[3:]]
NOISE_FREQS = [0.33, 0.37, 0.55, 0.59, 0.63, 0.68]
avoid = [f * k for f in freqs for k in (1, 2)]
assert all(min(abs(n - a) for a in avoid) > 0.04 for n in NOISE_FREQS), "雑音用の周波数が信号か倍音に近い"
prf.HP_DAYS = 10.0
results = {}
for f in freqs:
    prf.OFFS = tuple(n - f for n in NOISE_FREQS)   # process_star は f + OFFS で雑音を見るので、絶対値になるよう引いておく
    d = prf.process_star(sid, [f])
    if d["status"] != "ok":
        results[f] = {"status": d["status"], "error": d.get("error")}
        continue
    v, c, p = prf.freq_verdict(d["rows"], sid)
    best = max(d["rows"], key=lambda r: r["prob"])
    results[f] = {"status": "ok", "verdict": v, "best_candidate": c, "best_prob": p,
                  "best_sep_px": best["cand_sep_px"], "best_G": best["cand_G"],
                  "dchi2_signal": best["dchi2_signal"], "chi2_scale": best["chi2_scale"],
                  "target_prob": next((r["prob"] for r in d["rows"] if r["is_target"]), None),
                  "sectors": d["sectors"]}
    pd.DataFrame(d["rows"]).to_csv(f"results/{cl}_prf_lowfreq_{sid}_f{f:.4f}.csv", index=False)
    print(f, json.dumps(results[f], ensure_ascii=False))
meta = {"script": "04l_prf_lowfreq.py", "run_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "source_id": sid, "hp_days": prf.HP_DAYS, "noise_freqs": NOISE_FREQS, "sectors_tried": prf.SECTORS,
        "results": {f"{k:.4f}": v for k, v in results.items()}}
Path(f"results/{cl}_prf_lowfreq_{sid}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
