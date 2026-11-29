"""手順4k: ハイパスの幅を変えて、低い周波数の信号を確かめ直す（1 星ずつ）。
04f は 3 日幅の移動中央値のハイパスなので、0.5 c/d 付近より低い信号は弱められる。ここでは同じ 04f の処理を
ハイパスの幅だけ変えて（3 日、10 日、30 日＝1 軌道より長いので実質なし）回し、探す周波数の下限も 0.05 c/d に下げる（上限は 10 c/d）。
使い方:
  python scripts/04k_weak_highpass.py Collinder_463 534451647121364608 [<source_id> ...]
出力:
  results/<cl>_weak_highpass.csv（星 × ハイパスの幅ごとの再現した周波数）と .meta.json
注意: ハイパスが弱いほど、TESS の装置的な長周期の変動（軌道周期 約 13.7 日、散乱光）も残る。
      0.073 c/d（1/13.7 d）付近とその倍数は装置由来の疑いとして印を付ける。
"""
import sys, json, datetime, importlib.util
from pathlib import Path
import pandas as pd

_spec = importlib.util.spec_from_file_location("census", Path(__file__).with_name("04f_tess_census.py"))
census = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(census)

cl, ids = sys.argv[1], [int(x) for x in sys.argv[2:]]
mem = pd.read_csv(f"data/{cl}_members_p0.0.csv")
mem = mem[mem.GaiaDR3.isin(ids)]
SETTINGS = [("hp3d", 3.0), ("hp10d", 10.0), ("hp30d", 30.0)]  # 30 日は 1 軌道（約 13 日）より長いので、実質ハイパスなし
census.FMIN = 0.05
census.FMAX_CAP = 10.0  # 低い周波数を見るのが目的なので上限を下げて速くする（04f は最大 100 c/d）
out = []
for _, row in mem.iterrows():
    for name, hp in SETTINGS:
        census.HP_DAYS = hp
        rec, robust = census.process_star(row)
        print(int(row.GaiaDR3), name, rec.get("status"), rec.get("top_freqs"), flush=True)
        if rec.get("status") != "ok":
            out.append({"source_id": int(row.GaiaDR3), "highpass": name, "status": rec.get("status")})
            continue
        for d in robust:
            f = d["freq"]
            k = round(f / 0.0730)
            out.append({"source_id": d["source_id"], "highpass": name, "status": "ok", "freq": f,
                        "period_d": round(1 / f, 4), "amp_ppt_median": d["amp_ppt_median"],
                        "groups": f"{d['n_groups']}/{d['n_eligible']}", "unstable_amp": d["unstable_amp"],
                        "near_orbit_harmonic": bool(k >= 1 and abs(f - k * 0.0730) < 0.01 and f < 0.4)})
res = pd.DataFrame(out)
dst = Path(f"results/{cl}_weak_highpass.csv")
res.to_csv(dst, index=False)
meta = {"script": "04k_weak_highpass.py", "run_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "ids": ids, "settings": dict(SETTINGS), "fmin_c/d": census.FMIN, "fmax_c/d": census.FMAX_CAP, "data": "TESS QLP sap_flux, quality==0"}
Path(str(dst).replace(".csv", ".meta.json")).write_text(json.dumps(meta, indent=1), encoding="utf-8")
pd.set_option("display.width", 200)
print(res[(res.status != "ok") | (res.amp_ppt_median >= 0.5)].to_string(index=False))
