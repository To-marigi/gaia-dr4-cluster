"""手順7b（DR4 公開日、2026-12-03）: 台帳で帰属確認済みの星の、Gaia DR4 の時系列（epoch photometry）を ESA の DataLink から取る。
07_gaia_epoch_fit.py の --epoch-dir で読める形（time, flux, flux_error）に直して保存する。
使い方:
  python scripts/07b_fetch_dr4_epochs.py Collinder_463
入力: results/<cl>_tess_census_final.csv（帰属確認済みの星）、results/<cl>_members_p0.0_dr4vari.csv（02b、DR3→DR4 の ID 対応）
出力:
  data/gaia_epoch_dr4_raw/<dr3_source_id>.csv   … DataLink の CSV そのまま（取り直せるので gitignore）
  data/gaia_epoch_dr4/<dr3_source_id>.csv       … 全点（g_flux が有限なもの）
  data/gaia_epoch_dr4_strict/<dr3_source_id>.csv … transit_proc_flags に 4096 か 8192 のビットが立った点を除いたもの
  results/<cl>_dr4_epoch_fetch.json             … 取れた星・点の数
DR4 の時系列の列（2026-12-03 確認）: solution_id, source_id, transit_id, g_n_obs, g_obs_time, g_flux, g_flux_error, ...,
  transit_acq_flags, transit_proc_flags, phot_ccd_proc_flags, xp_ccd_info_flags。
  g_obs_time は DR3 の TimeG と同じ JD−2455197.5 とみられる（値の範囲 1701〜3653 日から。推測）。
  確かめ: DR3 の 07 で見えた 2 星は、DR4 の点を DR3 の期間（≤2735 日）に絞ると DR3 と同じ振幅になった（6.19/6.31、24.95/24.94 ppt）。
  transit_proc_flags の各ビットの意味はまだ文書で確かめていない。最初は 4096/8192 のビットを「印が付いた点」とみて
  strict 版で除いたが、43 星で見ると 8192 のビットは明るさで決まっていた（G≲11.4 は全点、G≳13 はほぼ 0 点に立つ）。
  品質の印ではなく観測の方式（窓の種類など）の違いとみられる（推測）ので、strict 版は使わない（作るだけ残している）。
"""
import sys, json, time, datetime
from pathlib import Path
import pandas as pd
import requests

cl = sys.argv[1] if len(sys.argv) > 1 else "Collinder_463"
URL = "https://gea.esac.esa.int/data-server/data"
RAW, ALL, STRICT = (Path(p) for p in ("data/gaia_epoch_dr4_raw", "data/gaia_epoch_dr4", "data/gaia_epoch_dr4_strict"))
for p in (RAW, ALL, STRICT):
    p.mkdir(parents=True, exist_ok=True)
fin = pd.read_csv(f"results/{cl}_tess_census_final.csv")
x = pd.read_csv(f"results/{cl}_members_p0.0_dr4vari.csv")[["dr3_source_id", "dr4_source_id"]]
tg = fin[fin.final_class == "attributed"][["source_id"]].merge(x, left_on="source_id", right_on="dr3_source_id", how="left")
rec = {"run_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"), "n_targets": len(tg), "stars": {}}
for _, r in tg.iterrows():
    s3 = int(r.source_id)
    if pd.isna(r.dr4_source_id):
        rec["stars"][s3] = {"status": "no_dr4_match"}; continue
    s4 = int(r.dr4_source_id)
    raw = RAW / f"{s3}.csv"
    if not raw.exists():
        ok = False
        for k in range(5):
            try:
                resp = requests.get(URL, params={"RETRIEVAL_TYPE": "EPOCH_PHOTOMETRY", "ID": f"Gaia DR4 {s4}",
                                                 "FORMAT": "CSV", "RELEASE": "Gaia DR4"}, timeout=180)
                if resp.status_code == 200 and resp.text.startswith("solution_id"):
                    raw.write_text(resp.text, encoding="utf-8"); ok = True; break
                print(s3, "応答", resp.status_code, resp.headers.get("content-type"), flush=True)
            except Exception as e:
                print(s3, "失敗", str(e)[:100], flush=True)
            time.sleep(10 * (k + 1))
        if not ok:
            rec["stars"][s3] = {"status": "fetch_failed", "dr4_source_id": s4}; continue
    d = pd.read_csv(raw)
    d = d[pd.to_numeric(d.g_flux, errors="coerce").notna() & pd.to_numeric(d.g_obs_time, errors="coerce").notna()]
    out = pd.DataFrame({"time": d.g_obs_time.astype(float), "flux": d.g_flux.astype(float),
                        "flux_error": d.g_flux_error.astype(float), "transit_proc_flags": d.transit_proc_flags})
    out.to_csv(ALL / f"{s3}.csv", index=False)
    strict = out[(out.transit_proc_flags.fillna(0).astype(int) & (4096 | 8192)) == 0]
    strict.to_csv(STRICT / f"{s3}.csv", index=False)
    rec["stars"][s3] = {"status": "ok", "dr4_source_id": s4, "n_all": len(out), "n_strict": len(strict)}
    print(s3, len(out), len(strict), flush=True)
st = [v["status"] for v in rec["stars"].values()]
rec["counts"] = {k: st.count(k) for k in set(st)}
Path(f"results/{cl}_dr4_epoch_fetch.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
print(rec["counts"])
