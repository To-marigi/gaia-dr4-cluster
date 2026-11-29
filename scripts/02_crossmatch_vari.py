"""手順2の下準備: 所属星をGaia DR3の変光星テーブルと照合する。
使い方: python scripts/02_crossmatch_vari.py data/NGC_6811_members_p0.5.csv
出力: 全所属星について phot_variable_flag、変光分類（あれば）を付けた表と、同名の .meta.json。
「変光なし」も含めた全件表にしておくのが、完全性の主張の土台になる。

確認済み（2026-11-28）:
  ESA Gaia Archive は DR4 準備で一時停止中（"temporarily unavailable due to preparations for DR4"）。
  ARI Heidelberg の TAP ミラーに gaiadr3.gaia_source / vari_classifier_result / vari_summary があり、
  使う列もすべて存在する。ESA → ARI の順に試し、使ったサーバーを meta に残す。
"""
import sys, json, datetime
from pathlib import Path
import numpy as np
import pyvo
from astropy.table import Table

SERVICES = [
    ("ESA", "https://gea.esac.esa.int/tap-server/tap"),
    ("ARI-Heidelberg", "https://gaia.ari.uni-heidelberg.de/tap"),
]

QUERY = """
SELECT m.source_id, g.phot_g_mean_mag, g.bp_rp, g.phot_variable_flag,
       c.best_class_name, c.best_class_score,
       s.num_selected_g_fov
FROM tap_upload.members AS m
JOIN gaiadr3.gaia_source AS g ON g.source_id = m.source_id
LEFT JOIN gaiadr3.vari_classifier_result AS c ON c.source_id = m.source_id
LEFT JOIN gaiadr3.vari_summary AS s ON s.source_id = m.source_id
"""

path = Path(sys.argv[1])
meta_in = json.loads(Path(str(path).replace(".csv", ".meta.json")).read_text(encoding="utf-8"))
members = Table.read(path, format="csv")
up = Table({"source_id": np.asarray(members[meta_in["source_col"]], dtype="int64")})

res, used = None, None
for name, url in SERVICES:
    try:
        res = pyvo.dal.TAPService(url).run_sync(QUERY, uploads={"members": up}).to_table()
        used = (name, url)
        break
    except Exception as e:
        print(f"[warn] {name} 失敗: {str(e)[:200]}", file=sys.stderr)
if res is None:
    sys.exit("全TAPサービスで失敗しました。")

ids_in = set(int(x) for x in up["source_id"])
ids_out = [int(x) for x in res["source_id"]]
if len(ids_out) != len(set(ids_out)):
    sys.exit("結果に source_id の重複があります（JOIN先が1対多）。")
missing = sorted(ids_in - set(ids_out))

out = Path("results") / (path.stem + "_dr3vari.csv")
out.parent.mkdir(exist_ok=True)
res.write(out, format="csv", overwrite=True)

flag = [str(x) for x in res["phot_variable_flag"]]
n_var = flag.count("VARIABLE")
# LEFT JOIN で該当なしの行は、サーバーによって NULL(masked) か空文字で返る（ARI は空文字）。両方を「なし」と扱う
cls_mask = np.ma.getmaskarray(res["best_class_name"])
cls_vals = ["" if m else str(x).strip() for x, m in zip(res["best_class_name"], cls_mask)]
classes = {}
for x in cls_vals:
    if x:
        classes[x] = classes.get(x, 0) + 1
n_cls = sum(classes.values())
n_var_without_cls = sum(1 for f, c in zip(flag, cls_vals) if f == "VARIABLE" and not c)

meta = {"input": str(path).replace("\\", "/"), "members_meta": meta_in,
        "tap_service": used[0], "tap_url": used[1], "query": QUERY.strip(),
        "n_uploaded": len(ids_in), "n_matched_gaia_source": len(ids_out),
        "missing_source_ids": missing,
        "n_phot_variable_flag_VARIABLE": n_var,
        "n_with_classifier_result": n_cls, "classifier_classes": classes,
        "n_VARIABLE_without_classifier_result": n_var_without_cls,
        "fetched_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
Path(str(out).replace(".csv", ".meta.json")).write_text(
    json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"所属星 {len(ids_in)} / 照合 {len(ids_out)} / 未照合 {len(missing)} / "
      f"DR3変光フラグ {n_var} / 分類あり {n_cls} {classes} → {out}  [{used[0]}]")
