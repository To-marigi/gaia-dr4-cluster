"""手順2b（DR4 用の下準備、2026-11-29 作成。DR4 公開前なので実データでは未確認）:
所属星（DR3 の source_id）を Gaia DR4 の変光の表と照合する。

DR4 について、公開前の時点でわかっていないこと（どれも推測。公開日に --probe で確かめてから本番を回す）:
  - スキーマ名（gaiadr4 か gaia_dr4 か）と、変光の表の名前・列名（DR3 の vari_summary / vari_classifier_result に当たるもの）。
  - source_id が DR3 から変わるかどうか。DR3 では DR2 との対応に dr2_neighbourhood という表があった。
    DR4 にも dr3_neighbourhood のような表があればそれを使い、なければ位置（DR3 の位置を DR4 の元期へ固有運動で動かす）で照合する。
  - ESA のアーカイブと ARI Heidelberg のミラーのどちらに先に載るか。

使い方:
  1) 公開日にまず表と列の一覧を取る（何も照合しない）:
       python scripts/02b_dr4_crossmatch.py --probe
     → results/dr4_probe.json（見つかったスキーマ、表、列）。これを見て下の設定を直す。
  2) 照合:
       python scripts/02b_dr4_crossmatch.py data/Collinder_463_members_p0.0.csv
     オプション: --schema gaiadr4 --xmatch-table dr3_neighbourhood --vari-summary vari_summary
                 --vari-class vari_classifier_result --class-col best_class_name --service ESA|ARI
出力:
  results/<入力名>_dr4vari.csv と .meta.json。DR3 の結果（_dr3vari.csv）と並べた列を持つ。
  DR3 で NOT_AVAILABLE だった星、TESS で帰属を確かめた 38 星、帰属未定の 14 星を DR4 がどう扱うかは、
  この出力を 04i の台帳とつないで見る（次の段階で作る）。
"""
import sys, json, argparse, datetime
from pathlib import Path
import numpy as np
import pyvo
from astropy.table import Table

SERVICES = {"ESA": "https://gea.esac.esa.int/tap-server/tap", "ARI": "https://gaia.ari.uni-heidelberg.de/tap"}

ap = argparse.ArgumentParser()
ap.add_argument("members", nargs="?")
ap.add_argument("--probe", action="store_true")
ap.add_argument("--service", choices=list(SERVICES), default=None, help="省略時は ESA → ARI の順に試す")
ap.add_argument("--schema", default="gaiadr4")
ap.add_argument("--xmatch-table", default="dr3_neighbourhood", help="DR3→DR4 の対応表。'none' なら位置で照合")
ap.add_argument("--xmatch-dr3-col", default="dr3_source_id")
ap.add_argument("--xmatch-dr4-col", default="dr4_source_id")
ap.add_argument("--vari-summary", default="vari_summary")
ap.add_argument("--vari-class", default="vari_classifier_result")
ap.add_argument("--class-col", default="best_class_name")
ap.add_argument("--radius-arcsec", type=float, default=1.0, help="位置で照合するときの半径")
args = ap.parse_args()


def services():
    names = [args.service] if args.service else ["ESA", "ARI"]
    for n in names:
        yield n, SERVICES[n]


def run(q, uploads=None):
    last = None
    for name, url in services():
        try:
            return pyvo.dal.TAPService(url).run_sync(q, uploads=uploads).to_table(), (name, url)
        except Exception as e:
            last = e
            print(f"[warn] {name} 失敗: {str(e)[:200]}", file=sys.stderr)
    sys.exit(f"全 TAP サービスで失敗: {last}")


if args.probe:
    out = {"probed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "services": {}}
    for name, url in services():
        rec = {}
        try:
            svc = pyvo.dal.TAPService(url)
            t = svc.run_sync("SELECT schema_name, table_name FROM tap_schema.tables "
                             "WHERE schema_name LIKE '%dr4%' OR table_name LIKE '%dr4%'").to_table()
            rec["tables"] = sorted(str(x) for x in t["table_name"])
            for tn in rec["tables"]:
                short = tn.split(".")[-1]
                if short in ("gaia_source",) or "vari" in short or "neighbourhood" in short:
                    c = svc.run_sync(f"SELECT column_name FROM tap_schema.columns WHERE table_name='{tn}'").to_table()
                    rec.setdefault("columns", {})[tn] = [str(x) for x in c["column_name"]]
        except Exception as e:
            rec["error"] = str(e)[:300]
        out["services"][name] = rec
        print(name, "tables:", len(rec.get("tables", [])), rec.get("error", ""))
    Path("results/dr4_probe.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    sys.exit(0)

if not args.members:
    sys.exit("所属星の CSV を指定してください（または --probe）")
path = Path(args.members)
meta_in = json.loads(Path(str(path).replace(".csv", ".meta.json")).read_text(encoding="utf-8"))
members = Table.read(path, format="csv")
S = args.schema
up = Table({"source_id": np.asarray(members[meta_in["source_col"]], dtype="int64")})

if args.xmatch_table.lower() != "none":
    # 対応表で DR3 → DR4。1 対多になりうるので、角距離などがあれば後で一番近いものを選ぶ
    q_x = f"""SELECT m.source_id AS dr3_source_id, x.{args.xmatch_dr4_col} AS dr4_source_id, x.*
FROM tap_upload.members AS m JOIN {S}.{args.xmatch_table} AS x ON x.{args.xmatch_dr3_col} = m.source_id"""
else:
    # 位置で照合: DR3 の位置を固有運動で DR4 の元期へ動かしてから円で探す（DR4 の元期は ref_epoch 列から取る）
    q_x = f"""SELECT m.source_id AS dr3_source_id, g4.source_id AS dr4_source_id,
  DISTANCE(POINT('ICRS', g4.ra, g4.dec),
           POINT('ICRS', g3.ra + (g4.ref_epoch - g3.ref_epoch) * g3.pmra / 3.6e6 / COS(RADIANS(g3.dec)),
                         g3.dec + (g4.ref_epoch - g3.ref_epoch) * g3.pmdec / 3.6e6)) * 3600 AS sep_arcsec
FROM tap_upload.members AS m
JOIN gaiadr3.gaia_source AS g3 ON g3.source_id = m.source_id
JOIN {S}.gaia_source AS g4 ON 1 = CONTAINS(POINT('ICRS', g4.ra, g4.dec), CIRCLE('ICRS', g3.ra, g3.dec, {args.radius_arcsec / 3600 * 3}))"""
xm, used = run(q_x, {"members": up})
# 一番近い（または最初の）対応を 1 つだけ残す
key = "sep_arcsec" if "sep_arcsec" in xm.colnames else ("angular_distance" if "angular_distance" in xm.colnames else None)
best = {}
for r in xm:
    k = int(r["dr3_source_id"]); v = float(r[key]) if key else 0.0
    if key == "sep_arcsec" and v > args.radius_arcsec:
        continue
    if k not in best or v < best[k][1]:
        best[k] = (int(r["dr4_source_id"]), v)
pairs = Table({"dr3_source_id": np.array(list(best), "int64"), "dr4_source_id": np.array([b[0] for b in best.values()], "int64")})

q_v = f"""SELECT p.dr3_source_id, p.dr4_source_id, g.phot_g_mean_mag, g.phot_variable_flag,
       c.{args.class_col} AS dr4_class, s.*
FROM tap_upload.pairs AS p
JOIN {S}.gaia_source AS g ON g.source_id = p.dr4_source_id
LEFT JOIN {S}.{args.vari_class} AS c ON c.source_id = p.dr4_source_id
LEFT JOIN {S}.{args.vari_summary} AS s ON s.source_id = p.dr4_source_id"""
res, used2 = run(q_v, {"pairs": pairs})

out = Path("results") / (path.stem + "_dr4vari.csv")
res.write(out, format="csv", overwrite=True)
flag = [str(x) for x in res["phot_variable_flag"]]
meta = {"input": str(path).replace("\\", "/"), "schema": S, "tap_service": used2[0],
        "xmatch": args.xmatch_table, "query_xmatch": q_x.strip(), "query_vari": q_v.strip(),
        "n_uploaded": len(up), "n_paired": len(pairs), "n_unpaired": len(up) - len(pairs),
        "n_phot_variable_flag_VARIABLE": flag.count("VARIABLE"),
        "fetched_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
Path(str(out).replace(".csv", ".meta.json")).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: meta[k] for k in ("n_uploaded", "n_paired", "n_unpaired", "n_phot_variable_flag_VARIABLE", "tap_service")}, ensure_ascii=False))
