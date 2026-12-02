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
ap.add_argument("--service", choices=list(SERVICES), default=None, help="省略時は ESA → ARI の順に試す（公開日は ESA が 429 で ARI を使った）")
ap.add_argument("--schema", default="gaiadr4")
ap.add_argument("--xmatch-table", default="dr3_neighbourhood", help="DR3→DR4 の対応表。'none' なら位置で照合")
ap.add_argument("--xmatch-dr3-col", default="dr3_source_id")
ap.add_argument("--xmatch-dr4-col", default="source_id")  # DR4 の実際の列名（2026-12-02 確認）
ap.add_argument("--vari-summary", default="vari_summary")
ap.add_argument("--vari-class", default="vari_classifier_result")
ap.add_argument("--class-col", default="classifier_best_class_name")
ap.add_argument("--radius-arcsec", type=float, default=1.0, help="位置で照合するときの半径")
args = ap.parse_args()


def services():
    names = [args.service] if args.service else ["ESA", "ARI"]
    for n in names:
        yield n, SERVICES[n]


def run(q, uploads=None, tries=4):
    """公開直後は混む（ESA は 429、ARI は「busy」や切断）ので、サーバーごとに数回やり直す。"""
    import time
    last = None
    for name, url in services():
        for k in range(tries):
            try:
                return pyvo.dal.TAPService(url).run_sync(q, uploads=uploads, timeout=300).to_table(), (name, url)
            except Exception as e:
                last = e
                print(f"[warn] {name} 失敗（{k + 1}/{tries}）: {str(e)[:160]}", file=sys.stderr)
                time.sleep(15 * (k + 1))
    sys.exit(f"全 TAP サービスで失敗: {last}")


def run_in(template, ids, chunk=150, tries=4):
    """アップロード付きの問い合わせは公開日の ARI で 502 になったので、ID を IN 句で少しずつ渡す。"""
    from astropy.table import vstack
    parts, used = [], None
    ids = [int(x) for x in ids]
    import hashlib
    cdir = Path("data/_dr4_query_cache"); cdir.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(ids), chunk):
        q = template.format(ids=",".join(map(str, ids[i:i + chunk])))
        cp = cdir / (hashlib.sha1(q.encode()).hexdigest()[:16] + ".ecsv")   # 途中で止まっても、済んだ塊は取り直さない
        if cp.exists():
            t, used = Table.read(cp, format="ascii.ecsv"), ("cache", str(cp))
        else:
            t, used = run(q, tries=tries)
            t.meta = {}
            t.write(cp, format="ascii.ecsv", overwrite=True)
        if len(t):
            parts.append(t)
        print(f"  {min(i + chunk, len(ids))}/{len(ids)}", file=sys.stderr, flush=True)
    return (vstack(parts) if parts else Table()), used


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
    # DR4 の dr3_neighbourhood の列（2026-12-02 確認）: dr3_source_id, source_id, angular_distance,
    # magnitude_difference, proper_motion_propagation, probable_match
    q_x = f"""SELECT x.{args.xmatch_dr3_col} AS dr3_source_id, x.{args.xmatch_dr4_col} AS dr4_source_id,
  x.angular_distance, x.magnitude_difference, x.probable_match
FROM {S}.{args.xmatch_table} AS x WHERE x.{args.xmatch_dr3_col} IN ({{ids}})"""
else:
    # 位置で照合: DR3 の位置を固有運動で DR4 の元期へ動かしてから円で探す（DR4 の元期は ref_epoch 列から取る）
    q_x = f"""SELECT m.source_id AS dr3_source_id, g4.source_id AS dr4_source_id,
  DISTANCE(POINT('ICRS', g4.ra, g4.dec),
           POINT('ICRS', g3.ra + (g4.ref_epoch - g3.ref_epoch) * g3.pmra / 3.6e6 / COS(RADIANS(g3.dec)),
                         g3.dec + (g4.ref_epoch - g3.ref_epoch) * g3.pmdec / 3.6e6)) * 3600 AS sep_arcsec
FROM tap_upload.members AS m
JOIN gaiadr3.gaia_source AS g3 ON g3.source_id = m.source_id
JOIN {S}.gaia_source AS g4 ON 1 = CONTAINS(POINT('ICRS', g4.ra, g4.dec), CIRCLE('ICRS', g3.ra, g3.dec, {args.radius_arcsec / 3600 * 3}))"""
xm, used = (run_in(q_x, up["source_id"]) if args.xmatch_table.lower() != "none" else run(q_x, {"members": up}))
# DR3 の 1 星に DR4 の候補が複数あれば、probable_match の印があるものを優先し、次に角距離が小さいものを 1 つ選ぶ
key = "sep_arcsec" if "sep_arcsec" in xm.colnames else ("angular_distance" if "angular_distance" in xm.colnames else None)
has_pm = "probable_match" in xm.colnames
best, ncand = {}, {}
for r in xm:
    k = int(r["dr3_source_id"]); v = float(r[key]) if key else 0.0
    if key == "angular_distance":
        v /= 1000.0  # dr3_neighbourhood の angular_distance は mas（2026-12-03 に ARI の TAP_SCHEMA で確認）。秒角に直す
    if key == "sep_arcsec" and v > args.radius_arcsec:
        continue
    pm = bool(r["probable_match"]) if has_pm and not np.ma.is_masked(r["probable_match"]) else False
    ncand[k] = ncand.get(k, 0) + 1
    rank = (0 if pm else 1, v)
    if k not in best or rank < best[k][1]:
        best[k] = (int(r["dr4_source_id"]), rank)
ks = list(best)
pairs = Table({"dr3_source_id": np.array(ks, "int64"), "dr4_source_id": np.array([best[k][0] for k in ks], "int64"),
               "xmatch_dist_arcsec": np.array([best[k][1][1] for k in ks], float),
               "xmatch_probable": np.array([best[k][1][0] == 0 for k in ks]),
               "xmatch_n_candidates": np.array([ncand[k] for k in ks], "int32")})

# 分類器は複数あり（classifier_name ごとに 1 行）、1 対多になるので別に取って横に並べる
# 公開日の ARI では gaia_source と vari_summary の結合が 502 で通らなかったので、別々に小さく取って手元でつなぐ
q_v = f"""SELECT g.source_id AS dr4_source_id, g.phot_g_mean_mag, g.bp_rp, g.phot_variable_flag,
       g.phot_variable_best_class, g.phot_variable_score
FROM {S}.gaia_source AS g WHERE g.source_id IN ({{ids}})"""
res, used2 = run_in(q_v, pairs["dr4_source_id"], chunk=50)
q_s = f"""SELECT s.source_id AS dr4_source_id, s.num_selected_g_fov, s.in_vari_classifier_result
FROM {S}.{args.vari_summary} AS s WHERE s.source_id IN ({{ids}})"""
optional_failed = []
def run_optional(q, chunk):
    """変光の要約と分類器の結果は、主な判定（gaia_source の phot_variable_flag）の補足。通らなければ空にして先へ進み、meta に残す。"""
    try:
        return run_in(q, pairs["dr4_source_id"], chunk=chunk, tries=6)[0]
    except SystemExit as e:
        optional_failed.append(q.split("FROM")[1].split()[0])
        print(f"[warn] 補足の問い合わせを諦めた: {e}", file=sys.stderr)
        return Table()
summ = run_optional(q_s, 25)
q_c = f"""SELECT c.source_id AS dr4_source_id, c.classifier_name, c.{args.class_col} AS best_class,
       c.classifier_best_class_prob AS best_prob
FROM {S}.{args.vari_class} AS c WHERE c.source_id IN ({{ids}})"""
cls = run_optional(q_c, 25)
import pandas as pd
df = pairs.to_pandas().merge(res.to_pandas(), on="dr4_source_id", how="left")
if len(summ):
    df = df.merge(summ.to_pandas(), on="dr4_source_id", how="left")
if len(cls):
    c = cls.to_pandas().merge(pairs.to_pandas()[["dr3_source_id", "dr4_source_id"]], on="dr4_source_id")
    for col in ("classifier_name", "best_class"):
        c[col] = c[col].astype(str).str.strip()
    wide = c.pivot_table(index="dr3_source_id", columns="classifier_name", values=["best_class", "best_prob"], aggfunc="first")
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    df = df.merge(wide, left_on="dr3_source_id", right_index=True, how="left")
missing = sorted(set(int(x) for x in up["source_id"]) - set(ks))
out = Path("results") / (path.stem + "_dr4vari.csv")
df.to_csv(out, index=False)
flag = [str(x).strip() for x in df["phot_variable_flag"]]
meta = {"input": str(path).replace("\\", "/"), "schema": S, "tap_service": used2[0],
        "xmatch": args.xmatch_table, "query_xmatch": q_x.strip(), "query_vari": q_v.strip(), "query_summary": q_s.strip(), "query_class": q_c.strip(),
        "classifiers": sorted(set(str(x).strip() for x in cls["classifier_name"])) if len(cls) else [],
        "missing_dr3_source_ids": missing, "optional_queries_failed": optional_failed, "n_multi_candidates": int(sum(1 for k in ks if ncand[k] > 1)),
        "n_uploaded": len(up), "n_paired": len(pairs), "n_unpaired": len(up) - len(pairs),
        "n_phot_variable_flag_VARIABLE": flag.count("VARIABLE"),
        "fetched_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
Path(str(out).replace(".csv", ".meta.json")).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: meta[k] for k in ("n_uploaded", "n_paired", "n_unpaired", "n_phot_variable_flag_VARIABLE", "tap_service")}, ensure_ascii=False))
