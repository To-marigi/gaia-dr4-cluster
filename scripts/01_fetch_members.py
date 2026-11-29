"""手順1: Hunt & Reffert 2023 (J/A+A/673/A114) から星団の所属星リストを取得する。
使い方: python scripts/01_fetch_members.py NGC_6811 0.5
  第1引数: カタログ上の星団名（スペースは _。例: NGC_6811。"NGC 6811" はヒットしない）
  第2引数: 所属確率の閾値 p（完全性の主張に使うので必ず記録する）

確認済み（2026-11-28, CfAミラー経由）:
  members 表の列名は Name / GaiaDR3 / Prob。星団名はアンダースコア表記。
  CDS本体 (vizier.cds.unistra.fr) が 404 を返したため、ミラーへ順に切り替える。
"""
import sys, json, datetime
from pathlib import Path
import astroquery
from astroquery.vizier import Vizier

CATALOG = "J/A+A/673/A114"
SERVERS = ["vizier.cds.unistra.fr", "vizier.cfa.harvard.edu"]
cluster = sys.argv[1] if len(sys.argv) > 1 else "NGC_6811"
pmin = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5


def query(table, columns):
    """サーバーを順に試す。使ったサーバー名も返す（再現性のため meta に残す）。"""
    errors = []
    for server in SERVERS:
        v = Vizier(columns=columns, row_limit=-1, column_filters={"Name": f"={cluster}"})
        v.VIZIER_SERVER = server
        try:
            return v.get_catalogs(f"{CATALOG}/{table}"), server
        except Exception as e:
            errors.append(f"{server}: {e}")
            print(f"[warn] {server} 失敗: {e}", file=sys.stderr)
    sys.exit("全サーバーで取得に失敗:\n" + "\n".join(errors))


def pick(colnames, candidates, what):
    for c in colnames:
        if c.lower() in candidates:
            return c
    sys.exit(f"{what} の列が見つかりません（候補 {candidates}）。実際の列: {colnames}")


# 星団表の N（カタログ上の全所属星数）を取得し、取得件数と突き合わせる
ctabs, server = query("clusters", ["Name", "ID", "N"])
if not ctabs:
    sys.exit(f"{cluster} が clusters 表にありません。星団名の表記を確認してください（スペースは _）。")
n_catalog = int(ctabs[0]["N"][0])

tabs, server = query("members", ["**"])
if not tabs:
    sys.exit(f"{cluster} の所属星が見つかりません。")
t = tabs[0]
print("columns:", t.colnames)

src_col = pick(t.colnames, ("gaiadr3", "source", "source_id"), "Gaia DR3 source_id")
prob_col = pick(t.colnames, ("prob", "probability"), "所属確率")

names = set(str(x) for x in t["Name"])
if names != {cluster}:
    sys.exit(f"星団名が完全一致していない行があります: {names}")
n_all = len(t)
if n_all != n_catalog:
    sys.exit(f"取得件数 {n_all} が clusters 表の N={n_catalog} と一致しません（row_limit や絞り込みを確認）。")
if len(set(t[src_col])) != n_all:
    sys.exit("source_id に重複があります。")

t = t[t[prob_col] >= pmin]
out = Path("data") / f"{cluster}_members_p{pmin}.csv"
out.parent.mkdir(exist_ok=True)
t.write(out, format="csv", overwrite=True)

meta = {"catalog": CATALOG, "table": f"{CATALOG}/members", "cluster": cluster,
        "prob_min": pmin, "n_members": len(t), "n_members_all_prob": n_all,
        "n_catalog_clusters_table": n_catalog,
        "source_col": src_col, "prob_col": prob_col,
        "vizier_server": server, "astroquery_version": astroquery.__version__,
        "fetched_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
Path(str(out).replace(".csv", ".meta.json")).write_text(
    json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"{len(t)} / {n_all} 星（p >= {pmin}）→ {out}  [server: {server}]")
