"""手順4g（拡張フェーズ、本番の母数には入れない）: QLP の光度曲線がない所属星を、TESScut（FFI の切り出し）の自前測光で一括解析する。
本番の TESS センサスの母数は「QLP が存在する p≥0.5 の所属星」（notes/Collinder_463_known_variables.md の「母数の決定」）。
このスクリプトの結果は検出限界が違うので、本番の結果とは混ぜず、別の表として扱う。
使い方:
  python scripts/04g_tesscut_census.py Collinder_463                # 04f の結果で QLP がなかった星（no_qlp / no_qlp_for_target）全員
  python scripts/04g_tesscut_census.py Collinder_463 --ids 5343... --tag _check   # 指定した星だけ（QLP との照合用）
  オプション: --workers 4 --size 7
出力（04f と同じ形、名前に _tesscut が付く）:
  results/<cl>_tess_census_tesscut.csv / _freqs_tesscut.csv / _groups_tesscut.csv / .meta.json / .log / _cache.jsonl
  data/tesscut_lc/<source_id>_s<sector>.npz … 取り出した光度曲線（切り出しの FITS は容量を食うので取り出した後に消す）

測光の方法:
  - 7×7 画素を切り出し、品質フラグ 0 のフレームだけ使う。
  - 背景: 各フレームで、本星の画素から 2 画素以上離れた画素の中央値を引く（TESScut の FLUX に残る背景の補正）。
  - 開口: 本星の画素 1 つ（1px）、本星に近い 2×2（4px）、本星の画素を中心とする 3×3（9px）の 3 通りで光度を足し、
    隣り合う点の差のばらつき（短い時間の雑音）が最小のものをセクターごとに選ぶ。
  - 軌道の切れ目は、時刻の差が 0.5 日を超える最大の空白とする（TESScut には orbitid がない）。
  - その後は 04f と完全に同じ（軌道ごとの正規化と 3 日ハイパス、組ごとのプリホワイトニング、3 組以上で再現）。
注意:
  - 暗い星（G 14〜15.5）ほど雑音が大きく、近くの星の光の混入も相対的に大きい。再現した周波数があっても、
    帰属（どの星の信号か）は 04c で確かめるまで決めない（needs_tesscut の印は 04f と同じ基準）。
"""
import sys, os, json, datetime, argparse, warnings, traceback, importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("census", Path(__file__).with_name("04f_tess_census.py"))
census = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(census)

LC_DIR = Path("data/tesscut_lc")
CUT_DIR = "data/tess_cache/tesscut_tmp"


def photometry(tpf, ra, dec):
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    q = np.asarray(tpf.quality) == 0
    t = np.asarray(tpf.time.value, float)[q]
    F = np.asarray(tpf.flux.value, float)[q]          # (n, ny, nx)
    ok = np.isfinite(t) & np.all(np.isfinite(F.reshape(len(F), -1)), axis=1)
    t, F = t[ok], F[ok]
    ny, nx = F.shape[1:]
    x0, y0 = tpf.wcs.world_to_pixel(SkyCoord(ra * u.deg, dec * u.deg))
    x0, y0 = float(x0), float(y0)
    ix, iy = int(round(x0)), int(round(y0))
    yy, xx = np.mgrid[0:ny, 0:nx]
    far = np.maximum(np.abs(xx - ix), np.abs(yy - iy)) >= 2
    bkg = np.median(F[:, far], axis=1)
    F = F - bkg[:, None, None]
    # 2×2 は本星の位置に近い側へ
    jx = ix if x0 >= ix else ix - 1
    jy = iy if y0 >= iy else iy - 1
    aps = {"1px": (yy == iy) & (xx == ix),
           "4px": (xx >= jx) & (xx <= jx + 1) & (yy >= jy) & (yy <= jy + 1),
           "9px": (np.abs(xx - ix) <= 1) & (np.abs(yy - iy) <= 1)}
    best, best_noise, lcs = None, np.inf, {}
    for name, m in aps.items():
        f = F[:, m].sum(axis=1)
        if np.nanmedian(f) <= 0:
            continue
        d = np.diff(f / np.nanmedian(f))
        noise = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
        lcs[name] = f
        if noise < best_noise:
            best, best_noise = name, noise
    if best is None:
        return None
    return {"t": t, "f": lcs[best], "aperture": best, "noise_ppt": best_noise * 1e3,
            "target_xy": (round(x0, 2), round(y0, 2)), "n_frames": len(t)}


def split_orbits(t):
    gaps = np.diff(t)
    if len(gaps) == 0 or gaps.max() < 0.5:
        return [np.ones(len(t), bool)]
    k = int(np.argmax(gaps))
    return [np.arange(len(t)) <= k, np.arange(len(t)) > k]


def process_star(row, size):
    warnings.filterwarnings("ignore")
    import lightkurve as lk
    sid = int(row["GaiaDR3"])
    ra, dec = float(row["RA_ICRS"]), float(row["DE_ICRS"])
    rec = {"source_id": sid, "Prob": float(row["Prob"]), "Gmag": float(row["Gmag"]), "BP_RP": float(row["BP-RP"]),
           "lc_source": "TESScut"}
    try:
        LC_DIR.mkdir(parents=True, exist_ok=True)
        sr = lk.search_tesscut(f"{ra} {dec}")
        if not len(sr):
            rec["status"] = "no_tesscut"
            return rec, []
        bysec, aps, noises = {}, {}, {}
        for i in range(len(sr)):
            sec = int(str(sr.table["mission"][i]).split()[-1])
            p = LC_DIR / f"{sid}_s{sec}.npz"
            if p.exists():
                z = np.load(p, allow_pickle=True)
                ph = {"t": z["t"], "f": z["f"], "aperture": str(z["aperture"]), "noise_ppt": float(z["noise_ppt"])}
            else:
                d = f"{CUT_DIR}/{sid}"
                tpf = None
                for _ in range(3):
                    try:
                        tpf = sr[i].download(cutout_size=size, download_dir=d)
                        break
                    except Exception:
                        continue
                if tpf is None:
                    continue
                ph = photometry(tpf, ra, dec)
                try:
                    tpf.hdu.close()  # Windows では開いたままだと消せない（04h と同じ）
                    os.remove(tpf.path)
                except Exception:
                    pass
                if ph is None or ph["n_frames"] < 100:
                    continue
                np.savez_compressed(p, t=ph["t"], f=ph["f"], aperture=ph["aperture"], noise_ppt=ph["noise_ppt"],
                                    target_xy=np.array(ph["target_xy"]))
            tt, yy = [], []
            for m in split_orbits(ph["t"]):
                if m.sum() < 50:
                    continue
                to, yo = census.prep_orbit(ph["t"][m], ph["f"][m])
                tt.append(to); yy.append(yo)
            if tt:
                bysec[sec] = (np.concatenate(tt), np.concatenate(yy))
                aps[sec] = ph["aperture"]; noises[sec] = round(ph["noise_ppt"], 3)
        if not bysec:
            rec["status"] = "no_good_data"
            return rec, []
        info, robust, rows = census.analyse_bysec(bysec, sid)
        rec.update(info)
        rec["apertures"] = ";".join(f"{s}:{aps[s]}" for s in sorted(aps))
        rec["point_noise_ppt_median"] = round(float(np.median(list(noises.values()))), 3)
        rec["_groups_rows"] = rows
        return rec, robust
    except Exception as e:
        rec["status"] = "error"
        rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        rec["traceback"] = traceback.format_exc()[-600:]
        return rec, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cluster")
    ap.add_argument("--pmin", type=float, default=0.5)
    ap.add_argument("--gmax", type=float, default=15.5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--size", type=int, default=7)
    ap.add_argument("--ids", nargs="*", type=int)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    cl = a.cluster
    stem = f"results/{cl}_tess_census_tesscut{a.tag}"
    log_path, cache_path = Path(f"{stem}.log"), Path(f"{stem}_cache.jsonl")

    def log(msg):
        line = f"{datetime.datetime.now():%H:%M:%S} {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    mem = pd.read_csv(f"data/{cl}_members_p0.0.csv")
    sel = mem[(mem.Prob >= a.pmin) & (mem.Gmag <= a.gmax)].copy()
    if a.ids:
        sel = sel[sel.GaiaDR3.isin(a.ids)]
    else:
        q = pd.read_csv(f"results/{cl}_tess_census.csv")
        noq = set(q[q.status.isin(["no_qlp", "no_qlp_for_target", "no_good_data"])].source_id)
        sel = sel[sel.GaiaDR3.isin(noq)]
    done = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                if d["rec"].get("status") != "error":
                    done[d["rec"]["source_id"]] = d
    todo = [r for _, r in sel.iterrows() if int(r.GaiaDR3) not in done]
    log(f"{cl}: TESScut 対象 {len(sel)} 星、済み {len(sel) - len(todo)}、これから {len(todo)}（{a.workers} 並列、{a.size}×{a.size} 画素）")
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(process_star, r.to_dict(), a.size): int(r.GaiaDR3) for r in todo}
        for n, fu in enumerate(as_completed(futs), 1):
            rec, robust = fu.result()
            d = {"rec": rec, "robust": robust}
            done[rec["source_id"]] = d
            with cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
            log(f"[{n}/{len(todo)}] {rec['source_id']} G={rec['Gmag']:.2f} {rec.get('status')} セクター {rec.get('n_sectors', 0)} "
                f"開口 {rec.get('apertures', '')[:40]} 雑音 {rec.get('point_noise_ppt_median', '')} 再現 {rec.get('n_robust', 0)} "
                f"{rec.get('top_freqs', '')[:70]} {rec.get('error', '')}")

    recs = [done[int(s)]["rec"] for s in sel.GaiaDR3 if int(s) in done]
    gro = [g for r in recs for g in r.pop("_groups_rows", [])]
    for r in recs:
        r.pop("traceback", None)
    df = pd.DataFrame(recs)
    fr = pd.DataFrame([x for s in sel.GaiaDR3 if int(s) in done for x in done[int(s)]["robust"]])
    crowd_path = Path(f"results/finalist_crowding_{cl}.csv")
    if crowd_path.exists() and len(df):
        cr = pd.read_csv(crowd_path)[["GaiaDR3", "flux_ratio", "flux_ratio_21"]].rename(columns={"GaiaDR3": "source_id"})
        df = df.merge(cr, on="source_id", how="left")
        df["needs_tesscut"] = (df.get("n_robust", pd.Series(0, index=df.index)).fillna(0) > 0) & (df.flux_ratio_21 > 0.1)
    vari = Path(f"results/{cl}_literature_xmatch.csv")
    if vari.exists() and len(df):
        df = df.merge(pd.read_csv(vari)[["source_id", "dr3_flag", "dr3_class", "n_lit"]], on="source_id", how="left")
    df.to_csv(f"{stem}.csv", index=False)
    fr.to_csv(stem.replace("_census_", "_freqs_") + ".csv", index=False)
    pd.DataFrame(gro).to_csv(stem.replace("_census_", "_groups_") + ".csv", index=False)
    st = df.status.value_counts().to_dict() if len(df) else {}
    meta = {"cluster": cl, "lc_source": "TESScut self photometry", "cutout_size": a.size, "n_selected": len(sel),
            "status_counts": st, "n_with_robust_freq": int((df.get("n_robust", pd.Series(dtype=float)).fillna(0) > 0).sum()) if len(df) else 0,
            "n_robust_freqs_total": len(fr),
            "photometry": "quality==0; background = median of pixels >=2 px from target; aperture 1px/2x2/3x3 chosen by min point-to-point noise per sector",
            "analysis": "same as 04f (analyse_bysec)",
            "run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    Path(f"{stem}.meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"完了: {st}、再現した周波数のある星 {meta['n_with_robust_freq']}")


if __name__ == "__main__":
    main()
