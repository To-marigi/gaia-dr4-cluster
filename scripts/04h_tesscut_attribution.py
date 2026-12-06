"""手順4h: 04f で検出（再現した周波数）があった星の全員について、TESScut の画素ごとの振幅マップで信号の帰属を一括判定する。
使い方:
  python scripts/04h_tesscut_attribution.py Collinder_463                 # tess_class が detected_unchecked / detected_ambiguous の星全員
  python scripts/04h_tesscut_attribution.py Collinder_463 --ids 5343... --tag _test
  オプション: --workers 3 --nfreq 4
            --census-tag _bysector（04f の出力の tag。NGC 2287 はセクター単位の結果を読む）
            --sectors 58 78 --sectors-amb 58 59 78 79（使うセクター。既定は Collinder 463 のもの）
  NGC 2287 では（2026-12-06）: --census-tag _bysector --sectors 33 87 --sectors-amb 33 87 108 110 --tag _bysector
    セクターの選び方: 6・7 は 30 分間隔でナイキスト 24 c/d なので高い周波数が見えず使わない。33（2020 年、10 分）と 87（2025 年、200 秒）は
    観測の年が違い画像の向きも違うので基本にし、帰属未定の星には 200 秒の 108・110 を足す。結果を見る前に決めた。
  tess_class 列（Collinder 463 で手作業の帰属と合わせて付けた分類）がなければ、再現した周波数のある星を全員 detected_unchecked として扱う。
  Gaia の近くの星の問い合わせは ARI、だめなら ESA の TAP に切り替える（2026-12 の ARI の 502 対策）。
出力:
  results/<cl>_tess_attribution_auto.csv   … 星 × 周波数 × セクターの重心と、周波数ごとの判定
  results/<cl>_tess_attribution_auto.log / _cache.jsonl（再開用）

方法（04c と同じ計算を、1 星 1 回の切り出しで複数の周波数に使う）:
  - 11×11 画素、品質フラグ 0。各フレームの暗い画素（下位 20%）の中央値を背景として引き、3 日幅の移動中央値を引く。
  - 周波数ごとに各画素で正弦波の振幅を出し、±0.3〜0.5 c/d ずらした周波数での振幅の中央値を雑音とする。
    S/N>3 の画素で（振幅−雑音）を重みにした重心を出し、重心にいちばん近い Gaia の星（G<17）を記録する。
  - セクター: 200 秒の 58 と 78 を基本にする（画像の向きが違い、近くの星が本星の反対側に回る）。無ければ 59/79/85/86 から 2 つ。
    detected_ambiguous の星は 4 セクター（58、59、78、79 のうちあるもの）で見る。
  - 対象の周波数: 再現した周波数（振幅のばらつき 4 倍未満）のうち振幅の大きい順に --nfreq 本。
判定（周波数ごと、機械的な規則）:
  own          … 使ったセクターのうち S/N≥5 のものが 2 つ以上あり、そのすべてで重心にいちばん近い星が本星
  contaminated … S/N≥5 のセクターが 2 つ以上あり、そのすべてで重心にいちばん近い星が本星以外の同じ星、かつ重心が本星から 0.7 画素超
  ambiguous    … それ以外（信号が弱い、セクターで食い違う）
  さらに、本星から 0.6 画素以内に本星より 1 等以内の明るさ（G < G本星+1）の星がある場合は unresolved_neighbor を付ける
  （重心ではどちらの星か区別できない）。
星ごとの判定: own の周波数が 1 本以上 → attributed、全部 contaminated → contaminated、それ以外 → ambiguous。
"""
import sys, os, json, glob, datetime, argparse, warnings, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

SIZE = 11
CUT_DIR = "data/tess_cache/tesscut_attr"
PREF = [58, 78, 59, 79, 85, 86]


def amp_at(t, y, f):
    X = np.column_stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t), np.ones_like(t)])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return np.hypot(coef[0], coef[1])


TAPS = ["https://gaia.ari.uni-heidelberg.de/tap", "https://gea.esac.esa.int/tap-server/tap"]


def tap_query(q):
    import pyvo
    err = None
    for url in TAPS:
        for _ in range(2):
            try:
                return pyvo.dal.TAPService(url).run_sync(q).to_table()
            except Exception as e:
                err = e
    raise err


def process_star(sid, freqs, ambiguous, base=(58, 78), amb=(58, 59, 78, 79)):
    warnings.filterwarnings("ignore")
    import lightkurve as lk
    import pyvo
    from scipy.ndimage import median_filter
    out = []
    try:
        me = tap_query(f"SELECT ra, dec, phot_g_mean_mag FROM gaiadr3.gaia_source WHERE source_id={sid}")[0]
        stars = tap_query(f"""SELECT source_id, ra, dec, phot_g_mean_mag FROM gaiadr3.gaia_source
            WHERE 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{me['ra']},{me['dec']},0.04)) AND phot_g_mean_mag < 17""")
        sr = lk.search_tesscut(f"{me['ra']} {me['dec']}")
        avail = {int(str(m).split()[-1]): i for i, m in enumerate(sr.table["mission"])}
        want = list(amb) if ambiguous else list(base)
        secs = [s for s in want if s in avail]
        if len(secs) < 2:
            pref = list(dict.fromkeys(list(base) + list(amb) + PREF))
            secs = (secs + [s for s in pref if s in avail and s not in secs])[:4 if ambiguous else 2]
        d = f"{CUT_DIR}/{sid}"
        for sec in secs:
            tpf = None
            for _ in range(3):
                try:
                    tpf = sr[avail[sec]].download(cutout_size=SIZE, download_dir=d, quality_bitmask="hard"); break
                except Exception:
                    continue
            if tpf is None:
                continue
            good = np.isfinite(tpf.flux.value).all(axis=(1, 2)) & (tpf.quality == 0)
            t = tpf.time.value[good]
            flat = tpf.flux.value[good].astype(float).reshape(len(t), -1)
            bkg = np.array([np.median(np.sort(r)[: max(3, r.size // 5)]) for r in flat])
            flat = flat - bkg[:, None]
            dt = np.median(np.diff(t))
            det = flat - median_filter(flat, size=(max(3, int(round(3.0 / dt)) | 1), 1), mode="nearest")
            px, py = tpf.wcs.all_world2pix(np.array(stars["ra"]), np.array(stars["dec"]), 0)
            inside = (px > -0.5) & (px < SIZE - 0.5) & (py > -0.5) & (py < SIZE - 0.5)
            me_px = tpf.wcs.all_world2pix([[me["ra"], me["dec"]]], 0)[0]
            yy, xx = np.mgrid[0:SIZE, 0:SIZE]
            for f0 in freqs:
                amp = amp_at(t, det, f0).reshape(SIZE, SIZE)
                noise = np.median([amp_at(t, det, f0 + o) for o in (-0.5, -0.4, -0.3, 0.3, 0.4, 0.5)], axis=0).reshape(SIZE, SIZE)
                snr = amp / noise
                w = np.clip(amp - noise, 0, None) * (snr > 3)
                if w.sum() > 0:
                    cx, cy = float((w * xx).sum() / w.sum()), float((w * yy).sum() / w.sum())
                    dd = np.hypot(px - cx, py - cy)
                    k = int(np.argmin(np.where(inside, dd, np.inf)))
                    near, near_g, near_d = int(stars["source_id"][k]), float(stars["phot_g_mean_mag"][k]), float(dd[k])
                else:
                    cx = cy = np.nan; near, near_g, near_d = None, np.nan, np.nan
                out.append({"source_id": sid, "freq": f0, "sector": sec, "n_frames": len(t),
                            "peak_snr": round(float(snr.max()), 1), "n_pix_snr_gt3": int((snr > 3).sum()),
                            "centroid_to_target_px": round(float(np.hypot(cx - me_px[0], cy - me_px[1])), 2) if np.isfinite(cx) else None,
                            "nearest_star": near, "nearest_G": round(near_g, 2) if np.isfinite(near_g) else None,
                            "nearest_dist_px": round(near_d, 2) if np.isfinite(near_d) else None})
            try:
                tpf.hdu.close()      # Windows では開いたままのファイルを消せない
                os.remove(tpf.path)
            except Exception:
                pass
        # 本星のすぐ近くの明るい星（重心では区別できない）
        sep = np.hypot((np.array(stars["ra"]) - me["ra"]) * np.cos(np.radians(me["dec"])), np.array(stars["dec"]) - me["dec"]) * 3600 / 21.0
        close = [(int(s), round(float(g), 2), round(float(p), 2)) for s, g, p in zip(stars["source_id"], stars["phot_g_mean_mag"], sep)
                 if int(s) != sid and p <= 0.6 and g < me["phot_g_mean_mag"] + 1]
        return {"source_id": sid, "rows": out, "close_bright": close, "status": "ok"}
    except Exception as e:
        return {"source_id": sid, "rows": out, "close_bright": [], "status": "error",
                "error": f"{type(e).__name__}: {str(e)[:200]}", "traceback": traceback.format_exc()[-500:]}


def verdict(rows, sid):
    strong = [r for r in rows if r["peak_snr"] >= 5 and r["nearest_star"] is not None]
    if len(strong) < 2:
        return "ambiguous"
    nears = {r["nearest_star"] for r in strong}
    if nears == {sid}:
        return "own"
    if len(nears) == 1 and all((r["centroid_to_target_px"] or 0) > 0.7 for r in strong):
        return "contaminated"
    return "ambiguous"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cluster")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--nfreq", type=int, default=4)
    ap.add_argument("--ids", nargs="*", type=int)
    ap.add_argument("--tag", default="")
    ap.add_argument("--census-tag", default="")
    ap.add_argument("--sectors", nargs="*", type=int, default=[58, 78])
    ap.add_argument("--sectors-amb", nargs="*", type=int, default=[58, 59, 78, 79])
    a = ap.parse_args()
    cl = a.cluster
    stem = f"results/{cl}_tess_attribution_auto{a.tag}"
    log_path, cache_path = Path(f"{stem}.log"), Path(f"{stem}_cache.jsonl")

    def log(msg):
        line = f"{datetime.datetime.now():%H:%M:%S} {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    cen = pd.read_csv(f"results/{cl}_tess_census{a.census_tag}.csv")
    fr = pd.read_csv(f"results/{cl}_tess_freqs{a.census_tag}.csv")
    fr = fr[~fr.unstable_amp]
    if "tess_class" not in cen:
        cen["tess_class"] = np.where(cen.status != "ok", cen.status,
                                     np.where(cen.n_robust.fillna(0) > 0, "detected_unchecked", "no_detection"))
    sel = cen[cen.tess_class.isin(["detected_unchecked", "detected_ambiguous"])]
    if a.ids:
        sel = cen[cen.source_id.isin(a.ids)]
    done = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                if d["status"] == "ok":
                    done[d["source_id"]] = d
    # iterrows は行を Series にするので、19 桁の source_id が丸められないよう object の列を含む表のまま回す
    sel = sel.astype({"tess_class": object})
    todo = [r for _, r in sel.iterrows() if int(r.source_id) not in done]
    log(f"{cl}: 帰属判定 {len(sel)} 星、済み {len(sel) - len(todo)}、これから {len(todo)}（{a.workers} 並列）")
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {}
        for r in todo:
            sid = int(r.source_id)
            fs = fr[fr.source_id == sid].sort_values("amp_ppt_median", ascending=False).freq.head(a.nfreq).tolist()
            futs[ex.submit(process_star, sid, fs, r.tess_class == "detected_ambiguous", tuple(a.sectors), tuple(a.sectors_amb))] = sid
        for n, fu in enumerate(as_completed(futs), 1):
            d = fu.result()
            done[d["source_id"]] = d
            with cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
            vs = {}
            for f0 in sorted({r["freq"] for r in d["rows"]}):
                vs[f0] = verdict([r for r in d["rows"] if r["freq"] == f0], d["source_id"])
            log(f"[{n}/{len(todo)}] {d['source_id']} {d['status']} " + " ".join(f"{f:.3f}:{v}" for f, v in vs.items())
                + (f" 近接 {d['close_bright']}" if d["close_bright"] else "") + f" {d.get('error', '')}")

    # まとめ
    rows, stars = [], []
    for sid in sel.source_id:
        d = done.get(int(sid))
        if not d:
            continue
        fv = {}
        for f0 in sorted({r["freq"] for r in d["rows"]}):
            rr = [r for r in d["rows"] if r["freq"] == f0]
            fv[f0] = verdict(rr, int(sid))
            for r in rr:
                rows.append({**r, "freq_verdict": fv[f0]})
        v = list(fv.values())
        sv = "attributed" if "own" in v else ("contaminated" if v and all(x == "contaminated" for x in v) else "ambiguous")
        stars.append({"source_id": int(sid), "star_verdict": sv, "n_freq_checked": len(v),
                      "n_own": v.count("own"), "n_contaminated": v.count("contaminated"), "n_ambiguous": v.count("ambiguous"),
                      "unresolved_neighbor": bool(d["close_bright"]), "close_bright": json.dumps(d["close_bright"])})
    out = pd.DataFrame(rows)
    if len(out):  # None を含むと float になって 19 桁の source_id が丸まるので、欠損ありの整数型にする（2026-12-06 修正）
        out["nearest_star"] = pd.array([r["nearest_star"] for r in rows], dtype="Int64")
    out.to_csv(f"{stem}.csv", index=False)
    sv = pd.DataFrame(stars)
    sv.to_csv(f"{stem}_stars.csv", index=False)
    log(f"完了: {sv.star_verdict.value_counts().to_dict() if len(sv) else {}}、近接の明るい星あり {int(sv.unresolved_neighbor.sum()) if len(sv) else 0}")


if __name__ == "__main__":
    main()
