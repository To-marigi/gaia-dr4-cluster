"""手順4j: 複数セクターを重ねて、信号の帰属を星の像（PSF）の当てはめで決める（04h で S/N 不足などで帰属未定になった星向け）。
使い方:
  python scripts/04j_prf_localize.py Collinder_463                      # 04h か手作業で帰属未定だった星全員
  python scripts/04j_prf_localize.py Collinder_463 --ids 5343... --tag _test
  オプション: --workers 3 --nfreq 3
            --census-tag _bysector（04f の出力の tag）、--auto-tag _bysector（04h の出力の tag）、--sectors 33 87 ...（既定は Collinder 463 のもの）
  NGC 2287 では（2026-12-06、結果を見る前に決めた）:
    python scripts/04j_prf_localize.py NGC_2287 --census-tag _bysector --auto-tag _bysector --sectors 33 87 108 109 110 --tag _bysector
    セクターは 30 分間隔の 6・7 を除く全部（33 は 10 分、87・108・109・110 は 200 秒）。像の当てはめはセクターを足すほど強くなるので、
    04h の 4 セクターより 109 を 1 つ多く使う。
    04i の最終台帳（_tess_census_final）や手作業の帰属（_tess_attribution.csv）がない星団では、04f の census と 04h の結果だけから対象を選ぶ。
  Gaia の近くの星の問い合わせは ARI、だめなら ESA の TAP に切り替える（04h と同じ）。
出力: results/<cl>_tess_prf_localize<tag>.csv（星 × 周波数 × 候補の星の χ² と確率）、_stars.csv（判定）、.log、_cache.jsonl

考え方（TESS_localize, Higgins & Bell 2023 と同じ発想を簡単にしたもの。パッケージは使わず自前で実装）:
  - 各セクターで、画素ごとに指定周波数の sin/cos を最小二乗で当てて、複素振幅（a, b）を出す。
    雑音（画素ごとの σ）は、周波数を ±0.3〜0.5 c/d ずらしたときの a, b のばらつきから出す。
  - 「星 k だけが変光している」と仮定すると、各画素の (a, b) は 星 k の像 P_k(画素) × (c_a, c_b) になる。
    c_a, c_b はセクターごとに自由（向き・位相・感度がセクターで違うので）。重み付き最小二乗で当てて χ²_k を出す。
  - 星の像 P_k はガウス形で近似する。幅 σ はセクターごとに、平均画像を「Gaia の星（G<17）の明るさに比例したガウスの和＋背景」で当てて決める。
  - χ² を全セクターで足し、候補の星（本星から 3 画素以内の G<17 の星）の間で相対尤度 exp(−χ²/2) を正規化して確率にする。
    像の形の誤差で χ² が膨らむので、最良の当てはめの換算 χ²（χ²/自由度、1 未満なら 1）で χ² を割ってから確率にする。
  - 信号の有無の目安: 信号なし（c=0）との χ² の差 Δχ²_signal。
判定（周波数ごと）:
  own          … 本星の確率 ≥ 0.95 かつ Δχ²_signal ≥ 25
  contaminated … 本星以外の 1 つの星の確率 ≥ 0.95 かつ Δχ²_signal ≥ 25
  ambiguous    … それ以外。さらに、換算 χ² が 3 を超える（1 つの星のモデルが合わない）、または本星と信号源の候補が
                 0.6 画素以内（ガウス近似では区別できない）場合も ambiguous にする。
  星ごと: own が 1 本以上 → attributed、全部 contaminated → contaminated、それ以外 → ambiguous。
限界（推測を含む）:
  - TESS の像はガウス形ではなく、視野の場所で形が変わる。1 画素以内に近い星どうしでは、像の形の誤差で判定がずれうる。
  - 本星と、像がほとんど重なる星（0.5 画素以内）は区別できない（確率が割れて ambiguous になる）。
"""
import os, json, datetime, argparse, warnings, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

SIZE = 11
CUT_DIR = "data/tess_cache/tesscut_prf"
SECTORS = [52, 58, 59, 78, 79, 85, 86]
OFFS = (-0.5, -0.4, -0.3, 0.3, 0.4, 0.5)
HP_DAYS = 3.0   # 画素ごとの光度曲線から引く移動中央値の幅（04l が低い周波数用に書き換える）


def sincos_fit(t, Y, f):
    X = np.column_stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t), np.ones_like(t)])
    c, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return c[0], c[1]


def gauss_img(px, py, sig):
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    return np.exp(-((xx[None] - px[:, None, None]) ** 2 + (yy[None] - py[:, None, None]) ** 2) / (2 * sig ** 2)) / (2 * np.pi * sig ** 2)


def fit_sigma(mean_img, px, py, flux):
    best = (np.inf, 0.8)
    for sig in np.arange(0.5, 1.6, 0.05):
        G = gauss_img(px, py, sig)
        model = np.tensordot(flux, G, axes=1)
        X = np.column_stack([model.ravel(), np.ones(SIZE * SIZE)])
        c, *_ = np.linalg.lstsq(X, mean_img.ravel(), rcond=None)
        r = np.sum((mean_img.ravel() - X @ c) ** 2)
        if r < best[0]:
            best = (r, sig)
    return best[1]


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


def process_star(sid, freqs, sectors=tuple(SECTORS)):
    warnings.filterwarnings("ignore")
    import lightkurve as lk
    from scipy.ndimage import median_filter
    try:
        me = tap_query(f"SELECT ra, dec, phot_g_mean_mag FROM gaiadr3.gaia_source WHERE source_id={sid}")[0]
        stars = tap_query(f"""SELECT source_id, ra, dec, phot_g_mean_mag FROM gaiadr3.gaia_source
            WHERE 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{me['ra']},{me['dec']},0.045)) AND phot_g_mean_mag < 17""")
        sids = np.array([int(s) for s in stars["source_id"]])
        gm = np.array(stars["phot_g_mean_mag"], float)
        flux = 10 ** (-0.4 * (gm - 10))
        sep_px = np.hypot((np.array(stars["ra"]) - me["ra"]) * np.cos(np.radians(me["dec"])), np.array(stars["dec"]) - me["dec"]) * 3600 / 21.0
        cand = np.where(sep_px <= 3.0)[0]
        sr = lk.search_tesscut(f"{me['ra']} {me['dec']}")
        avail = {int(str(m).split()[-1]): i for i, m in enumerate(sr.table["mission"])}
        secs = [s for s in sectors if s in avail]
        chi = {f: np.zeros(len(cand)) for f in freqs}
        chi0 = {f: 0.0 for f in freqs}
        used, skipped = [], []
        for sec in secs:
            tpf = None
            for _ in range(3):
                try:
                    tpf = sr[avail[sec]].download(cutout_size=SIZE, download_dir=f"{CUT_DIR}/{sid}", quality_bitmask="hard"); break
                except Exception:
                    continue
            if tpf is None:
                continue
            good = np.isfinite(tpf.flux.value).all(axis=(1, 2)) & (tpf.quality == 0)
            if good.sum() < 100:  # 使えるフレームがほとんどないセクター（画像の端の欠けなど）は飛ばす（2026-12-07、NGC 2287 で 2 星が落ちたため）
                skipped.append(sec)
                continue
            t = tpf.time.value[good]
            cube = tpf.flux.value[good].astype(float)
            px, py = tpf.wcs.all_world2pix(np.array(stars["ra"]), np.array(stars["dec"]), 0)
            try:
                tpf.hdu.close(); os.remove(tpf.path)
            except Exception:
                pass
            flat = cube.reshape(len(t), -1)
            bkg = np.array([np.median(np.sort(r)[: max(3, r.size // 5)]) for r in flat])
            flat = flat - bkg[:, None]
            mean_img = flat.mean(axis=0).reshape(SIZE, SIZE)
            dt = np.median(np.diff(t))
            det = flat - median_filter(flat, size=(max(3, int(round(HP_DAYS / dt)) | 1), 1), mode="nearest")
            sig = fit_sigma(mean_img, px, py, flux)
            G = gauss_img(px, py, sig).reshape(len(sids), -1)        # (星, 画素)
            used.append({"sector": sec, "sigma_px": round(float(sig), 2), "n_frames": len(t)})
            for f in freqs:
                a, b = sincos_fit(t, det, f)
                na = np.array([sincos_fit(t, det, f + o) for o in OFFS])   # (6, 2, 画素)
                s2 = np.var(na.reshape(-1, na.shape[-1]), axis=0) + 1e-12   # 画素ごとの雑音の分散（a, b 共通）
                w = 1 / s2
                chi0[f] += float(np.sum(w * (a ** 2 + b ** 2)))
                for j, k in enumerate(cand):
                    P = G[k]
                    den = np.sum(w * P * P)
                    ca, cb = np.sum(w * P * a) / den, np.sum(w * P * b) / den
                    chi[f][j] += float(np.sum(w * ((a - ca * P) ** 2 + (b - cb * P) ** 2)))
        if not used:
            return {"source_id": sid, "status": "no_data", "rows": [], "sectors": [], "skipped_sectors": skipped}
        rows = []
        dof = sum(2 * SIZE * SIZE - 2 for _ in used)
        for f in freqs:
            # 像の形の誤差で χ² が膨らむので、最良の当てはめの換算 χ² で誤差を水増しする（確率の過信を防ぐ）
            scale = max(1.0, chi[f].min() / max(dof, 1))
            c = chi[f] / scale
            ll = -0.5 * (c - c.min())
            p = np.exp(ll) / np.exp(ll).sum()
            dsig = chi0[f] / scale - c.min()
            for j, k in enumerate(cand):
                rows.append({"source_id": sid, "freq": f, "candidate": int(sids[k]), "cand_G": round(float(gm[k]), 2),
                             "cand_sep_px": round(float(sep_px[k]), 2), "is_target": int(sids[k]) == sid,
                             "chi2": round(float(c[j]), 1), "prob": round(float(p[j]), 4), "dchi2_signal": round(float(dsig), 1),
                             "chi2_scale": round(float(scale), 2), "n_sectors": len(used)})
        return {"source_id": sid, "status": "ok", "rows": rows, "sectors": used, "skipped_sectors": skipped}
    except Exception as e:
        return {"source_id": sid, "status": "error", "rows": [], "sectors": [],
                "error": f"{type(e).__name__}: {str(e)[:200]}", "traceback": traceback.format_exc()[-500:]}


UNRESOLVED_PX = 0.6     # 本星とこれより近い星は、ガウス近似の像では区別できない
MAX_CHI2_SCALE = 3.0    # 換算 χ² がこれを超えたら「1 つの星だけが変光」のモデルが合っていない


def freq_verdict(rr, sid):
    if not rr:
        return "ambiguous", None, None
    best = max(rr, key=lambda r: r["prob"])
    if best["dchi2_signal"] < 25 or best["prob"] < 0.95:
        return "ambiguous", best["candidate"], best["prob"]
    if best.get("chi2_scale", 1) > MAX_CHI2_SCALE:
        return "ambiguous", best["candidate"], best["prob"]
    if best["candidate"] == sid:
        # 本星のすぐ近くに別の星があれば、本星と決められない
        if any(r["candidate"] != sid and r["cand_sep_px"] <= UNRESOLVED_PX for r in rr):
            return "ambiguous", best["candidate"], best["prob"]
        return "own", best["candidate"], best["prob"]
    if best["cand_sep_px"] <= UNRESOLVED_PX:
        return "ambiguous", best["candidate"], best["prob"]
    return "contaminated", best["candidate"], best["prob"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cluster")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--nfreq", type=int, default=3)
    ap.add_argument("--ids", nargs="*", type=int)
    ap.add_argument("--tag", default="")
    ap.add_argument("--census-tag", default="")
    ap.add_argument("--auto-tag", default="")
    ap.add_argument("--sectors", nargs="*", type=int, default=SECTORS)
    a = ap.parse_args()
    cl = a.cluster
    stem = f"results/{cl}_tess_prf_localize{a.tag}"
    log_path, cache_path = Path(f"{stem}.log"), Path(f"{stem}_cache.jsonl")

    def log(msg):
        line = f"{datetime.datetime.now():%H:%M:%S} {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    finp = Path(f"results/{cl}_tess_census_final.csv")
    fin = pd.read_csv(finp if finp.exists() and not a.census_tag else f"results/{cl}_tess_census{a.census_tag}.csv")
    fr = pd.read_csv(f"results/{cl}_tess_freqs{a.census_tag}.csv"); fr = fr[~fr.unstable_amp & (fr.freq >= 0.5)]
    # 対象は「04h か手作業で帰属未定だった星」（最終台帳は 04i が 04j の結果で書き換えるので、そこからは選ばない）
    h = pd.read_csv(f"results/{cl}_tess_attribution_auto{a.auto_tag}_stars.csv")
    manp = Path(f"results/{cl}_tess_attribution.csv")
    man = pd.read_csv(manp) if manp.exists() else pd.DataFrame(columns=["source_id", "verdict"])
    man_amb = {s for s, g in man.groupby("source_id") if "own" not in set(g.verdict) and set(g.verdict) != {"contaminated"}}
    amb = (set(h[h.star_verdict == "ambiguous"].source_id) - set(man.source_id)) | man_amb
    sel = fin[fin.source_id.isin(amb)] if not a.ids else fin[fin.source_id.isin(a.ids)]
    done = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                if d["status"] == "ok":
                    done[d["source_id"]] = d
    todo = [int(s) for s in sel.source_id if int(s) not in done]
    log(f"{cl}: census-tag={a.census_tag!r} auto-tag={a.auto_tag!r} セクター {a.sectors}")
    log(f"{cl}: 像の当てはめによる帰属 {len(sel)} 星、済み {len(sel) - len(todo)}、これから {len(todo)}（{a.workers} 並列）")
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {}
        for sid in todo:
            fs = fr[fr.source_id == sid].sort_values("amp_ppt_median", ascending=False).freq.head(a.nfreq).tolist()
            futs[ex.submit(process_star, sid, fs, tuple(a.sectors))] = sid
        for n, fu in enumerate(as_completed(futs), 1):
            d = fu.result()
            done[d["source_id"]] = d
            with cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
            msg = []
            for f0 in sorted({r["freq"] for r in d["rows"]}):
                v, c, p = freq_verdict([r for r in d["rows"] if r["freq"] == f0], d["source_id"])
                ds = max(r["dchi2_signal"] for r in d["rows"] if r["freq"] == f0)
                msg.append(f"{f0:.3f}:{v}(p={p},Δχ²={ds:.0f}{'' if c in (None, d['source_id']) else ',源=' + str(c)})")
            log(f"[{n}/{len(todo)}] {d['source_id']} {d['status']} セクター {len(d['sectors'])} " + " ".join(msg) + f" {d.get('error', '')}")

    rows, stars = [], []
    for sid in sel.source_id:
        d = done.get(int(sid))
        if not d:
            continue
        rows += d["rows"]
        vs = []
        for f0 in sorted({r["freq"] for r in d["rows"]}):
            v, c, p = freq_verdict([r for r in d["rows"] if r["freq"] == f0], int(sid))
            vs.append((f0, v, c, p))
        kinds = [v for _, v, _, _ in vs]
        sv = "attributed" if "own" in kinds else ("contaminated" if kinds and all(k == "contaminated" for k in kinds) else "ambiguous")
        stars.append({"source_id": int(sid), "star_verdict": sv, "n_sectors": len(d["sectors"]),
                      "freq_verdicts": ";".join(f"{f:.4f}:{v}:{c}:{p}" for f, v, c, p in vs)})
    pd.DataFrame(rows).to_csv(f"{stem}.csv", index=False)
    sv = pd.DataFrame(stars); sv.to_csv(f"{stem}_stars.csv", index=False)
    log(f"完了: {sv.star_verdict.value_counts().to_dict() if len(sv) else {}}")


if __name__ == "__main__":
    main()
