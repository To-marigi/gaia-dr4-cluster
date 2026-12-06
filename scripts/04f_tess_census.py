"""手順4f: TESS QLP の一括解析（星団の TESS で測れる所属星の全員）。
使い方:
  python scripts/04f_tess_census.py Collinder_463                 # p≥0.5 かつ G≤15.5 の全員
  python scripts/04f_tess_census.py Collinder_463 --ids 5343... 5343...   # 指定した星だけ（動作確認用）
  オプション: --pmin 0.5 --gmax 15.5 --workers 6
            --group-unit consecutive|sector（既定 consecutive。sector はセクター 1 つを 1 組にする。
              NGC 2287 で、QLP のセクターが少なく連続の組では 3 組に届かない星が多かったため足した。2026-12-06）
出力（星団名で始まる）:
  results/<cl>_tess_census.csv        … 1 星 1 行（データの有無、再現した周波数の数と上位、検出限界、混み）
  results/<cl>_tess_freqs.csv         … 再現した周波数の全件（星 × 周波数）
  results/<cl>_tess_groups.csv        … 組ごとの検出周波数の全件（再現しなかったものも含む）
  results/<cl>_tess_census.meta.json  … 条件・件数・視野全体で共通の周波数（系統誤差の疑い）
  results/<cl>_tess_census.log        … 進み具合
  results/<cl>_tess_census_cache.jsonl … 星ごとの結果（途中で止めても再開できる）

方法（手順4の 04b/04d/04e と同じ流儀を 1 本にまとめたもの）:
  - QLP の sap_flux、品質フラグ 0 のみ。半径 10″ の検索でいちばん近い TIC を使う。それが 2″ より遠ければ
    本星の光度曲線ではないとみなして使わない（status=no_qlp_for_target）。
  - 連続したセクターを組にする。組ごとに、軌道（orbitid）ごとに正規化し、3 日幅の移動中央値を引き（ハイパス）、5σ クリップ。
    → 周期約 2.5 日より長い変光（0.4 c/d 未満）は設計上見ない。
  - 組ごとにプリホワイトニング: 振幅スペクトルの最大ピーク → 全周波数を線形最小二乗で当て直す → 残差で繰り返す。
    S/N（ピーク振幅 / 残差スペクトルの ±1 c/d の平均振幅）が 4 未満で止める。既に取った周波数の ±1.5/T は取らない。
    範囲は 0.4 c/d から min(ナイキスト×0.98, 100 c/d) まで（30 分の組は 24 c/d まで、10 分は 72、200 秒は 100 まで）。
  - 組をまたいで同じ周波数（許容 1.5/T、T は組の観測期間の中央値。照合の幅も 1.5/T 以内）が 3 組以上で出たものを「再現した周波数」とする。
    組ごとの振幅が 4 倍以上ばらつくものは、近い周波数の当てはめが膨らんだ疑いとして unstable_amp を付け、n_robust に数えない。
    その周波数を見られる組（ナイキストがその周波数より上）の数も「eligible」として残す。
  - 検出限界: 最後の残差の振幅スペクトルの平均の 4 倍を、0.4–5 / 5–24 / 24–上限 c/d の帯ごとに出す。
  - 周波数の帰属（TESScut）はここではやらない。再現した周波数があって近くの星が明るい星に印を付ける（needs_tesscut）。
  - 当て直しは周波数を固定した線形最小二乗（04d の非線形当て直しより粗いが、近い 2 周波数で発散しない）。
    周波数の精度は 04d より落ちるので、個別の星を詳しく見るときは 04d を使う。
"""
import os, sys, json, datetime, argparse, warnings, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

FMIN, FMAX_CAP = 0.4, 100.0
SNR_STOP, MAXF, MIN_GROUPS = 4.0, 15, 3
HP_DAYS = 3.0
TIC_MAX_ARCSEC = 2.0
CACHE_DIR = "data/tess_cache"
# 組の単位。別プロセスにも渡るよう環境変数で持つ（Windows の spawn では main で書き換えた変数は子に届かない）
GROUP_UNIT = os.environ.get("TESS_GROUP_UNIT", "consecutive")


def amp_spectrum(t, y, freq):
    from astropy.timeseries import LombScargle
    p = LombScargle(t, y, fit_mean=False, center_data=True, normalization="psd").power(freq, method="fast")
    return np.sqrt(4 * np.clip(p, 0, None) / len(t))


def design(t, fs):
    cols = [np.ones_like(t)]
    for f in fs:
        cols += [np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t)]
    return np.vstack(cols).T


def local_mean(amp, freq, f, half=1.0):
    w = np.abs(freq - f) <= half
    return float(np.mean(amp[w]))


def local_mean_spectrum(amp, df, half=1.0):
    """各周波数での ±half c/d の平均振幅（累積和で一括計算）。"""
    n = max(1, int(round(half / df)))
    c = np.concatenate([[0.0], np.cumsum(amp)])
    i = np.arange(len(amp))
    lo = np.clip(i - n, 0, len(amp)); hi = np.clip(i + n + 1, 0, len(amp))
    return (c[hi] - c[lo]) / (hi - lo)


def analyse_group(t, y):
    T = t.max() - t.min()
    cad = float(np.median(np.diff(t)))
    nyq = 0.5 / cad
    fmax = min(0.98 * nyq, FMAX_CAP)
    df = 1.0 / (5 * T)
    freq = np.arange(FMIN, fmax, df)
    res = y.copy()
    fs = []
    mask = np.zeros(len(freq), bool)
    for _ in range(MAXF):
        a = amp_spectrum(t, res, freq)
        # 振幅ではなく S/N が最大のピークを取る（低周波の雑音で止まって高周波を取りこぼさないため）
        snr_spec = np.where(mask, 0, a / local_mean_spectrum(a, df))
        k = int(np.argmax(snr_spec))
        if snr_spec[k] < SNR_STOP:
            break
        # 放物線でピークを細かく
        if 0 < k < len(freq) - 1:
            y0, y1, y2 = a[k - 1], a[k], a[k + 1]
            den = y0 - 2 * y1 + y2
            fk = freq[k] + (0.5 * (y0 - y2) / den * df if den != 0 else 0)
        else:
            fk = freq[k]
        fs.append(float(fk))
        mask |= np.abs(freq - fk) <= 1.5 / T
        X = design(t, fs)
        c, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ c
    a = amp_spectrum(t, res, freq)
    out = []
    if fs:
        X = design(t, fs)
        c, *_ = np.linalg.lstsq(X, y, rcond=None)
        for i, f in enumerate(fs):
            amp = float(np.hypot(c[1 + 2 * i], c[2 + 2 * i]))
            snr = amp / local_mean(a, freq, f)
            if snr >= SNR_STOP:
                out.append((f, amp * 1e3, snr))
    lim = {}
    for lo, hi, name in ((FMIN, 5, "0.4-5"), (5, 24, "5-24"), (24, fmax, "24-max")):
        w = (freq >= lo) & (freq < hi)
        lim[name] = round(4 * float(np.mean(a[w])) * 1e3, 3) if w.sum() > 10 else None
    return {"T": float(T), "N": len(t), "cad_min": cad * 1440, "fmax": float(fmax), "freqs": out,
            "limits_ppt": lim, "rms_ppt": float(np.std(res) * 1e3)}


def process_star(row):
    """1 星の処理（別プロセスで動く）。"""
    warnings.filterwarnings("ignore")
    import lightkurve as lk
    sid = int(row["GaiaDR3"])
    rec = {"source_id": sid, "Prob": float(row["Prob"]), "Gmag": float(row["Gmag"]), "BP_RP": float(row["BP-RP"])}
    try:
        sr = lk.search_lightcurve(f"{row['RA_ICRS']} {row['DE_ICRS']}", radius=10, mission="TESS", author="QLP")
        if not len(sr):
            rec["status"] = "no_qlp"
            return rec, []
        tab = sr.table
        dist = np.asarray(tab["distance"], float)
        tics = np.asarray([str(x) for x in tab["target_name"]])
        best_tic = tics[int(np.argmin(dist))]
        rec.update({"tic": best_tic, "tic_dist_arcsec": round(float(dist.min()), 2),
                    "n_tic_within_10arcsec": int(len(set(tics)))})
        # 本星に QLP が無く、隣の星にだけある場合に取り違えないよう、2″ を超える TIC は使わない
        if dist.min() > TIC_MAX_ARCSEC:
            rec["status"] = "no_qlp_for_target"
            return rec, []
        idx_tic = [i for i in range(len(tab)) if tics[i] == best_tic]
        # セクターごとに 1 本（露出時間が複数あれば最短）
        pick = {}
        for i in idx_tic:
            sec = int(str(tab["mission"][i]).split()[-1])
            if sec not in pick or tab["exptime"][i] < tab["exptime"][pick[sec]]:
                pick[sec] = i
        secs = sorted(pick)
        lcs = sr[[pick[s] for s in secs]].download_all(download_dir=CACHE_DIR, flux_column="sap_flux")
        bysec = {}
        for l in lcs:
            sec = int(l.meta.get("SECTOR", 0))
            l = l[l.quality == 0].remove_nans()
            if len(l) < 100:
                continue
            t = np.asarray(l.time.value, float)
            y = np.asarray(l.flux.value, float)
            orb = np.asarray(l["orbitid"]) if "orbitid" in l.colnames else np.zeros(len(t))
            tt, yy = [], []
            for o in np.unique(orb):
                m = orb == o
                if m.sum() < 50:
                    continue
                to, yo = prep_orbit(t[m], y[m])
                tt.append(to); yy.append(yo)
            if tt:
                bysec[sec] = (np.concatenate(tt), np.concatenate(yy))
        if not bysec:
            rec["status"] = "no_good_data"
            return rec, []
        info, robust, rows = analyse_bysec(bysec, sid)
        rec.update(info)
        rec["_groups_rows"] = rows
        return rec, robust
    except Exception as e:
        rec["status"] = "error"
        rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        rec["traceback"] = traceback.format_exc()[-600:]
        return rec, []


def prep_orbit(t, y):
    """1 軌道ぶんの光度曲線を正規化し、3 日幅の移動中央値を引き（ハイパス）、5σ クリップする。"""
    from scipy.ndimage import median_filter
    yo = y / np.nanmedian(y) - 1
    dt = np.median(np.diff(t))
    yo = yo - median_filter(yo, size=max(3, int(round(HP_DAYS / dt)) | 1), mode="nearest")
    mad = 1.4826 * np.median(np.abs(yo - np.median(yo)))
    k = np.abs(yo - np.median(yo)) < 5 * mad
    return t[k], yo[k]


def analyse_bysec(bysec, sid):
    """セクターごとの (t, y)（前処理済み）から、組ごとのプリホワイトニングと組をまたいだ照合をする。
    QLP（04f）と TESScut 自前測光（04g）で共通に使う。"""
    if True:
        secs = sorted(bysec)
        groups, cur = [], [secs[0]]
        for s in secs[1:]:
            if GROUP_UNIT == "consecutive" and s == cur[-1] + 1:
                cur.append(s)
            else:
                groups.append(cur); cur = [s]
        groups.append(cur)
        rows, gres = [], {}
        for g in groups:
            t = np.concatenate([bysec[s][0] for s in g]); y = np.concatenate([bysec[s][1] for s in g])
            gname = "+".join(map(str, g))
            r = analyse_group(t, y)
            gres[gname] = r
            for f, a, snr in r["freqs"]:
                rows.append({"source_id": sid, "group": gname, "T_days": round(r["T"], 1), "freq": f, "amp_ppt": a, "snr": snr})
        # 組をまたいだ照合
        Tmed = float(np.median([r["T"] for r in gres.values()]))
        tol = 1.5 / Tmed
        fl = sorted(rows, key=lambda d: d["freq"])
        clusters, cur = [], []
        for d in fl:
            # 隣との差だけでなく、組の先頭からの幅も tol 以内に抑える（密集帯で鎖のようにつながるのを防ぐ）
            if cur and (d["freq"] - cur[-1]["freq"] > tol or d["freq"] - cur[0]["freq"] > tol):
                clusters.append(cur); cur = []
            cur.append(d)
        if cur:
            clusters.append(cur)
        robust = []
        for c in clusters:
            gs = {d["group"] for d in c}
            fmean = float(np.mean([d["freq"] for d in c]))
            elig = sum(1 for r in gres.values() if r["fmax"] > fmean)
            if len(gs) >= MIN_GROUPS:
                amps = [d["amp_ppt"] for d in c]
                # 組ごとの振幅が 4 倍以上ばらつくものは、近い周波数の当てはめが膨らんだ疑い（04d でも見た症状）
                unstable = max(amps) / max(min(amps), 1e-6) > 4
                robust.append({"source_id": sid, "freq": round(fmean, 5), "freq_std": round(float(np.std([d["freq"] for d in c])), 5),
                               "n_groups": len(gs), "n_eligible": elig, "unstable_amp": bool(unstable),
                               "amp_ppt_median": round(float(np.median([d["amp_ppt"] for d in c])), 3),
                               "amp_ppt_min": round(float(min(d["amp_ppt"] for d in c)), 3),
                               "amp_ppt_max": round(float(max(d["amp_ppt"] for d in c)), 3)})
        robust.sort(key=lambda d: (d["unstable_amp"], -d["amp_ppt_median"]))
        n_unstable = sum(d["unstable_amp"] for d in robust)
        stable = [d for d in robust if not d["unstable_amp"]]
        lims = {b: [r["limits_ppt"][b] for r in gres.values() if r["limits_ppt"].get(b) is not None] for b in ("0.4-5", "5-24", "24-max")}
        info = {"status": "ok", "group_unit": GROUP_UNIT, "sectors": "+".join(map(str, secs)), "n_sectors": len(secs),
                    "groups": ";".join(gres), "n_groups": len(gres),
                    "n_groups_above_24": sum(1 for r in gres.values() if r["fmax"] > 24),
                    "n_robust": len(stable), "n_robust_unstable_amp": n_unstable,
                    "top_freqs": ";".join(f"{d['freq']:.4f}({d['amp_ppt_median']:.2f}ppt,{d['n_groups']}/{d['n_eligible']})" for d in stable[:6]),
                    "max_amp_ppt": stable[0]["amp_ppt_median"] if stable else None,
                    "best_limit_0.4-5_ppt": min(lims["0.4-5"]) if lims["0.4-5"] else None,
                    "best_limit_5-24_ppt": min(lims["5-24"]) if lims["5-24"] else None,
                    "best_limit_24-max_ppt": min(lims["24-max"]) if lims["24-max"] else None,
                    "match_tol_c/d": round(tol, 5)}
        rows = [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in d.items()} for d in rows]
        return info, robust, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cluster")
    ap.add_argument("--pmin", type=float, default=0.5)
    ap.add_argument("--gmax", type=float, default=15.5)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--ids", nargs="*", type=int)
    ap.add_argument("--tag", default="")
    ap.add_argument("--group-unit", choices=["consecutive", "sector"], default="consecutive")
    a = ap.parse_args()
    global GROUP_UNIT
    GROUP_UNIT = a.group_unit
    os.environ["TESS_GROUP_UNIT"] = a.group_unit
    cl = a.cluster
    stem = f"results/{cl}_tess_census{a.tag}"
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
    done = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                if d["rec"].get("status") != "error":
                    done[d["rec"]["source_id"]] = d
    todo = [r for _, r in sel.iterrows() if int(r.GaiaDR3) not in done]
    log(f"{cl}: 対象 {len(sel)} 星（p≥{a.pmin}, G≤{a.gmax}）、済み {len(sel) - len(todo)}、これから {len(todo)}（{a.workers} 並列）")
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(process_star, r.to_dict()): int(r.GaiaDR3) for r in todo}
        for n, fu in enumerate(as_completed(futs), 1):
            rec, robust = fu.result()
            d = {"rec": rec, "robust": robust}
            done[rec["source_id"]] = d
            with cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
            log(f"[{n}/{len(todo)}] {rec['source_id']} G={rec['Gmag']:.2f} {rec.get('status')} "
                f"セクター {rec.get('n_sectors', 0)} 再現 {rec.get('n_robust', 0)} {rec.get('top_freqs', '')[:80]} {rec.get('error', '')}")

    # まとめ
    recs = [done[int(s)]["rec"] for s in sel.GaiaDR3 if int(s) in done]
    gro = [g for r in recs for g in r.pop("_groups_rows", [])]
    for r in recs:
        r.pop("traceback", None)
    df = pd.DataFrame(recs)
    fr = pd.DataFrame([x for s in sel.GaiaDR3 if int(s) in done for x in done[int(s)]["robust"]])
    crowd_path = Path(f"results/finalist_crowding_{cl}.csv")
    if crowd_path.exists():
        cr = pd.read_csv(crowd_path)[["GaiaDR3", "flux_ratio", "flux_ratio_21"]].rename(columns={"GaiaDR3": "source_id"})
        df = df.merge(cr, on="source_id", how="left")
        df["needs_tesscut"] = (df.get("n_robust", 0).fillna(0) > 0) & (df.flux_ratio_21 > 0.1)
    vari = Path(f"results/{cl}_literature_xmatch.csv")
    if vari.exists():
        v = pd.read_csv(vari)[["source_id", "dr3_flag", "dr3_class", "n_lit"]]
        df = df.merge(v, on="source_id", how="left")
    df.to_csv(f"{stem}.csv", index=False)
    fr.to_csv(f"{stem.replace('_census', '_freqs')}.csv", index=False)
    pd.DataFrame(gro).to_csv(f"{stem.replace('_census', '_groups')}.csv", index=False)

    # 視野全体で共通の周波数（多くの星に同じ周波数が出たら系統誤差を疑う）
    common = []
    if len(fr):
        ok = df[df.status == "ok"]
        n_ok = len(ok)
        fs = np.sort(fr.freq.values)
        for f0 in np.unique(np.round(fs, 2)):
            n = int(fr[np.abs(fr.freq - f0) <= 0.01].source_id.nunique())
            if n >= max(5, 0.05 * n_ok):
                common.append({"freq_c/d": float(f0), "n_stars": n})
    st = df.status.value_counts().to_dict()
    meta = {"cluster": cl, "pmin": a.pmin, "gmax": a.gmax, "n_selected": len(sel), "status_counts": st,
            "n_with_robust_freq": int((df.get("n_robust", pd.Series(dtype=float)).fillna(0) > 0).sum()),
            "n_robust_freqs_total": len(fr),
            "method": {"data": "TESS QLP sap_flux, quality==0", "highpass": f"{HP_DAYS} d moving median per orbit (signals with P >~2.5 d suppressed)",
                       "freq_range_c/d": [FMIN, f"min(0.98*Nyquist, {FMAX_CAP})"], "snr_stop": SNR_STOP,
                       "min_groups": MIN_GROUPS, "group_unit": GROUP_UNIT, "match_tol": "1.5/median(T_group)", "fit": "linear least squares at fixed peak frequencies"},
            "common_frequencies_suspect_systematic": common,
            "run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    Path(f"{stem}.meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"完了: {st}、再現した周波数のある星 {meta['n_with_robust_freq']}、視野共通の周波数 {common}")


if __name__ == "__main__":
    main()
