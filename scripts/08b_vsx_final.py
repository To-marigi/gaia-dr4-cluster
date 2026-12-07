"""手順8b（2026-12-07）: VSX 提出用 CSV の確定版（08 の出力から、ユーザーが決めた組を選んで、フォームに入れる形に並べる）。
提出そのものはユーザーが行う。台帳の分類は変えない。
使い方:
  VSX_DISCOVERER="（表記）" python scripts/08b_vsx_final.py     # 発見者名は環境変数で渡す（公開リポジトリに書かない）
入力: results/vsx_package/Collinder_463_vsx_submission.csv（08 の出力）
出力: results/vsx_package/Collinder_463_vsx_final.csv（1 星 1 行、フォームの欄の順）と _final.meta.json
決めたこと（2026-12-07、ユーザー確定）:
  - 周期・エポック: 組 2（全セクターの折り畳み: tess_fold_period_d / tess_fold_epoch_bjd_tdb）。534334957151722112 だけ組 1
    （tess_period_d / epoch_max_bjd_tdb）。周期の誤差の欄は空欄。
  - V は空欄。最大（明るい側）の欄は Gaia DR3 の平均 G（帯域 G）。最小の欄は振幅（「最小は振幅」の印）で、帯域は TESS。
    振幅はモデル幅（多周期の星は全周波数のモデル tess_multifreq_model_ptp_ppt、他は主成分のモデル tess_model_ptp_ppt。
    534354409061667072 と 534451647121364608 は 2 つがほぼ同じなので全周波数の方に揃える）。
    ppt から等級: Δm = 2.5 log10((1 + p/2) / (1 − p/2))、p = 両振幅（相対フラックス）。
  - 型は 8 星とも確定（2026-12-07）。534451647121364608 は ROT:。534269093831472640 は提案の GDOR: から DSCT+GDOR: に変えた（7.67 c/d の成分が残るため、ユーザーの判断）。ほかは提案どおり。
  - エポックは VSX が HJD で持つ（検索で確認、公式のフォームでは未確認）ので、BJD_TDB から HJD（UTC）に直した値も出す。
    地心での時刻を BJD − 太陽系重心への光の時間（1 回反復）で出し、そこに太陽中心への光の時間を足し、時刻系を UTC にする。
"""
import os, json, datetime
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation
import astropy.units as u

SRC = Path("results/vsx_package/Collinder_463_vsx_submission.csv")
OUT = Path("results/vsx_package/Collinder_463_vsx_final.csv")
GROUP1 = {"534334957151722112"}
TYPES = {  # (型, 状態, 根拠)。proposed はユーザーの確認待ち
    "534451647121364608": ("ROT:", "confirmed", "P=2.28 d non-sinusoidal (sharp max, flat min) in both TESS and Gaia; no unequal minima expected for ELL"),
    "534296341103901824": ("DSCT", "confirmed", "17.47, 31.65, 16.43, 16.14 c/d"),
    "534334957151722112": ("DSCT", "confirmed", "30.43 c/d (above 30-min Nyquist; seen only in 200-s/10-min sectors), plus 13-20 c/d"),
    "534369802224109568": ("DSCT+GDOR:", "confirmed", "several 2.5-4.1 c/d plus 20.26 c/d"),
    "534355233695381632": ("DSCT+GDOR:", "confirmed", "2.87-3.27 c/d group plus 10.42, 11.55 c/d; Gaia DR4 class SOLARLIKE"),
    "534269093831472640": ("DSCT+GDOR:", "confirmed", "3.279 and 3.158 c/d of similar amplitude, 6.556 c/d near 2x3.279, 7.674 c/d component"),
    "534294210800172160": ("GDOR:", "confirmed", "1.069 and 1.203 c/d, 4.95 c/d; Gaia DR4 class SOLARLIKE (ROT possible)"),
    "534354409061667072": ("ROT:", "confirmed", "single 3.12 c/d sinusoid; Gaia DR4 class SOLARLIKE"),
}
MULTI_SAME = {"534354409061667072", "534451647121364608"}


def bjd_tdb_to_hjd_utc(bjd, ra, dec):
    c = SkyCoord(ra * u.deg, dec * u.deg)
    geo = EarthLocation.from_geocentric(0, 0, 0, unit=u.m)
    t = Time(bjd, format="jd", scale="tdb", location=geo)
    tg = t - t.light_travel_time(c, kind="barycentric")
    tg = t - tg.light_travel_time(c, kind="barycentric")
    h = tg + tg.light_travel_time(c, kind="heliocentric")
    return float(h.utc.jd)


d = pd.read_csv(SRC, dtype=str, encoding="utf-8-sig")
rows = []
for r in d.itertuples():
    sid = r.gaia_dr3_source_id
    g1 = sid in GROUP1
    P = float(r.tess_period_d if g1 else r.tess_fold_period_d)
    E = float(r.epoch_max_bjd_tdb if g1 else r.tess_fold_epoch_bjd_tdb)
    ra, dec = float(r.ra_j2000_deg), float(r.dec_j2000_deg)
    p = float(r.tess_multifreq_model_ptp_ppt) / 1e3
    dm = 2.5 * np.log10((1 + p / 2) / (1 - p / 2))
    typ, tst, why = TYPES[sid]
    c = SkyCoord(ra * u.deg, dec * u.deg)
    others = str(r.tess_other_freqs) if str(r.tess_other_freqs) != "nan" else ""
    remark = (f"Member of open cluster Collinder 463 (Hunt & Reffert 2023). Variability found in TESS QLP light curves "
              f"(sectors as in attached file); signal attributed to this star with TESScut pixel-level analysis. "
              f"Frequency {1 / P:.5f} c/d, TESS semi-amplitude {float(r.tess_amp_ppt):.2f} ppt (3-d high-pass"
              + ("; 7.2-9.7 ppt depending on detrending window" if sid == "534451647121364608" else "") + ")"
              + (f"; other frequencies: {others}" if others else "") + ". "
              f"Range given as peak-to-peak of the {'multi-frequency' if sid not in MULTI_SAME else 'harmonic'} model in the TESS band "
              f"({float(r.tess_multifreq_model_ptp_ppt):.1f} ppt), not corrected for dilution. "
              f"Confirmed in Gaia DR4 epoch photometry: same frequency ({float(r.dr4_epoch_freq_cd):.5f} c/d) with "
              f"G semi-amplitude {float(r.dr4_epoch_amp_ppt):.2f}+-{float(r.dr4_epoch_amp_err_ppt):.2f} ppt; "
              f"Gaia DR4 phot_variable_flag = {r.dr4_phot_variable_flag}"
              + (f" (best class {r.dr4_best_class})" if str(r.dr4_best_class) != "nan" else "") + ". "
              + ("Period from 04f per-group mean (all-sector fold differs from Gaia by 0.002 c/d; possible cycle-count error). "
                 if g1 else "Period from all-sector TESS fold; agrees with independent Gaia DR4 frequency within 1e-4 c/d. ")
              + "Period uncertainty left blank (seasonal scatter exceeds formal errors).")
    rows.append({
        "name": f"Gaia DR3 {sid}", "other_names": f"{r.other_id}; TIC {r.tic}",
        "ra_j2000": c.ra.to_string(unit=u.hour, sep=" ", precision=2, pad=True),
        "dec_j2000": c.dec.to_string(unit=u.deg, sep=" ", precision=1, alwayssign=True, pad=True),
        "ra_deg": round(ra, 6), "dec_deg": round(dec, 6),
        "var_type": typ, "type_status": tst, "type_basis": why,
        "max_mag": round(float(r.mean_G_dr3), 3), "max_passband": "G",
        "min_is_amplitude": True, "min_mag_or_amplitude": round(dm, 4), "min_passband": "TESS",
        "period_d": round(P, 7) if P < 1 else round(P, 5), "period_uncertainty": "",
        "epoch_hjd_utc": round(bjd_tdb_to_hjd_utc(E, ra, dec), 5), "epoch_bjd_tdb": round(E, 5), "epoch_kind": "maximum",
        "ephemeris_set": "group1 (04f)" if g1 else "group2 (all-sector fold)",
        "discoverer": os.environ.get("VSX_DISCOVERER", ""),
        "remarks": remark,
        "attach_1_phase_plot": f"results/vsx_package/{r.fig}", "attach_2_data": f"results/vsx_package/{r.lc_tess}",
        "extra_data_gaia": f"results/vsx_package/{r.lc_gaia}",
    })
out = pd.DataFrame(rows)
out.to_csv(OUT, index=False, encoding="utf-8-sig")
Path(str(OUT).replace(".csv", ".meta.json")).write_text(json.dumps({
    "script": "08b_vsx_final.py", "run_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
    "source": str(SRC), "group1_stars": sorted(GROUP1), "amp_column": "tess_multifreq_model_ptp_ppt",
    "epoch_conversion": "BJD_TDB -> geocentric (minus barycentric ltt, 1 iteration) -> plus heliocentric ltt -> UTC"}, indent=1), encoding="utf-8")
pd.set_option("display.width", 250)
print(out.drop(columns=["remarks", "type_basis", "attach_1_phase_plot", "attach_2_data", "extra_data_gaia", "discoverer"]).to_string(index=False))
