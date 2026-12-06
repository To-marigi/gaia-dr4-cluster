# gaia-dr4-cluster

散開星団を 1 つ選び、所属星を全件チェックした変光星の台帳を作るプロジェクト。Gaia DR4（2026-12-02 公開）が出たら、その台帳と答え合わせをする。

天文の素人が、公開データと AI（Claude）を使って遊びで進めたもの。間違いを見つけたら Issue で教えてください。

## 何をしたか
- **練習台**：NGC 6811（Kepler の視野。答えがわかっている星団で手順を確かめた）
- **本番**：Collinder 463（距離 約 845 pc、年齢 約 1.5 億年。変光星の全件調査が見当たらない星団）
- 所属星は Hunt & Reffert 2023（VizieR J/A+A/673/A114）。周期は TESS（練習台は Kepler も）、変光の判定は Gaia DR3 と比べる。

## 結果（Collinder 463、2026-11-29 時点）
「Hunt & Reffert 2023 で所属確率 p≥0.5 かつ G≤15.5 の 246 星のうち、TESS QLP の光度曲線がある 162 星（実効的な等級の限界 G≈14）をすべて調べた。」

| 分類 | 星数 |
|---|---|
| 検出限界より大きな変光なし | 80 |
| 本星の変光と確認（TESScut で帰属を確認） | 43 |
| 隣の星からの光の混入 | 20 |
| 帰属を決められず | 14 |
| 低確度（0.5 c/d 未満の周波数だけ） | 5 |
| QLP の光度曲線なし（TESS では未確認） | 84 |

- Gaia DR3 で判定なし（NOT_AVAILABLE）だった星のうち 38 星に、本星から来ていると確かめた TESS の変光がある。SIMBAD・VSX・ZTF・ASAS-SN・TESS の主な変光星カタログには、変光星として載っていない（`results/Collinder_463_new_variable_candidates.csv`）。照合先は限られるので、新発見とはまだ言っていない。
- 詳しい経緯と数字は `notes/Collinder_463_known_variables.md`（【最終】の節）。

## 再現の手順
各スクリプトの冒頭に、使い方・方法・限界を書いてある。出力の件数や取得日時は `*.meta.json` に残る。

### 1〜3. 所属星・Gaia DR3・文献
```
python scripts/01_fetch_members.py Collinder_463 0          # 所属星（全確率）。p≥0.5 だけなら 0.5
python scripts/02_crossmatch_vari.py data/Collinder_463_members_p0.0.csv      # Gaia DR3 の変光フラグ・分類
python scripts/03_literature_xmatch.py results/Collinder_463_members_p0.0_dr3vari.csv data/Collinder_463_members_p0.0.csv   # 既知の変光星カタログ
```
- 03 の照合先は星団で切り替わる（NGC 6811 は Kepler 系のカタログ、それ以外は VSX・ZTF・ASAS-SN）。

### 4. TESS（練習台では Kepler も）
| スクリプト | 中身 |
|---|---|
| `04_kepler_periods.py` | 練習台：Kepler で既知の周期を再現 |
| `04b_tess_check.py` | 1 星の TESS QLP 光度曲線と周期 |
| `04c_tesscut_localize.py` | TESScut の画素ごとの振幅マップで、信号がどの星から来ているか（1 周波数） |
| `04d_multifreq.py` | 1 星の多周波数解析（連続セクターの組ごと、3 組以上で再現したものを採用） |
| `04e_hf_limits.py` | 24 c/d〜ナイキスト周波数の探索と検出限界 |
| `04f_tess_census.py` | 星団の所属星全員の一括解析（QLP） |
| `04g_tesscut_census.py` | QLP のない星の自前測光（拡張フェーズ用、本番の母数には入れない。84 星中 22 星で再現した周波数あり、帰属は未確認） |
| `04h_tesscut_attribution.py` | 検出のあった星全員の帰属判定（TESScut の重心、2 セクター） |
| `04i_census_summary.py` | 最終集計（手作業・04h・04j の判定をまとめる） |
| `04j_prf_localize.py` | 帰属未定の星を、全セクターの星の像の当てはめで決め直す |
| `04k_weak_highpass.py` | ハイパスを弱めて、0.5 c/d 未満の信号を 1 星ずつ確かめ直す |
| `04m_chance_matches.py` | 「3 組以上で再現」が、関係のない星どうしの偶然の一致でどれくらい出るかの見積もり |
| `04n_unit_consistency.py` | 組の単位（連続したセクター／セクター）を変えたときに判定が一致するかの照合（NGC 2287） |
| `04l_prf_lowfreq.py` | 0.5 c/d 未満の信号の帰属を 04j と同じ像の当てはめで調べる（1 星ずつ、台帳は書き換えない） |

本番の流れ：
```
python scripts/04f_tess_census.py Collinder_463
python scripts/04h_tesscut_attribution.py Collinder_463
python scripts/04j_prf_localize.py Collinder_463
python scripts/04i_census_summary.py Collinder_463
```
- 手作業で確かめた帰属は `results/Collinder_463_tess_attribution.csv`（04i が優先して使う）。

### 5. 星団選びと下調べ
| スクリプト | 中身 |
|---|---|
| `05_select_clusters.py` | HR23 の星団表から候補を絞る（TESS のセクター数・混み・arXiv の件数など） |
| `05b_finalist_checks.py` | 最終候補の所属星ごとの混み具合と CMD |
| `05c_new_variable_check.py` | 帰属確認済みの変光が既存のカタログにないかの照合 |
| `05d_vsx_shortlist.py` | 05c の星を、VSX に報告する候補の段（A/B/C/保留）に分ける（報告は手作業） |
| `06_blog_figures.py` | ブログ用の図（CMD、光の混入の振幅マップ）→ `results/blog_figs/` |
| `07_gaia_epoch_fit.py` | TESS の周波数が Gaia 自身の時系列でも見えるか（DR3 で試作、DR4 で 43 星全部） |
| `02b_dr4_crossmatch.py` / `02c_dr4_vs_ledger.py` | DR4 の変光の判定を取って、台帳・DR3 と並べる |
| `06b_blog_figures_dr4.py` | ブログ DR4 編の図 4 枚 → `results/blog_figs/fig3〜6` |
| `07b_fetch_dr4_epochs.py` | 帰属確認済みの星の DR4 時系列を ESA の DataLink から取る |
| `08_vsx_package.py` | VSX 提出用の表・位相折り畳み図・光度曲線データ（8 星）→ `results/vsx_package/`（中身と値の出どころは同じ場所の README.md。提出はユーザーが行う） |

### 6. DR4（2026-12-02 公開、照合済み）
```
python scripts/02b_dr4_crossmatch.py --probe                                    # 表と列の一覧
python scripts/02b_dr4_crossmatch.py data/Collinder_463_members_p0.0.csv --service ARI
python scripts/02c_dr4_vs_ledger.py Collinder_463                               # 台帳・DR3 と並べる（VSX 候補表の in_dr4 も埋める）
python scripts/07b_fetch_dr4_epochs.py Collinder_463                            # 43 星の DR4 時系列（ESA DataLink）
python scripts/07_gaia_epoch_fit.py Collinder_463 --epoch-dir data/gaia_epoch_dr4 --tag _dr4_local --local-df 0.005
```
- 02b は ARI の TAP（`gaiadr4`）で、`dr3_neighbourhood` を使って DR3 → DR4 を対応づける。公開直後で混んでいたので、ID を区切って問い合わせ、区切りごとに `data/_dr4_query_cache/` に保存して再開できるようにしてある。
- 結果のまとめ（詳しくは `notes/Collinder_463_known_variables.md` の【DR4】）：
  - DR4 の変光の判定は VARIABLE／NON_VARIABLE／POSSIBLE の 3 値。台帳 246 星では 95／135／16。
  - TESS で帰属を確かめた 43 星：DR4 VARIABLE 10、POSSIBLE 5、NON_VARIABLE 28。VSX 候補の A の 4 星は全部 VARIABLE。
  - DR4 の時系列で TESS の周波数を確かめると、43 星中 11 星で一番強い周波数が見えた。DR4 が NON_VARIABLE とした星のうち 2 星（534269093831472640、534296341103901824）でも、Gaia 自身の時系列に TESS と同じ周波数がはっきり出た。
- 07 を DR4 の時系列に当てるときは `--local-df 0.005` を使う。TESS の周波数そのものでは、約 1950 日の期間で位相がずれて振幅が打ち消される（`_dr4` はその比較用に残している）。

## 方針と限界
- 推測で書いた部分は notes で「推測」と明記している。
- 04f は 3 日幅の移動中央値でハイパスをかけているので、周期が約 2.5 日より長い変光（ゆっくりした自転など）は見ていない。
- 光の混入は、1 画素以内の混み具合だけでは見抜けない（約 2.5 画素＝53″ 離れた星から 26.8 ppt が届いていた例がある）。帰属はすべて TESScut で確かめている。
- 04j の星の像はガウス形の近似で、0.6 画素以内の星どうしは区別しない（未定にする）。

## データの出どころ
- 所属星：Hunt & Reffert 2023（VizieR、CDS が止まっていたので CfA のミラー vizier.cfa.harvard.edu）
- Gaia DR3：ARI Heidelberg の TAP（ESA のアーカイブが DR4 準備で止まっていたため）
- Gaia DR4：ARI Heidelberg の TAP（公開日は ESA の TAP が回数制限で使えなかった）。時系列は ESA の DataLink
- TESS：MAST（QLP の光度曲線、TESScut）。Kepler：MAST
- 文献・カタログ：VizieR、SIMBAD（CfA ミラー）、arXiv API

## ディレクトリ
- `scripts/` 手順のスクリプト
- `data/` 所属星のリスト（キャッシュは .gitignore で除外。スクリプトを回すと取り直す）
- `results/` 結果の表・まとめ・図（`results/step4_plots/`）
- `notes/` 経緯・判断・数字の記録

## セットアップ（Windows / Python 3.14 で確認）
```
pip install -r requirements.txt
```

## ライセンス
MIT（`LICENSE`）。ただし `data/` と `results/` の元になったカタログ・観測データ（Hunt & Reffert 2023、Gaia、TESS など）は、それぞれの提供元の条件に従う。使うときは元の論文やデータを引用してください。
