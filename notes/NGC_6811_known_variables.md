# NGC 6811 既知変光星の文献リストと Gaia DR3 との突き合わせ（手順3）

作成: 2026-11-28。数値はすべて `scripts/03_literature_xmatch.py` の実行結果（`results/NGC_6811_literature_xmatch.meta.json`）から。

## 母集団
- Hunt & Reffert 2023（J/A+A/673/A114）の NGC_6811 所属星：全 435 星、うち p≥0.5 が 205 星。
- Gaia DR3 変光情報は ARI Heidelberg TAP ミラー経由（ESA は DR4 準備で停止中）。

## 使った文献カタログ（VizieR、CfA ミラー経由）
照合：所属星の Gaia 座標（2016.0）を固有運動で J2000 に戻し、半径 2″ の最近傍。実際の照合距離は中央値 0.06″、最大 1.35″。

| key | VizieR | 内容 | 円内 | 所属星と一致（p≥0.5） |
|---|---|---|---:|---:|
| sandquist2016 | J/ApJ/831/11/field（Type=p のみ） | NGC 6811 field の脈動星（δ Sct, γ Dor, hybrid, SPB など） | 52 | 45（28） |
| curtis2019 | J/ApJ/879/49/table1 | NGC 6811 所属星の自転周期 | 170 | 160（97） |
| meibom2011 | J/ApJ/733/L9/table1 | NGC 6811 所属星の自転周期 | 71 | 66（48） |
| kebc | J/AJ/151/68/catalog | Kepler 食連星カタログ第3版 | 69 | 8（6） |
| mcquillan2014 | J/ApJS/211/24/table1 | Kepler 自転周期（視野全体） | 662 | 112（71） |
| santos2021 | J/ApJS/255/17/table1 | Kepler 自転周期（視野全体） | 921 | 127（84） |
| uytterhoeven2011 | J/A+A/534/A125/table3（stars 表と KIC でつないで座標付け） | Kepler A–F 星の δ Sct / γ Dor / hybrid 分類 | 24 | 17（9） |
| tkachenko2013 | J/A+A/556/A52/target | Kepler γ Dor 候補の分類 | 1 | 0（0） |
| vsx | B/vsx/vsx（Gaia 由来を除く） | AAVSO VSX 2026-10-18 版 | 2585 | 174（105） |
| vsx_gaia | B/vsx/vsx（名前が Gaia で始まる） | Gaia 由来の登録。DR3 と循環するので文献には数えない | 168 | 16（12） |
| debosscher2011 | J/A+A/529/A89/q1-class | Kepler Q1 全星の自動分類。全星に何らかの分類が付く（MISC 1440、ACT 407、BCEP 271 …）ので文献には数えず参考列 | 2351 | 140（80） |

- 「円内」は所属星全体を覆う円（中心 J2000 294.355, +46.368、半径約 41′）の中の件数。
- Curtis+2019 の Gaia DR2 ID は、一致した 160 星のうち 156 星で DR3 の source_id と同じ（残り 4 は DR2→DR3 で ID が変わったものとみられる。推測）。

### Sandquist+2016 の注記コード（確認済み）
arXiv:1608.03917v1 の Table 9 脚注で確認した。括弧内のコードは、その星を先に変光星と同定した文献。

| コード | 文献 | 照合に入れたか |
|---|---|---|
| vC | van Cauteren+2005, CoAst 146, 21（地上 δ Sct 探索） | 入れていない（VizieR 未確認） |
| L | Luo+2009, NewA 14, 584（地上） | 入れていない（VizieR 未確認） |
| U | Uytterhoeven+2011, A&A 534, A125（Kepler） | 入れた（uytterhoeven2011） |
| D | Debosscher+2011, A&A 529, A89（Kepler Q1 自動分類） | 参考列として入れた（debosscher2011） |
| B | Balona+2011, MNRAS 413, 2403（Kepler） | 入れていない（CfA ミラーに表なし） |
| T | Tkachenko+2013, A&A 556, A52（Kepler γ Dor） | 入れた（tkachenko2013、円内の1星は所属星でない） |

これらの文献で同定された星のうち Sandquist+2016 に載っているものは、sandquist2016 経由で拾えている。

### 訂正
初版で「Debosscher+2013（A&A 556, A56）= NGC 6811 の γ Dor / δ Sct 探索」と書いたのは誤り（記憶違い）。A&A 556, A56 は単独星 KIC 11285625 の論文。正しくは上表の Debosscher+2011。

### まだ入れていない文献
- van Cauteren+2005、Luo+2009（地上観測）、Balona+2011。ただし同定された星は Sandquist+2016 の表で概ね拾えている（推測：Sandquist の表は明るい脈動星に限られるので、暗い星は漏れうる）。

## 結果（p≥0.5 の 205 星）

| | 文献に載っている | 文献にない |
|---|---:|---:|
| **DR3 で VARIABLE** | 49 | **3** |
| **DR3 で NOT_AVAILABLE** | 107 | 46 |

（全 435 星では順に 75 / 7 / 189 / 164）

### DR3 だけが変光と言っている星（p≥0.5 で 3 星）
いずれも DR3 分類 DSCT|GDOR|SXPHE、G≈13.2–13.4、BP−RP≈0.55–0.62（星団の A–F 型帯）。文献側は VSX の Gaia 由来登録しかない。手順4で Kepler 光度曲線を見る第一候補。

| source_id | Prob | G | BP−RP |
|---|---:|---:|---:|
| 2128134377957523072 | 0.636 | 13.37 | 0.578 |
| 2128132007135507456 | 0.525 | 13.39 | 0.617 |
| 2128110669737395200 | 0.626 | 13.20 | 0.548 |

追加確認（2026-11-28）：3 星とも Uytterhoeven+2011、Tkachenko+2013、Debosscher+2011（Kepler Q1 全星の自動分類）のどれにも載っていない。Debosscher の表は Q1 に観測された星しか含まないので、Q1 で観測されていない可能性がある。Kepler で観測されたかどうかは、手順4で lightkurve を使って確かめる。

p<0.5 では他に 4 星（DSCT|GDOR|SXPHE 2、SOLAR_LIKE 2）。このうち 2 星は Debosscher+2011 に載っている：2128152000202526592（p=0.49、KIC 9896743、GDOR、pV1=0.96）と 2128073625637956864（p=0.33、KIC 9653450、BCEP、pV1=0.98。主周波数 15.5 /d で、A–F 型の色なので実体は δ Sct とみられる。推測）。

### Debosscher+2011 の分類と DR3 分類（p≥0.5、両方に分類がある 28 星）
- DR3 SOLAR_LIKE 12 星 → D11 では ROT 10、ACT 2（整合）。
- DR3 ECL 1 星 → D11 でも ECL。
- DR3 DSCT|GDOR|SXPHE 15 星 → D11 では DSCUT 4、GDOR 2、SPB 2、BCEP 2、MISC 5。A–F 型の脈動星が SPB・BCEP（B 型の脈動星の分類名）にされているのは、D11 の自動分類の限界とみられる（推測）。
- 「どちらにも載っていない」46 星のうち 14 星は D11 に MISC で載っている。

### 文献にあるが DR3 で変光フラグなし（p≥0.5 で 107 星）
- 内訳（重複あり）：curtis2019 71、vsx 65、santos2021 55、mcquillan2014 45、meibom2011 27、sandquist2016 13、kebc 5。
- 大半は自転変光（振幅が小さく、Gaia の数十回の測光では拾いにくいとみられる。推測）。
- 食連星の取りこぼしが目立つ：Kepler 食連星（KEBC）の所属星 p≥0.5 は 6 星で、DR3 が ECL と分類したのは KIC 9654476 の 1 星だけ。KIC 9777062（Sandquist+2016 の主題の食連星、P=19.23 d）も DR3 では NOT_AVAILABLE。長周期・浅い食は Gaia のサンプリングで外れやすいとみられる（推測）。

### DR3 分類と文献の一致（p≥0.5、DR3 VARIABLE の 52 星）
- SOLAR_LIKE 24：全星が文献あり（自転周期カタログ）。
- DSCT|GDOR|SXPHE 24：21 星が文献あり、3 星が上の「DR3 のみ」。Sandquist+2016 の脈動星と重なる 15 星は、文献でも δ Sct 7、γ Dor 8。
- RS 3、ECL 1：全星が文献あり。

### どちらにも載っていない星（p≥0.5 で 46 星）
- G≤13 が 18 星、G>17 が 14 星。明るい側は Kepler の飽和や高温星で自転周期が出ないもの、暗い側は Kepler 対象外や測光精度の限界とみられる（推測）。
- 「変光していない」ことの確認ではない。手順4で Kepler/TESS の光度曲線を当てる対象。

## 星団専用の文献にあるが HR23 所属星と一致しない星（22 星）
`results/NGC_6811_literature_unmatched.csv`。最寄り所属星から 16″ 以上離れているので照合の失敗ではなく、所属判定の違い（HR23 で非所属）。内訳：sandquist2016 7、curtis2019 10、meibom2011 5。

## 出力ファイル
- `results/NGC_6811_literature_xmatch.csv`：所属星 435 行。文献ごとの一致（True/False）、ID、種類、周期、照合距離、KIC、`n_lit`（vsx_gaia を除いた一致文献数）。
- `results/NGC_6811_literature_xmatch.meta.json`：カタログ・照合半径・件数・集計。
- `results/NGC_6811_literature_unmatched.csv`。
