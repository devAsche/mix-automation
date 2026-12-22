# MIX Automation v11 — T3 Code 引継ぎ資料（2026-12-19）

本資料は、Antigravity（Gemini 4 Neon）で設計・実装・3 曲ブラインド検証まで進めた新エンジン **`v11`（Ear-Grounded Dynamic-Chain Clean Core）** を、**T3 Code** へシームレスに引き継ぐための最新エントリードキュメントです。

最初に必ず以下の 3 ファイルを順に読んでください。
1. [`GEMINI.md`](../GEMINI.md) — プロジェクト全体の不変条件・ローカル実機環境・VST3/Studio One 規約
2. [`docs/V11_ARCHITECTURE_AND_CONTEXT.md`](./V11_ARCHITECTURE_AND_CONTEXT.md) — なぜ v9/v10 を捨てて v11 を白紙設計したかの文脈、ユーザーからの 5 つの反論と設計憲法、OSS 調査結果
3. **本ファイル（`docs/HANDOVER_T3_CODE_V11.md`）** — 2026-12-19 時点の現行実装到達点・3 曲 12 ラウンド＋`v11.1` ブラインド検証の実測データ
4. **[`docs/V11_2_ARCHITECTURE_DESIGN.md`](./V11_2_ARCHITECTURE_DESIGN.md)** — **`v11.1` ブラインド検証結果を受けて策定した次期 `v11.2` 恒久アーキテクチャ設計書（次に実装を進める際のマスター仕様書）**

---

## 1. リポジトリ・ブランチ・未コミット状態の注意点

- **リポジトリ**: `https://github.com/devAsche/mix-automation`
- **作業ブランチ**: `gemini/v9-perceptual-closed-loop`（origin 同期済み）
- **最新 `v11` コミット履歴**:
  - `9268946` — `v11` 初版（音響診断・拡散音場・4 キュー距離感・動的チェーンプランナー・実機 VST3 実行・Pairwise GP・Studio One 5.5 書き出し）
  - `eaa255c` — 高音キーでの 460Hz こもり誤ブースト解消＋コンプ出力レンジ拡張
  - `f2298b7` — 複数曲 Round 1 汎用化対決＋探索コントラスト拡大
  - `0b3d801` — K-LUFS＋中域マージン合成配置基準＋アクティブ区間限定オートメーション中央値
  - `2fb846b` — 複数曲条件付き RBF アンカー予測モデル＋2 曲確認済み空間ベースライン底上げ
  - `bb4eabb` — サビ単独録音対応（`p99.5`＋定常ノイズ床検出）＋Web Audio API サンプル同期コンソール刷新
  - `bb3d14d` — Stage 1: 計測基盤拡充（`onset_ratio_hf/bb`・`chain_onset_gain_*`・YIN-lite `F0_p5`・`fx_sum` 直接計測ウェット／休符分離、音声変化なし）
  - `30121e8` — Stage 2: 完全可逆スイッチ `V11FeatureFlags`（`--legacy-v11` 等）＋アンカー `planner_version`/`space_baseline_version` 非破壊整合
  - `303eec6` — Stage 3: F0 連動 HPF（`clip(0.75 * F0_p5, 70, 160)` Hz）＋超低域ランブル時 `24 dB/oct` スロープ適応
  - `ccf5553` — Stage 4: Post-EQ `Persistent Q` 動的バンド（優先度 1 動的上中域・優先度 2 動的低中域＋芯保護／不採用フォールバック）＋2 段 `comp_1` の BB オンセット基準化
  - `c8ee0e7` — Stage 4.5: 実機 `Persistent Q` スイープ結果に基づく物理チューニング（`hf_onset` を 4.4–5.6 kHz 帯へ移行、`lowmid_boom` のハード寄りニー＋静かな語尾中央値保護）
- **【重要】ワーキングツリーに残っている未コミット変更について**:
  - `src/mix_automation/v9/{chain,config,dsp,engine,macro_polish,perceptual_controller}.py` には、v11 開始前にユーザーが却下した `v9.17.0` 実験の未コミット差分がそのまま残っている。**破壊的コマンド禁止の原則により勝手に `git checkout` していない。** ユーザーの事前確認なしにこれらを巻き戻したり、`v11` コミットへ混ぜたりしないこと。
  - `v11` は `src/mix_automation/v11/` に完全独立しており、`v9/` の未コミット状態に影響されず動作する（`v9/s1_export.py`, `v9/s1_automation.py`, `v9/plugin_slots.py` の安定した出力インフラのみ再利用）。

---

## 2. 現在の実装構成（`src/mix_automation/v11/`）

| ファイル | 役割 |
| :--- | :--- |
| `src/mix_automation/v11/models.py` | 8 次元マクロ意図 `V11MacroIntent`、学習可能距離感重み `DistanceCueWeights`、診断・プラン・テレメトリのデータモデル |
| `src/mix_automation/v11/analyzer.py` | 生ボーカル 6 曲実測中央値ベースの歌唱母音 LTASS 基準（双方向トーン目標）、`p99.5`＋定常ノイズ床検出、STFT クロススペクトル拡散音場分離＋`blind_rt60`＋`space_confidence`、4 キュー聴覚距離感メーター |
| `src/mix_automation/v11/planner.py` | 診断結果からの動的プラグイン選定（1〜3 段コンプ、条件付きサチュレーション、Pre/Post EQ、`Soothe2`、`RX 10 De-ess`、拡散音場連動の空間選定）。オケダッキングはボーカル単体主義のためデフォルト OFF |
| `src/mix_automation/v11/dsp_core.py` | セッション内安全キャッシュ `PluginPool`（`phoenix_verb` / `vocal_doubler` / `persistent_q` は実機バグ回避のため毎回新規ロード）、歌唱音節 100ms P90-P10 出力較正、K-LUFS＋中域合成配置、アクティブ区間限定 `±3.0 dB` / `<=1.2 dB/s` 距離感オートメーション |
| `src/mix_automation/v11/engine.py` | フル尺／代表 36 秒スライス（サビ単独録音対応）実行、複数曲 RBF カーネル条件付きアンカー予測（`predict_intent_from_anchors`）、Studio One 5.5 ネイティブ `.song` 書き出し（`write_live_song` + `check_song_v9` 検証、既存 `.song` を上書きしない自動連番保護） |
| `src/mix_automation/v11/preference_bo.py` | Laplace 近似 Bradley-Terry `PairwiseGP`、距離感キュー重み更新、複数曲アンカーバンク管理（`profiles/v11_user_preferences.json`）、Web Audio API メモリ展開・12ms クリックレス切替・波形クリックシーク対応ブラインド試聴コンソール |
| `src/mix_automation/cli.py` | `v11-diagnose`, `v11-mix`, `v11-ab-start`, `v11-ab-record` コマンド |
| `tests/test_v11_core.py` | 5 原則・複数曲条件付き予測・サビ単独録音検出を検証する単体テスト 7 件（全通過、`ruff` 0 件） |

---

## 3. 3 曲 × 4 ラウンド（計 12 回）のブラインド耳アンカー結果

全履歴は `data/v11_ab_sessions/<曲名>/session_state.json`、統合アンカーバンクは `profiles/v11_user_preferences.json` に保存済み。

| 曲名 | ジャンル／音響特徴 | 動的選定チェーン | 4R 後の耳アンカー要点 | ユーザー聴感の到達点・所見 |
| :--- | :--- | :--- | :--- | :--- |
| **`snow mile`** | 暖かいバンド (`density=0.58`, `tilt=-5.32`, `BPM=143`) | 3 段 (`RComp`→`LA-2A`→`Bus VCA`), `SlickEQ`, `PhoenixVerb`+`R2`+`H-Delay` | `depth=-1.44`, `comp=1.00`, `warmth=+0.36`, `dist_lock=0.89` (`k_vi_lu ≈ -2.57 LU`, `dryness=+8.5 dB`) | 「もう一旦いいかも、**手直しできるレベルに近づいた**」。460Hz 誤ブースト修正後は良好。アタックが少し刺さる・空間がやや乾き気味。 |
| **`エバ`** | 高密度ロック壁 (`density=0.95`, `tilt=-5.80`, `BPM=141`) | 3 段 (`CLA-76`→`LA-2A`→`Bus VCA`), `Saturation Knob`, `PhoenixVerb`+`R2`+`H-Delay` | `depth=+0.52`, `comp=0.21`, `warmth=+0.28`, `presence=+0.46`, `dist_lock=0.71` (`-1.05 LU` 僅か埋もれ / `+0.46 LU` 浮き始め → 最適 `-0.3 LU` 付近, `dryness=+8.1 dB`) | ユーザー手直し版（`+0.04 LU`）と ±0.3 dB 以内で下限・上限を正確に挟み込み。空間がやや乾き気味。 |
| **`demon's shot`** *(サビ単独録音)* | 明るい現代エレクトロ (`density=0.96`, `tilt=-3.73`, `BPM=126`, `75.0–111.25s`) | 2 段 (`RComp`→`CLA-3A`, Bus VCA 省略), `Saturation Knob`, `Soothe2`, `PhoenixVerb`+`R2(5.9kHz)`+`kHs Dual Delay` | `depth=+0.05`, `comp=0.49`, `warmth=+0.53`, `presence=+0.35`, `sat=+0.53`, `dist_lock=0.86` (`-0.42 LU` 好み / `+0.55 LU` 浮く, `dryness=+5.54 dB`) | 初回から「思ったよりマシでびっくり」、空間馴染み良好（`+5.5〜+6.0 dB` がスイートスポット）。ただし低中域のボワっと感と、アタックで距離が近く感じられる課題が残存。 |

学習済み距離感キュー重み（12 比較後）:
`mid_margin=0.4218`, `hf_forward=0.2373`, `micro_instability=0.1859`, `spatial_dryness=0.1549`

---

## 4. 3 曲横断で証明された「次の構造改修（Outer Loop）」優先順位

**絶対に 1 曲向けの対症療法はせず**、3 曲横断で再現した以下の構造課題から順に手を入れるのが最も効果的です。

### 優先度 1：【3 曲すべてで再現】語頭アタックの飛び出しによる「近さ・浮き」の構造解消
- **現象**: `snow mile`（アタックが刺さる）、`エバ`（アタックで浮く）、`demon's shot`（距離自体は好みだがアタック部分で近さが強調される、`hf_forward = +4.82 dB`）の **全 3 曲で独立に再現**。
- **物理原因**: 2 段構成の `comp_1`（`RComp` アタック `5.0 ms`）や光学コンプ（`LA-2A`/`CLA-3A` 約 `10 ms`）では最初の `1〜5 ms` の子音アタックが素通りしてしまい、母音本体は奥にあるのに語頭だけ耳元へ飛び出す。
- **改修案**:
  - 静的 HF カットではなく、ダイナミクス側で解決する（ユーザー哲学の徹底）。
  - `comp_1` のピークキャッチ段のアタック時間・レシオをボーカルの 10ms 語頭トランジェント比（`attack_crest`）に応じて高速側（`0.5〜2.0 ms`）へ適応制御するか、後段に透過的なピーク丸め（`kHs Limiter` 軽微 `1〜1.5 dB` または `Persistent Q` の高速 1.5ms ダイナミック・アッパーミッド帯域）を診断に応じて動的採用する。

### 優先度 2：【`demon's shot`・録音差で顕在化】低中域「ボワボワ感」の動的制御
- **現象**: `demon's shot` の生録音は `chest_prox +10.8 dB` / `box_lowmid +4.4 dB` と低中域が膨らんでおり、静的 Pre-EQ カット（上限 `-3.5 dB`）だけではボワっと感が残って「数値以上に距離が近く感じる」。一方で静的に削りすぎると声の芯が痩せて壊れる（ユーザー指摘）。
- **改修案**: 静的カットを深くするのではなく、`Persistent Q` の **動的バンド（`dynamic=True`, 200–480 Hz 付近）** を `prox_dev` / `box_dev` が大きい録音時のみ動的に有効化し、大きく膨らむ瞬間だけ抑えて静かな語尾の温かみは守る。

### 優先度 3：【3 曲比較で定量化完了】空間の明るさ（LPF）連動のウェット量補正
- **現象**: 暖かい空間（`snow mile`/`エバ`, LPF 3.3–4.1 kHz）では `spatial_dryness = +8.0〜+8.5 dB` で「乾き気味」、明るい空間（`demon's shot`, LPF 5.9 kHz）では `+5.5〜+6.0 dB` で「自然」、`+4.0 dB` で「やや過剰」と、3 曲でスイートスポットが **`+5.5〜+6.5 dB`** にピタッと揃った。
- **改修案**: 明るいリバーブほど同じ dB でも耳に濡れて聞こえるため、`_plan_space` で `plate_lpf_hz` に連動した明るさ補正（例：LPF が高いほど `-1.0〜-1.5 dB/oct` だけ控えめ、低いほど少し足す）を入れることで、暖色系曲も明色系曲も初回から `+5.5〜+6.5 dB` に着地させる。

### 2026-12-19 `v11.1` 実装・3 曲直列実機検証結果（優先度 1〜3 完了状況）

- **完全可逆性の確保**: `V11FeatureFlags`（`models.py`）により、新機構（`f0_adaptive_hpf`, `dynamic_onset_tamer`, `dynamic_lowmid_tamer`, `onset_based_comp1_attack`, `space_anchor_version_align`）を個別に ON/OFF 可能。CLI では `--legacy-v11`（旧 `v11.0` 完全再現）、`--no-f0-hpf`、`--no-dyn-onset`、`--no-dyn-lowmid` を指定可能。`profiles/v11_user_preferences.json` は無断改変せず読み取り時の非破壊換算とした。
- **優先度 1・2（実装・実機検証済み）**:
  - 実機 `Persistent Q` プローブで `band_1_slope=24.0` および動的バンドの完全な帯域選択検出を確認。さらに実機スイープで 3.4 kHz 帯は母音シンギングフォルマントと重なるため `4.4–5.6 kHz`（`attack=0.8ms`, `release=30ms`, `ratio=5.0`, `knee=1.5`）へ配置し、語頭 3.5–8 kHz 減衰と母音 2–5 kHz 保護（選択比 `>= 1.4`）を二分探索較正する方式へ昇華。
  - `lowmid_boom` は F0 連動 HPF（`snow mile: 114.9Hz/18dB`, `エバ: 136.0Hz/18dB`, `demon's shot: 76.9Hz/24dB`）＋コンプ後 `post_eq` 動的バンド（`knee=1.5`, `ratio=4.5`）で実装。
- **優先度 3（実機検証により 3 重交絡を実証・LPF 係数導入を保留）**:
  - 旧 `snow mile`/`エバ`（`+8.0〜+8.5 dB`）は `2fb846b` 前の計測、`demon's shot`（`+5.5〜+6.0 dB`）は後の計測という時系列交絡に加え、Side 近似と `target_wet_ratio` 差が重なっていた。
  - 同一ベースライン＋`fx_sum` 直接計測（`wet_ratio_active_db`）で 3 曲を再測したところ、**`snow mile: -12.81 dB`、`エバ: -13.02 dB`、`demon's shot: -13.47 dB`** と **±0.35 dB 以内**に揃っていることが判明したため、LPF 連動の固定補正係数は過学習回避のため未導入とし、計測修正とアンカー版管理を優先実装した。

| 曲名 | F0_p5 → HPF | Post-EQ 動的バンド実測（`v11.1`） | `hf_forward` (旧→新) | `mid_margin` (旧→新) | `wet_act` | S1 issues |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`snow mile`** | `153.2Hz` → `114.9Hz/18dB` | `hf_onset@4741Hz`: 語頭 `-0.87dB` / 母音 `-0.49dB` (選択比 `1.77`) | `+1.68 → +1.12 dB` | `+2.40 → +2.41 dB` | `-12.81 dB` | `0` |
| **`エバ`** | `181.3Hz` → `136.0Hz/18dB` | `hf_onset@4613Hz`: 語頭 `-1.52dB` / 母音 `-0.72dB` (選択比 `2.12`) | `+4.63 → +3.85 dB` | `+5.56 → +5.53 dB` | `-13.02 dB` | `0` |
| **`demon's shot`** | `102.5Hz` → `76.9Hz/24dB` | `lowmid_boom@279Hz`: 上位20% `-1.09dB` / 静語尾 `-0.46dB`<br>`hf_onset@5165Hz`: 語頭 `-1.11dB` / 母音 `-0.21dB` (選択比 `5.32`) | `+4.84 → +4.46 dB` | `+1.85 → +1.52 dB` | `-13.47 dB` | `0` |

- **旧 `v11.0` vs 新 `v11.1` 同期比較コンソール**（`-14.0 LUFS`・既存セッション非破壊）:
  `data/outputs_v11/verify_v11_1/<曲名>/round_99_blind_ab.html` および真ブラインド試聴 `data/outputs_v11/verify_v11_1/blind_eval/index.html`
- **真ブラインド試聴結果（2026-12-19）と `v11.2` 抜本再設計への移行**:
  - ブラインド判定は `snow mile`: **旧 `v11.0` 明確勝ち（`v11.1` は埋もれ）**、`エバ`: **旧 `v11.0` 僅差勝ち（両者やや埋もれ）**、`demon's shot`: **新 `v11.1` 僅差勝ち（ほぼ同等）**。
  - 音節単位の波形フォレンジックにより、「直列強圧縮（10〜13 dB）自身が語頭を +1.3〜+2.4 dB 増幅しており、事後の高域動的カット（`hf_onset`）が子音明瞭度だけを奪って埋もれさせたこと」「49〜73% の音節が 1〜4 kHz でオケ下に脱落していること」「歌唱フォルマント（3009 Hz 等）の共振誤診」「Studio One 5.5 との 5 か所の隠れた不一致」が判明。
  - これを受け、対症療法を排した抜本設計（知覚空間／審美座標／実装空間の 3 層分離、PC 内全 VST3 対象の `Plugin Atlas`＋デジタルツイン客観選定、P/D/A/E 4 層定数台帳による固定値全廃、Rust 聴覚コア `mixcore`＋常駐ホスト `mixhostd`、Studio One Graph-First 1:1 構造）を **[`docs/V11_2_ARCHITECTURE_DESIGN.md`](./V11_2_ARCHITECTURE_DESIGN.md)** に策定済み。次工程は同設計書のマイルストーン `M0〜M9` に従う。

### 2026-12-19 `v11.2` 実装開始（Claude Opus 5.5）

- **M0（知覚計測基盤・音の変化なし）**: [`docs/V11_2_M0_METRICS.md`](./V11_2_M0_METRICS.md)。`src/mix_automation/v11_2/`（定数台帳＋AST リント、知覚指標 A/C/O/H/X/S/N/T/R/G/PL、音節分割、段別プロファイラ）。過去 13 組のブラインド判定に対し、語頭強調指標 O が 9/13（旧距離スコアは 5/13）。v11.1 の敗因は母音核の 3〜6 kHz を 0.5〜1.4 dB 下げたことと実測で確認。
- **M4（`v11.2-base`・土台の浄化）**: [`docs/V11_2_M4_BASE.md`](./V11_2_M4_BASE.md)。`--v11-2-base` / `V11FeatureFlags.v11_2_base()`。HF オンセット動的カット撤去、HPF を「最低音域の基音が 1 JND 以内」で導出、共振ノッチは無声摩擦音でも確認できた固定の色だけ（歌声フォルマントは削らない）、ディエッサーの −18 dB 頭打ち解消、Studio One と Python の差 7 か所を解消（純正サイドチェインコンプの双子は書き出し照合待ち）。
- **M4.1（子音語頭ガード）と既定値変更**: 較正ディエッサーが子音の語頭まで削っていた（demon's shot 敗因）のを修正。ブラインドで 3 曲すべて v11.0 以上 → **既定を v11.2-base に変更**（`--v11-1` / `--legacy-v11` で戻せる）。新指標 K（子音語頭の存在感）が判定と 5/5 一致したため、M5 の合格条件を「K を下げない」に改訂（設計書 8.1.1）。

- **M5（コンプ前の音節ライド）**: [`docs/V11_2_M5_RIDE.md`](./V11_2_M5_RIDE.md)。2026-12-22 のブラインドで 3 曲とも勝ち。ただしフル尺で作ると、判定した 36 秒の版と音量の動かし方が変わる不具合があるので、既定はまだ切り替えていない（同文書 3 章）。
- **次の計画（提案、2026-12-22）**: [`docs/V11_3_PLAN.md`](./V11_3_PLAN.md)。過去の判定・フル尺・処理時間を検算し、設計書の前提と順番を組み直した案。採用が決まるまでは V11_2_ARCHITECTURE_DESIGN.md が正式。

### 優先度 4：4 曲目の異ジャンルアンカー取得＋フル尺・ハモリ／複数レーン対応
- **未カバー領域**: テンポが遅く余白の大きいバラード系（`data/raw/心做し`, BPM 84）と明るめポップロック（`data/raw/ラブ&デストロイ`）のアンカーを追加すると RBF 条件付き予測のカバー範囲が一気に広がる。
- **実戦プロダクション化**: 現在の `v11/engine.py` はリード 1 トラック＋オケで Studio One 5.5 `.song` を書き出す最小構成。実戦投入に向けて、`v9/lead_stems.py`（被りフレーズの独立レーン維持）と `v9/harmony.py`（実録ハモリ・コーラス・オク上／オク下の独立バス処理）を `v11/engine.py` へ統合する。

---

## 5. ローカル環境・コマンド・運用上の不変ルール

- **OS / シェル**: Windows / PowerShell 5.1（`&&` 不可、`;` と `$LASTEXITCODE` を使用）
- **Python / CLI**: `C:\MIX_automation\.venv\Scripts\mix-auto.exe`（Python 3.12 / RTX 5060 Ti CUDA）
- **実機 VST3 制約**:
  - `mix-auto` の実機 VST3 レンダリングは**絶対に並列実行せず、1 回ずつ直列実行**すること。
  - `phoenix_verb`・`vocal_doubler`・`persistent_q` はインスタンス再利用バグがあるためキャッシュ禁止（`dsp_core.py` の `_NO_CACHE_KEYS` 維持）。
  - Studio One 5.5 向け `.vstpreset` は必ず JUCE `<VST3PluginState>` リーク 0 件＋`check_song_v9` issues 0 件を維持すること。
- **テスト実行コマンド**:
  ```powershell
  C:\MIX_automation\.venv\Scripts\ruff.exe check src/mix_automation/v11 tests/test_v11_core.py
  C:\MIX_automation\.venv\Scripts\pytest.exe tests/test_v11_core.py tests/test_core.py -v --basetemp C:\MIX_automation\.pytest_tmp_run
  ```
- **ブラインド試聴ローカルサーバー起動**（Antigravity / ブラウザ試聴用）:
  ```powershell
  C:\MIX_automation\.venv\Scripts\python.exe -m http.server 8765 --bind 127.0.0.1 --directory "C:\MIX_automation\data\v11_ab_sessions"
  ```
- **主要 `v11` CLI コマンド**:
  - 診断と動的プラグイン選定のみ（高速・VST ロードなし）:
    `mix-auto v11-diagnose "C:\MIX_automation\data\raw\<曲名>"`
  - フル尺／36 秒スライス＋Studio One `.song` 書き出し:
    `mix-auto v11-mix "C:\MIX_automation\data\raw\<曲名>" [--slice]`
  - ブラインド A/B 開始／記録＋次ラウンド生成:
    `mix-auto v11-ab-start "C:\MIX_automation\data\raw\<曲名>"`
    `mix-auto v11-ab-record "C:\MIX_automation\data\v11_ab_sessions\<曲名>" --winner X|Y|tie [--reasons "..."] [--memo "..."] [--next]`

---

## 6. T3 Code 初回プロンプト例（そのまま貼って再開可能）

> `AGENTS.md`、`GEMINI.md`、`docs/V11_ARCHITECTURE_AND_CONTEXT.md`、`docs/HANDOVER_T3_CODE_V11.md`、および `profiles/v11_user_preferences.json` を読んで現在の `v11` の開発状況と 3 曲（`snow mile`・`エバ`・`demon's shot`）12 ラウンドのブラインド結果を把握してください。把握できたら、`docs/HANDOVER_T3_CODE_V11.md` のセクション 4 にある「3 曲横断の構造改修（優先度 1〜3）」をどう設計・実装するかの計画を提示してください。なお、`src/mix_automation/v9/` にある未コミット差分には触らないでください。
