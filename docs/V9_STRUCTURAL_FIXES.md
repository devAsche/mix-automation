# v9.14.0 設計書: 構造バグの整理（次段階の 3 指標組み込み前の土台整備）

## 可逆性の保証
- `V9Profile.perceptual_closed_loop = 0.0` を指定すると、前段 EQ・`SlickEQ` の縮小・閉ループ距離制御・閉ループ EQ・合算後ポリッシュがすべてバイパスされ、`v9.11.0` の開ループ挙動へ戻せます。
- 既存の `tests/test_v9_*.py` をすべて無修正で維持しつつ、`tests/test_v9_14_structural_fixes.py` を追加しています。

## 整理した 5 つの構造バグ
1. **Vocal Bus Glue の `-0.9 dB` 挿入損失ズレと配置目標の引き上げすぎ修正（`chain.py` / `macro_polish.py`）**:
   - `_calibrate_vca` が Softube VCA の `neutral` 挿入損失を含めずにメイクアップしていたため、マスター（`vb_placed`）と未 glue ステム・`perceptual_audit` が常に約 `+0.9 dB` ズレていました。実入力対実出力の減衰量（`gr_db(x, cal.audio)`）でユニティゲインを合わせるよう修正し、`clean_post_chain_target_kvi_lu` も本来の奥まった配置水準（バラード `-0.20 LU`・ミドル `+0.05 LU`・高密度ロック `+0.80 LU`）へ戻しました。
2. **ハイの三重ブースト解消と張り上げ高域ガード＋Soothe2 収束修正（`dsp.py` / `chain.py` / `perceptual_controller.py`）**:
   - 閉ループ有効時は前段の開ループ固定ハイブースト（`backing_guided_eq_profile` と `SlickEQ` 高域）を `0.48x` へ抑えて後段の閉ループ EQ に役割を一元化し、閉ループ側も `max_glimpse_boost_db = 1.8 dB` に引き締めつつ `5.4 kHz` 動的ハイガードを追加しました。`Soothe2` の探索下限も `0.4 -> 0.1` へ広げて未収束張り付きを解消しています。
3. **空間の二重閉ループブースト廃止（`engine.py` / `macro_polish.py`）**:
   - ハモリ合算前の単独 `v9_12_closed_loop_space` を廃止し、ハモリを含めた全 Vocal Bus 合算後の `solve_post_assembly_joint_polish` 1 回だけで空間 `DRR / IACC_gap` とレベル微調整（`±0.45 dB`）を閉じる構造へ一本化しました。
4. **オケ物理タイトさの LRA 誤判定修正と波形の太さ・固定感復元（`perceptual_controller.py` / `config.py`）**:
   - `measure_backing_dynamic_tightness` を曲全体ではなく上位 40% 高エネルギーフレーム（サビ相当）の 300–4000 Hz クレスト＋250 ms ローカル変動幅へ改め、落ちサビが静かな曲でコンプが不当に緩むバグを解消しました。クリッパーはオフのまま、`rcomp1/2`・並列 `CLA-76`・`micro_level` を胴体密度が保てる水準へ整えています。
5. **オク上ハモリ（`super_octave`）専用ロール化とハモリ 13 dB 暴れ修正（`harmony.py`）**:
   - `+9 st` 以上を `super_octave` へ分離（HPF `420 Hz`・LPF `3800 Hz`・`2.5 kHz -2.2 dB`・`-14.5 dB / N`）し、リードのハイを汚さない構造にしました。あわせてハモリのプリ正規化を P56 基準、フェーダー較正を共通アクティブ区間の上位 50% K 重みエネルギー基準へ改め、トラック間の 13 dB 暴れを防いでいます。

## v9.14.1 追加修正（23 曲バッチ監査＋`渇愛論Ⅱ` 実聴で露出した 5 件の構造修正）
### 可逆性（`v9.14.0` への完全復元）
- `V9Profile.perceptual_closed_loop = 0.0` による `v9.11.0` 開ループ復元に加え、以下の 6 パラメータを `v9.14.0` 値へ上書きすることで `v9.14.0` 相当の空間・距離・EQ 挙動へ即座に戻せます:
  - `polish_drr_ballad_db=12.8`, `polish_drr_rock_db=15.2`（`v9.14.1` 既定: `14.6` / `16.8`）
  - `tier1_quiet_bias_lu=-0.45`, `tier1_verse_bias_lu=-0.20`, `tier1_prechorus_bias_lu=0.0`（`v9.14.1` 既定: `-0.85` / `-0.55` / `-0.25`）
  - `cl_eq_lowmid_max_boost_db=0.0`（`v9.14.1` 既定: `1.6`）

### 修正内容
1. **Soothe2 VST3 `depth` 負値レンジ修正（`vst3_adapter.py` / `chain.py`）**:
   - 実機計測により `Soothe2` の VST3 `depth` パラメータは `[-18.0, +18.0]`（`-18.0` = `0.0 dB` 無処理、`0.0` = 既に 50% 相当で約 `0.60 dB` 減衰）であることが判明。探索下限 `0.1` が 23/23 曲非収束の直接原因だったため、探索レンジを `[-14.0, +6.0]`（ディエッサー用途は `[-14.0, +8.0]`）へ広げ、`vst3_adapter.py` のクリップ下限も `-18.0` へ修正しました。
2. **Vocal Bus Glue の K-LUFS エネルギー基準ユニティ補償（`chain.py`）**:
   - `_calibrate_vca` がフレーム dB の算術平均（`gr_db`）でメイクアップ量を決めていたため、ダイナミクスの大きい曲（例: `Amo_Henceforth`）ではエネルギー平均の K-LUFS 減衰と最大 `+1.1 LU` 乖離し、配置・監査値・A/B メロの相対浮きに影響していました。アクティブ区間のステレオ K 重みエネルギー減衰でユニティ補償するよう改めています。
3. **Macro Polish の目標 DRR 引き上げ（`config.py` / `macro_polish.py` / `engine.py`）**:
   - `tgt_drr` を `12.8..15.2 dB` から `14.6..16.8 dB` へ引き上げ（`V9Profile` で可逆指定可能）、`渇愛論Ⅱ` および 23 曲全体で起きていた過剰ウェット化（`DRR 13.7..14.4 dB`）を解消しました。
4. **Tier 1 距離制御の A/B メロ対サビ段差の復元（`config.py` / `perceptual_controller.py` / `engine.py`）**:
   - `quiet / verse / prechorus / chorus` のバイアスを `-0.85 / -0.55 / -0.25 / +0.35 LU` へ拡張（`V9Profile` で可逆指定可能）し、静かな A/B メロがサビと同じ距離へ張り付く現象を緩和しました。
5. **`LM-UM(p50)` 不足側の対称ガードと `mix_parallel_glue` 量子化許容幅（`perceptual_controller.py` / `chain.py`）**:
   - `LM-UM(p50) < -2.2 dB` の極端に細く明るい曲に対し、`310 Hz` 付近で最大 `+1.6 dB`（`cl_eq_lowmid_max_boost_db` で可逆）の胴体復元を追加。また Softube VCA の `1.0 dB` 整数ステップ量子化に合わせて `mix_parallel_glue` の収束許容幅を `tol=0.35` へ調整しました。

## v9.14.2 追加修正（同ロール複数ステム帯域整合＋10ms ピーク連動の動的ハイガード）
### 可逆性（`v9.14.1` への完全復元）
- `V9Profile` の以下 2 項目を `0.0` に上書きするだけで `v9.14.1` の挙動へ完全に戻せます:
  - `stem_tonal_match_strength = 0.0`（`v9.14.2` 既定: `0.75`）
  - `dyn_high_guard_adaptive = 0.0`（`v9.14.2` 既定: `1.0`）

### 修正内容
1. **同ロール複数リードステムのデッドバンド付き帯域整合（`lead_stems.py` / `chain.py` / `engine.py`）**:
   - `match_same_role_stem_tonal_balance` を追加。同一セクション役割（例: `chorus` 同士）に属する複数リードステム間で、`200–1600 Hz` 胴体基準の `1.6–4 kHz`・`4–12 kHz` が役割中央値（2 本編成時は曲全体中央値を第 3 アンカーに追加）から `±2.0 dB` を超えて乖離する外れ値ステムのみ、`2.6 kHz` ベル＋`4.5 kHz` ハイシェルフで穏やかに整合（上限 `-3.8 / +1.8 dB`）。均一に録れた曲（例: `エバ` `±0.5 dB`）は完全無処理（`0.0 dB`）、`verse` と `chorus` の異ロール間は一切比較しないためバラードの囁き声も保護。処理後の `matched_pre_audios` をそのまま `stems/lead_stem_XX_pre.wav` へ書き出すため Studio One 5.5 とも 1:1 一致。
2. **10ms ピーク連動の動的ハイガード閾値（`perceptual_controller.py` / `engine.py`）**:
   - `Persistent Q` 動的検出器の実機特性（ピーク寄り検出）に基づき、固定 `-21.0 / -22.5 dBFS` ではなく実作業レベルの `3.25 kHz` / `5.4 kHz` 10ms ピーク `p75` から閾値を自動決定（`[-28..-14]` / `[-30..-15] dBFS`、`ratio=3.0`、最大レンジ `3.2 / 3.5 dB`）。静かな区間を曇らせず、ラスサビ張り上げ時の高域サージを選択的に抑えます。

## v9.14.3 追加修正（同ロール・セクション単位の明所外れ値整合 — 単独/複数ステム共通・1:1 可逆）
### 可逆性（`v9.14.1` / `v9.14.0` への完全復元）
- `V9Profile.section_tonal_match_strength = 0.0`（既定 `0.88`）で即座にオフ（`v9.14.1` 挙動）へ戻せます。さらに `v9.14.1` 節の 6 項目を上書きすれば `v9.14.0`、`perceptual_closed_loop = 0.0` で `v9.11.0` 開ループへ完全復元できます。

### 修正内容
- `v9.14.2` のステム単位整合では、同一ステム内に「張り上げラスサビ」と「静かなアウトロ」が混在するケース（例: `渇愛論Ⅱ` `サビ(5).wav` 内の `09/10_Chorus` と `11_Chorus`）で平均が薄まり、高域差が `1 dB` 弱しか縮まらない課題がありました。
- [lead_stems.py](file:///c:/MIX_automation/src/mix_automation/v9/lead_stems.py) に `match_same_role_section_tonal_balance` を追加し、同一 `(mix_role, orig_type)` 内で高域が突出する外れ値セクションのみを**カット専用・ソフトニー**（`chorus`: `um` または `hi` が `+2.2 dB` 超、`verse/prechorus`: `um` と `hi` の両方が `+3.5 dB` 超）で役割中央値付近（残差 `+0.8 dB` 目標）へ `0.6 s` クロスフェードで整合します。`2.6 kHz` ベル適用後の残差を実測してから `4.6 kHz` ハイシェルフを決める逐次設計のため、フィルタ裾の重なり誤差がなく、`エバ`・`心做し` の全セクションは `0.0 dB` 無処理のまま保たれます。

## v9.15.0 設計刷新（`±3.0 dB` 音量オートメーション規律＋三重 EQ の引き算簡素化＋`-14 LUFS` A/B 聴き比べ基盤）
### 可逆性（`v9.14.3` / `v9.14.0` / `v9.11.0` への完全復元）
- `V9Profile` の以下を上書きするだけで旧挙動へ即座に戻せます:
  - `max_total_auto_swing_db = 9.0`, `verse_fader_floor_db = -5.5`, `section_balance_max_db = 4.5`, `section_chorus_lift_lu = 0.75`（`v9.14.3` 音量規律）
  - `clean_subtractive_eq = 0.0`（`v9.14.3` 多段 EQ 挙動）
  - `section_tonal_match_strength = 0.0`（`v9.14.1`）、`perceptual_closed_loop = 0.0`（`v9.11.0` 開ループ）

### 修正内容
1. **パート・区間ごとの極端な音量変動を禁止（`±3.0 dB` 厳守）**:
   - 従来の静的ロールフェーダー（`verse -3.7 dB` 〜 `chorus +1.7 dB`）＋ Tier 1（最大 `-7.5 dB`）＋ Tier 2（最大 `-2.0 dB`）の合算により、落ちサビ（例: `渇愛論Ⅱ` `08_Quiet_Bridge_Verse`「夢のなか〜」）が `-7.3 dB`（サビ比 `9.6 dB` 差）まで沈んでいた構造を改めました。
   - 静的ロールフェーダーを `[-1.5, +1.5] dB` に引き締めつつ、`calm_two_tier_distance_control` で**「ベースフェーダー＋Tier 1＋Tier 2」の合算値そのものを `[-3.0, +3.0] dB` に厳格クランプ**（Python 音声と Studio One `.envelopex` が完全 1:1 一致）。
   - 代わりに、A/B メロとサビの距離感・主張差はコンプ設定（Verse は `RComp1` アタック `+3.5 ms` 開放＋`LA-2A 1.6 dB`、Chorus は `LA-2A 3.2 dB`）と並列 `CLA-76` センド（`cla76_mix_other = 0.13`）の密度差で自然につくる方針へ転換しました。
2. **三重 EQ スタッキングの引き算簡素化（`clean_subtractive_eq = 1.0`）**:
   - 閉ループ有効時は前段 `Persistent Q #1` を純粋な減算掃除専用（`forward_push = 0`・`clarity_restore = 0`）とし、`SlickEQ` は微細な空気感（`0.30x`、`<= 0.72 dB`）のみに抑え、後段 `Persistent Q #2`（カット上限 `-2.4 dB`・ブースト上限 `+1.5 dB`＋適応動的ハイガード）へトーン調整を一元化しました。
3. **耳優先 `-14 LUFS` A/B ベンチマーク試聴ハーネス（`scripts/analysis/v9_benchmark_ab.py`）**:
   - 同一曲のベースラインと候補出力から `-14.0 LUFS` 統一のサビ 15 秒＋A/B メロ（落ちサビ）15 秒 A/B クリップを自動書き出しし、最大フェーダー振れ幅・`kVI`・`DRR`・`Soothe2` 収束・Studio One チェック結果を一括監査できるようにしました。

## v9.16.0 — マイク非依存化・音響マスキング密度・主力編成アンカー配置・高精度 BPM（2026-12-16）
- **背景（全6曲横断フォレンジック）**:
  - `snow mile`（マイク特性変更＋温かい Aqu3ra 空間系オケ）では、対オケ相対比較のみの EQ が広帯域ローカットを見送ってコンプ後に `120–250 Hz` が対オケ `+4.63 dB` 膨張し、さらにテンポ＋幅依存の密度式が `dry_tight` 誤分類してサビ `+1.78 LU`・`DRR 17.14 dB`・`4–12 kHz +2.9 dB` 浮きを起こしていた。
  - 裏返しとして `心做し` ではピアノ独奏区間が全曲平均配置を引っ張り＋VCA 修正後のバラード基準未補正により全サビが `-0.59..0.00 LU` に沈んでいた。また `ラブ&デストロイ` は閉ループ上限縮小で 6/6 曲張り付き（`LM-UM +4.79 dB`）、`estimate_tempo_bpm` は 20 ms 量子化で 3 曲連続 `142.86 BPM` を返していた。
- **構造改修（すべて `V9Profile` で完全可逆）**:
  1. **Stage-A マイク／部屋デバイアス（`mic_debias_strength=1.0`）**: コンプ前の `Persistent Q #1` に、オケ色に依存しないボーカル固有スペクトル正規化（`220 Hz LowShelf` 近接ロー抑制、適応 HPF、`520–880 Hz` 箱鳴り・`700–1450 Hz` 鼻づまり除去上限拡大、`5 kHz HighShelf` マイク高域傾き中立化）を追加。
  2. **Stage-B 閉ループ高域ブレンドシェルフ＆単一権限適正化（`cl_air_shelf_max_db=2.5`）**: `solve_closed_loop_tonal_glimpse_eq` の上限を `lowmid -3.8 / glimpse +2.8 dB` へ適正化し、さらに 7 kHz 帯 `HighShelf` を閉ループへ統合して暗いオケ上のハイ浮き抑制と暗い録音のエア補填を両立。
  3. **音響マスキング密度＆空間幅連動（`acoustic_density_mode=1.0`）**: 上位 50% エネルギー区間の `400–4500 Hz` 占有比・スペクトル平坦度・`tightness_01`・オンセット密度から真の音響密度を算出し、広ステレオ曲への Doubler/Room 連動とバラード目標値再較正（`+0.50..+1.05 LU`）を実施。
  4. **主力編成アンカー配置＆静寂部ブースト抑制（`climax_anchored_balance=1.0`）**: オケが `p75 - 8 LU` 未満のドロップアウト区間を全体配置基準から除外し、`syllable_micro_level` でも静寂伴奏での過剰持ち上げを抑制。
  5. **マルチビート回帰 BPM 推定**: `v8/engine.py` の `estimate_tempo_bpm` を最大 32 拍スパンのロバスト推定へ置換し、`Beat This!` の `20 ms` 量子化誤差を解消。
- `v9.16.0` → `v9.15.0` 完全復元レシピ: `mic_debias_strength=0.0, cl_air_shelf_max_db=0.0, acoustic_density_mode=0.0, climax_anchored_balance=0.0`
