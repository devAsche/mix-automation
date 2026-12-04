# MIX Automation 引継ぎ資料（クラウド AI 向け・単体で読める版）

- 作成: 2026-12-05、Claude（ローカル PC 上の Claude Code）
- 対象: Gemini（Antigravity）が開発した **v9.9.1（commit `045570d`、ブランチ `gemini/v9-deterministic`）まで**
- 前提: 受け取る AI は GitHub を読めない。この資料と同梱 zip だけで状況が分かるように書いてある。
- 同梱物（`mix_automation_handover_v9_9_1.zip`）:

  | パス | 中身 |
  |---|---|
  | `HANDOVER_CLOUD_v9_9_1.md` | この資料 |
  | `source/` | `git archive 045570d` の展開物（src・tests・scripts・docs・profiles など、音声データは含まない） |
  | `mix_automation_gemini_v9.bundle` | ブランチ `gemini/v9-deterministic` の全履歴（`git clone mix_automation_gemini_v9.bundle repo` で復元できる） |
  | `gemini_v9_commits.txt` | main からの全コミット一覧 |

- **範囲外**: 045570d の後に Claude が同じ系統へ足したコミット（`35b4a76`・`bdac25d`）。ユーザーは Claude の渇愛論Ⅱの出来を「出来が悪すぎる」と判断したので、引継ぎはその手前で切っている（詳細は §10）。

---

## 1. プロジェクトの目的とユーザー

- **ユーザー**: 凌（歌い手、自分の歌ってみたを自分で MIX する。DAW は PreSonus Studio One 5.5.2）。
- **目的**: 歌ってみた用の自動ボーカル MIX エンジン。オケ（inst）とボーカルステムを入れると、
  1. 破綻せずオケの内側に溶け込む 2mix（WAV）と、
  2. **Studio One 5.5 でそのまま開いて手直しできる `.song`**（実機 VST3 インサート、FX センド、バス構成、オートメーション入り）
  を出す。最終的な仕上げは凌が Studio One で行う。「85 点の土台を数分で」が v9 の狙い。
- **正解データ**: 凌の耳による評価と、Studio One での手直し履歴。プロ音源は上限・下限の参考にとどめる。凌の自 MIX は正解にも上限にもしない（本人の指示）。

## 2. 実行環境（ローカル PC）

| 項目 | 内容 |
|---|---|
| OS / GPU | Windows 11、RTX 5060 Ti 16GB（CUDA） |
| リポジトリ | `C:\MIX_automation`（GitHub `devAsche/mix-automation`、非公開） |
| Python | `C:\MIX_automation\.venv`（3.12、uv 管理）、CLI `.venv\Scripts\mix-auto.exe` |
| 主要ライブラリ | `spotify/pedalboard`（VST3 ホスト）、numpy/scipy、soundfile、pyloudnorm、torch、Beat This!（テンポ・拍） |
| DAW | Studio One 5.5.2（`.dawproject` 非対応 → ネイティブ `.song` = ZIP+XML を直接生成） |
| プラグイン | 実機 VST3（Waves、UAD、Softube、FabFilter 以外の各社、soothe2、iZotope RX10/Nectar 3、kHs、PreSonus 純正など）。**クラウドでは実行できない**。DSP やエクスポート部分の設計・テスト・コードレビューはできる |

注意: レンダーは GPU と実機 VST3 を使うので、`mix-auto mix` は 1 曲ずつ順番に実行する。

## 3. 設計の不変条件（GEMINI.md の要約。v9 でも有効）

1. 1 曲の指摘を固定マジックナンバーで誤魔化さない。原因（物理・心理音響・構造）を特定し、全曲に効く仕組みにする。
2. 作る前に既存 OSS を調べる（pedalboard、BS-RoFormer、dasp-pytorch、torchaudio MMS_FA など統合済み）。
3. 0.1 dB・ms 単位の EQ/コンプは決定論的に計算し、LLM 的判断は演出やハモリ提案に限定する。
4. Studio One に書く `.vstpreset` はネイティブ Steinberg 形式（`Comp`/`Cont` チャンク）に展開する。pedalboard の JUCE `<VST3PluginState>` ラッパーをそのまま入れると Studio One が初期値に戻す（JUCE リーク 0 件を維持）。
5. Melodyne 済みテイクに破壊的なピッチ・タイミング補正をかけない（明示オプトインのみ）。
6. 過去の高域ジリジリ・暗騒音持ち上げのバグを再発させない: Waves MV2 の過剰アップワード、遅い 1 段目 VCA アタック、全帯域サチュ（サチュは 240 Hz–4 kHz の中域限定）、アンマスキングの二重適用。
7. 変更後は ruff と pytest。検証コマンドは `.venv\Scripts\python.exe scripts\dev_check.py`（ruff の基準件数 129 から増やさない + pytest 全通過で `RESULT: OK`）。

## 4. 開発の流れ（v7 → v8 → v9）

| 版 | 担当 | 方式 | 結果 |
|---|---|---|---|
| v7 | Gemini | 参照プロ音源への距離を CMA-ES で最適化、GPU 微分 EQ、Stage③ FX、Stage④ ハモリ | 凌の評価: 空間過剰、声が軽い、歯擦音つぶれなど（`docs/evaluations/2026-11-26_曲の評価.txt`） |
| v8（R3〜R5b） | Claude | 評価指標の検証、補正 EQ、区間別最適化 | 数値は良くなるのに耳で悪化する（報酬ハッキング）。例: ダブラー +5.6 dB、RComp release 12 ms |
| **v9** | Gemini | **決定論的・ガードレール付き**の独立エンジン `--engine v9`。最適化をやめ、物理的に安全な範囲の固定ロジックで組む | v9.8.0 のエバを凌が気に入り、手直しして投稿した |

v7/v8 のコードは残っている（`--engine v7|v8`）。v9 は v8 の一部モジュール（`v8/chain.py` のプラグインキャッシュ・inst 前処理、`v8/sections.py` の区間推定、`v8/engine.estimate_tempo_bpm`）を再利用する。

## 5. v9 の版ごとの変更

| commit | 版 | 内容 |
|---|---|---|
| 9a8610d | v9.0〜9.2 | 音節マイクロレベリング、オケ対比 EQ＋共鳴ノッチ＋動的低中域、RComp×2→CLA-76 並列→LA-2A、Mid 限定アンマスキング、オケ解析による空間計画、実機マスター。v9.1 で区間内レベリング・LA-2A サビ補償、v9.2 で声を約 1 dB 引っ込め、アンマスク上限 0.75 dB、`--v9-ablation` |
| 9cd2b8d | v9.4 | 役割別マルチプラグインラック（`plugin_slots.py`）と live S1 書き出し（全インサート・FX チャンネル入り `.song`） |
| 2ec92e7 | v9.4 | Vocal Lead を真のモノラルにし、Waves Mono 版プラグインで駆動 |
| 870fad3 | v9.4.1 | Waves の状態フラッシュ、EQ の output_gain ユニティ、並列センド 0 dB、版名入りの出力名 |
| ec6e693 | v9.5.0 | true-stereo R2、芯を残す EQ、ピン留めコンプ、3 区間の live S1 書き出し |
| 3f2bde4 | v9.6.0 | `.envelopex` のフレーズライダー（S1 のボリュームオートメーション）、ネイティブ SC ダッキング、明瞭度/前押し EQ、soothe2、Vocal Bus グルー。**以後の音色の基準（tone anchor）** |
| d231c1e | v9.7.2 | 全帯域の較正済みステレオ空間、SlickEQ、ディエッサー帯域修正、役割別 3 並列で高速化 |
| 880ba6f | v9.6.1 | 音色を v9.6.0 に戻し、25 秒・1 変数の Slice Lab（`slice_lab.py`）と実録ハモリバス |
| 1318635 | v9.6.1 | Slice Lab 第 2 ラウンド: オケ連動のタイトな空間、2 段の距離ロック、ピッチ別ハモリ振り分け。**凌が気に入ったエバ v9_8_0 はこの commit（未コミット変更あり）でレンダーされた** |
| c70185e | v9.8.0 | 第 2 ラウンドの成果を本体に統合（暖かい空間、Stage-2 距離ロック、Mid ポケット/グルー、ステムごとの Harmony Bus） |
| 8d48b0e | v9.8.1 | 重なりのあるメインボーカルを合成せず、Section Group Bus（Lead A/B/C）と途切れないフレーズクリップで保持 |
| 55c735e | v9.9.0 | Vocal Bus に kHs Clipper、ボックス感ポケット、Nectar 3 のコード整合ハモリ生成（`--v9-gen-harmonies`）、コンソールのバス順 |
| 045570d | v9.9.1 | Studio One の Send Level オートメーション（`AudioSendSlot`/`sendlevel`）を見える形で書き出し（間奏などのリバーブ/ディレイ飛ばし用） |

注意: 版番号とコミット順が前後している（v9.7.2 の後に v9.6.1）。`docs/HANDOVER_V9.md`・`docs/V9_DESIGN.md` は v9.4 までしか書かれていない。v9.5 以降の詳細はコードとこの表が一次情報。

## 6. v9 のコード地図（`src/mix_automation/v9/`、行数は 045570d 時点）

| ファイル | 行 | 役割と主な関数 |
|---|---|---|
| `config.py` | 271 | `V9_VERSION`、`V9Stage`（stage0_clean → stage1_unmask → stage2_glue → stage3_full）、`GUARDRAILS`（全数値の許容範囲）、`V9Profile`（既定値）、`load_v9_profile(json, overrides)` は範囲外を例外にする |
| `engine.py` | 619 | `run_v9_automix_for_song(...)` 全体の流れ（下記）、`_render_stage_mix` |
| `chain.py` | 2718 | リード処理と各スロット: `v9_lead_clean`、`v9_lead_micro_level`、`v9_lead_sculpt_and_comp`（区間ロール別に並列でチェーン実行、`_run_role_lead_chain`）、コンプ較正 `_calibrate_rcomp/_c1/_vca/_cla76_gr/_la2a_gr/_cla3a_gr`（目標 GR になるよう閾値を探索）、`v9_build_sends`（FX センド）、`v9_vocal_bus_clipper`、`v9_vocal_bus_glue`、`v9_master_bus`、`solve_vocal_balance_gain_db` |
| `dsp.py` | 1497 | 純 DSP: `syllable_micro_level`、`section_drive_envelope`、`classify_section_roles`、`balance_sections_to_backing`、`backing_guided_eq_profile`（オケの LTAS から声の EQ を決める）、`adaptive_mid_unmask`、`SpacePlan` と `analyze_backing_space`、`compute_phrase_distance_automation` |
| `slice_lab.py` | 1132 | 短い区間で 1 変数ずつ比べる実験台。本体が使う関数もある: `build_tempo_tight_backing_coupled_sends`、`post_assembly_distance_lock`、`formant_mid_spectral_pocket`、`add_shared_backing_room_glue`、`process_recorded_stems_by_pitch` |
| `harmony.py` | 541 | 実録ハモリの処理 `process_recorded_aux_tracks`（ピッチ差の中央値で上/下/オクターブを判定、EQ）、ハモリが無い曲だけ `generate_and_process_auto_harmonies`（Nectar 3） |
| `lead_stems.py` | 405 | 区間ごとに分かれたメインボーカルステムの発見・掃除（`discover_individual_main_stems`、`clean_individual_main_stems`） |
| `plugin_slots.py` | 407 | 役割 → プラグインの対応、ラックプリセット `V9_RACK_PRESETS`、`resolve_v9_plugin_rack`、`parse_role_overrides` |
| `s1_export.py` | 1548 | `export_v9_song`（live / stems）、`write_live_song`、`check_song_v9`。トラック・バス・センド・クリップ・オートメーションの XML 生成 |

関連: `pipeline.discover_song_assets`（素材探索）、`io/audio_loader.py`（ファイル名からステム役割を推定）、`io/song_builder.py`・`io/studio_one.py`（`.song`/`.vstpreset`/`.envelopex`）、`config/plugin_registry.py`（VST3 のパスと Studio One ClassID）、`dsp/vst3_adapter.py`（パラメータ型の強制と読み戻し検証）。

### 6.1 `run_v9_automix_for_song` の流れ

1. 素材探索 → メインボーカルを mono に統合、inst を stereo で読み込み
2. テンポ推定（Beat This!）→ inst 前処理 → `analyze_backing_space`（オケ密度から空間計画）
3. ラック解決（`ryo_default` など、`auto` は空間アーキタイプで選ぶ）
4. 区間別メインステムがあれば個別に掃除、無ければ一本で `v9_lead_clean` → 区間マップ（`build_section_map`）→ 音節マイクロレベリング
5. `v9_lead_sculpt_and_comp`: オケ対比 EQ → RComp×2 → LA-2A → SlickEQ → soothe2 → ディエッサー → リミッター（区間ロール別に GR 目標を変える）
6. inst 側: `formant_mid_spectral_pocket`（声のフォルマント帯だけオケ Mid を少し凹ませる）＋共有ルームグルー
7. ハモリ: 実録があれば処理、無く `--v9-gen-harmonies` なら生成
8. センド構築（ダブラー、ルーム、プレート、ディレイ、並列 CLA-76）＋ダッキング＋フレーズライダー
9. Stage-2 距離ロック（組み上がった後に閉ループで V/I 差を区間ごとに合わせる）→ Vocal Bus クリッパー → グルー
10. `solve_vocal_balance_gain_db`（声 − オケの K-LUFS 差を `vocal_target_offset_lu` に）→ マスター（Saturation Knob → VCA Comp → Wave Breaker、目標 −8.6 LUFS）
11. 書き出し: master WAV、VocalBus WAV、stems、`mix_report.json`、`--v9-export-s1` なら `.song`

## 7. 使い方（CLI）

```
.venv\Scripts\mix-auto.exe mix data\raw\<曲> --engine v9 --v9-export-s1 -o <出力ルート>
```

| オプション | 意味 |
|---|---|
| `--v9-stage` | stage0_clean / stage1_unmask / stage2_glue / stage3_full（既定） |
| `--v9-ablation` | 4 段階を −14 LUFS で `ablation_listen/` に追加書き出し |
| `--v9-profile <json>` | `V9Profile` の値を上書き（`GUARDRAILS` の範囲外はエラー） |
| `--v9-rack` | ryo_default（既定）/ auto / clean_c1 / ballad_silky / rock_punch / fast_vca |
| `--v9-plugin role=key` | 役割ごとの差し替え（繰り返し可）。一覧は `mix-auto list-v9-plugins` |
| `--v9-plugins-json` | 役割 → プラグインの JSON |
| `--v9-s1-mode` | live（既定、全インサート＋FX）/ stems |
| `--v9-gen-harmonies` | 実録ハモリが無い曲だけ Nectar 3 でハモリ生成 |
| `--v9-fast-comp` | テスト用に Softube VCA へ置き換え |
| `--voice` / `--correction-eq` | 歌い手別の補正 EQ（`profiles/correction_eq/<voice>.json`） |

出力フォルダ名は `<曲>_v9_9_1_<rack>`。既にあれば新しい名前で作る。Studio One で開いているフォルダは Media がロックされるため、自動で `<曲>_auto_YYYYMMDD-HHMMSS` に逃がす。

### 素材フォルダ（`data/raw/<曲>/`）

- inst（オケ）1 本と、ボーカルステム（`stems/` サブフォルダ型・フラット配置のどちらでも）。
- ステムの役割（メイン / ハモリ / コーラス など）はファイル名のキーワードで推定（`io/audio_loader._classify_filename_role`）。メインが区間ごとに分割されていてもよい（`lead_stems.py`）。
- 既存の曲: Fall in Love、エバ、シックスフィートアンダー、ラブ&デストロイ、心做し、渇愛論Ⅱ。

## 8. 既定ラック `ryo_default` と Studio One `.song` の構成

### 8.1 リード

Persistent Q（オケ対比の彫刻 EQ）→ Waves RComp（速い、GR 3.0 dB、4:1、att 2.5 ms / rel 45 ms）→ Waves RComp（GR 3.2 dB、3:1、att 24 ms / rel 65 ms）→ UAD LA-2A（GR: A/B メロ 2.4 dB、サビ 4.2 dB）→ TDR SlickEQ（Air +2.6 dB まで）→ soothe2（0.75 dB）→ RX10 De-ess（2.2 dB、6.2 kHz）→ kHs Limiter（ピーク GR 3.2 dB）→ 手直し用 Persistent Q（凌が触る場所。1.8 kHz のパンチバンドを OFF で仕込む）

各コンプは実機で GR を測ってメイクアップをユニティにするため、Studio One 内でも後段の入力レベルが Python の較正時と一致する。

### 8.2 `.song`（live モード）のトラック

| トラック / チャンネル | 内容 |
|---|---|
| Vocal Lead（mono） | 掃除＋マイクロレベリング済みの声（−18 dBFS 基準）を区間境界で分割したクリップ。インサートは 8.1 のチェーン |
| Lead A (Verse) / Lead B (Pre-Chorus) / Lead C (Chorus) | 区間ロール別のリードチャンネル（v9.5 から）。ロールごとに 8.1 のチェーンを別設定（GR 目標など）で持つ。区間の割り当ては `dsp.classify_section_roles`。v9.8.1 からは、重なりのある区間別メインステムを合成せず、これらを Section Group Bus としてステムごとのクリップを流し込む |
| Vocal Bus（stereo group） | 声と全 FX を束ねる。VCA Compressor グルー（1.5 dB）＋kHs Clipper（1.4 dB、v9.9） |
| FX チャンネル | FX Parallel Comp（CLA-76、GR 11.5 dB、wet 14%/サビ 30%）、FX Mid Saturation、FX Doubler（Vocal Doubler、LPF 7.5 kHz）、FX Room（PhoenixVerb）、FX Plate（Exponential R2）、FX Delay（kHs Dual Delay、テンポ同期）。各リターンに Persistent Q の帯域フィルタ |
| Harmony Bus | 実録ハモリをステムごと（ピッチ別）に配置 |
| 補助 | Inst (Unmasked)、ミュートした Inst (Raw Ref)、Lead (Raw Backup)、Ref v9 (pre-master) |
| メイン（マスター） | Saturation Knob → VCA Compressor → Wave Breaker |
| オートメーション | フレーズライダー（`.envelopex` のボリューム）、SC ダッキング、v9.9.1 の Send Level |

### 8.3 `.song` ファイルの読み方（実装・解析で詰まった点）

- `.song` は ZIP。ファイル名は cp437 で入っているので、cp437 → utf-8（または cp932）で直す。
- `Song/audiomixer.xml`: チャンネル、インサート、センド。`Song/song.xml`: トラック、イベント、テンポマップ。オートメーションの `.envelopex` は UBJSON 風のバイナリ。
- XML に宣言のない `x:id` プレフィックスがあり標準パーサが落ちる → 読む前に `x:id` を `xid` に置換する。
- プラグイン状態は `Presets/` 以下の `.vstpreset`（ネイティブ Steinberg 形式であること。不変条件 4）。

## 9. 空間計画（ユーザーの最大の関心事）

`dsp.analyze_backing_space`（045570d の `v9/dsp.py` 1101 行付近）:

- オケの密度 `density_01` でアーキタイプを決める: 0.35 未満 → `lush_ballad`、0.70 未満 → `standard_pop`、それ以上 → `dry_tight`。
- アーキタイプの間を線形補間してダブラー・ルーム・プレート・ディレイのセンド量、残響時間、プリディレイを出し、最後に `space_wet_trim_db`（既定 0、範囲 ±6）を全体に足す。
- 関連する値: `verse_space_attenuation_db` 3.5（A/B メロで空間を減らす）、`fx_duck_min/max_db` 3.8/5.2（歌っている間 FX を下げる）、`space_backing_follow_max_db` 8.0（オケの隙間で空間を増やす）。
- Section Group Bus から FX へのセンドは役割でほぼ固定。`space_wet_trim` は `.song` では FX リターンのフェーダーに出る。

エバ v9_8_0 の実測: `dry_tight`、density 0.762、142.86 BPM、ダブラー −16.98 / ルーム −14.96 / プレート −16.37 / ディレイ −20.19 dB、ダッキング 4.87 dB。

## 10. ユーザーの好みと評価（最重要）

### 10.1 エバ v9_8_0（凌が気に入って投稿したもの）

- 自動出力: `data\outputs\エバ_v9_8_0_ryo_default\`（v9.8.0、git 1318635 dirty、stage3_full、ryo_default）。指標: 声 − オケ（V−I）**+2.45 LU**、vocal Side/Mid −17.4 dB、master −8.79 LUFS。
- 凌が Studio One で直した点（自動版 `..._auto_orig.song` と保存版 `エバ_v9_8_0_live_3sec_sc_auto.song` の差分）:

  | 箇所 | 変更 |
  |---|---|
  | ハモリ | Melodyne で作ったハモリを 7 トラック追加 |
  | Room センド | +5〜+6.5 dB |
  | Delay センド | 最大 +11 dB |
  | Plate センド | Lead B/C で +2.5 dB |
  | オケ | Inst (Unmasked) をミュートし、Inst (Raw Ref) を使用。そこに soothe2 を挿し、Vocal Bus をサイドチェーン入力にした（声が鳴っている帯域だけオケを動的に凹ませる） |
  | Vocal Bus | kHs Clipper を追加（v9.9.0 で自動化された） |
  | EQ | 手直し用 Persistent Q で低中域をカット |

- 投稿版: `Mixdown\eva_20261202(5).wav`。**凌の後悔: 「空間を湿らせすぎた」**。目安として、投稿版はドライの声に対してリバーブが約 −10 dB。自動版はもっと乾いている。好みは自動版と投稿版の間にある。
- 方向: 自動のオケ Mid アンマスクより、**soothe2 のサイドチェーンでオケを動的に凹ませる**ほうを凌は選んだ。

### 10.2 凌の普段のやり方と過去の指摘（`docs/evaluations/`）

- コンプ: 均しは Waves C1 か RComp を軽く数段。語頭を立てたい・アタックが欲しいときは 76 系（CLA-76）。前にがっつり出したいときだけ UAD LA-2A（常用しない）。VCA は色付けが強く万能ではない。
- パート間の差は**フェーダーではなくコンプ（アタック・リリース・レシオ）で距離感を揃える**。フェーダーは 1〜2 dB まで。
- EQ: PAZ Analyzer で声の分布をオケに寄せるが、似せすぎず聞きやすさと芯を優先。2〜5 kHz に嫌な尖りが 2 か所あることが多いので狭く削る。8.5 kHz・13.4 kHz 付近の「ジー」「キー」も削る。手直しは最後の Persistent Q 1 つで行う。
- 繰り返し出る指摘: 空間系が過剰でオケと合わない、声が軽い・細い、高域・中高域が多すぎてシャリつく、歯擦音がつぶれる（ディエッサーのかけすぎ）、区間の切り替わりで声が一段奥に行く、オケに「載っている」だけで混ざっていない、生成ハモリの主張が強い（元のキーから離れるほど生成感が強い）。
- 構造化された指摘: `docs/evaluations/issues.yaml`（1 指摘 = 1 項目、カテゴリ定義は `README.md`）。

### 10.3 Claude の渇愛論Ⅱ（範囲外・参考）

- 045570d の後、Claude が `35b4a76`（ファイル名の全角正規化、`--inst`、`--stem ROLE=PATH`）と `bdac25d`（`--bpm` テンポ上書き、サビ/落ちのステム名を区間ヒントにする）を足して渇愛論Ⅱをレンダーした。凌の判定は「出来が悪すぎる」。
- 数値で分かっている問題: V−I が約 +0.4 LU でエバより約 2 LU 低い（声が埋もれ気味）。サビの 3 度下ハモリのフェーダーが −0.8 dB で、ハモリの中で一番大きい。`space_wet_trim_db` +2.5 の版は投稿版エバと同じくらい湿っていた（ドライ比 約 −10 dB）。
- 素材: `data\raw\渇愛論Ⅱ`（区間ごとに分かれた mono のメインステム＋inst）。2024 年に録ったハモリが別ドライブにある。プロの参考音源あり（`data\references\Azusagawa\01_Katsuairon2_HirataYoshihisa`）。
- 引き継ぐ AI はこの 2 コミットを使っても使わなくてもよい。

## 11. 既知の問題・未解決

1. **空間量**: 凌の好みは「自動版より湿らせ、投稿版より乾かす」。センド量の決め方（`analyze_backing_space` の補間係数）と Section Bus のセンドが固定な点が要検討。
2. **声の前後感が曲で大きく違う**: エバは V−I +2.45 LU、渇愛論Ⅱは +0.4 LU。`vocal_target_offset_lu`（1.45）で合わせているはずなのに、距離ロック・ダッキング・ハモリの足し算で崩れている可能性がある。
3. **ハモリのバランス**: 実録ハモリのフェーダーがメインに近すぎることがある。凌は実際には Melodyne でハモリを作り足している。
4. **オケの扱い**: 自動の Mid アンマスク（`Inst (Unmasked)`）より、soothe2 のサイドチェーンを凌は選んだ。これを既定にするか検討の余地がある。
5. ドキュメントが v9.4 で止まっている（`HANDOVER_V9.md`、`V9_DESIGN.md`）。
6. 版番号とコミット順の食い違い（§5）。
7. 素材の命名ゆれ（全角の区間名など）で役割推定が外れることがある（Claude の 35b4a76 で一部対応済み、範囲外）。

## 12. データの置き場所（ローカル、zip には含まない）

| パス | 内容 |
|---|---|
| `data/raw/<曲>/` | 入力素材 |
| `data/outputs/<曲>_v9_*_<rack>/` | 出力（master、VocalBus、stems、`mix_report.json`、`s1_export/*.song`） |
| `data/references/` | プロ音源（BS-RoFormer で分離したステムあり） |
| `data/templates/test20261124/test20261124.song` | `.song` 生成のベーステンプレート |
| `docs/evaluations/` | 凌の評価の原文と構造化データ（zip に含む） |
| `docs/mix_knowledge/` | MIX の知識資料（zip に含む） |

運用ルール（ローカル）: 既存の出力やデータを上書き・削除しない（再レンダーは `-o` で別フォルダへ）。`tools/gdown_*.txt`（cookie のパス入り）はコミットしない。

## 13. zip 内で先に読むとよいファイル

1. `source/src/mix_automation/v9/config.py`（全パラメータと範囲）
2. `source/src/mix_automation/v9/engine.py`（全体の流れ）
3. `source/src/mix_automation/v9/dsp.py` の `analyze_backing_space`（空間）
4. `source/src/mix_automation/v9/chain.py` の `v9_build_sends`・`v9_lead_sculpt_and_comp`
5. `source/src/mix_automation/v9/s1_export.py`（`.song` 構成）
6. `source/docs/evaluations/`（凌の評価）
7. `source/GEMINI.md`、`source/docs/HANDOVER_V9.md`、`source/docs/V9_DESIGN.md`、`source/docs/VST3_AND_STUDIO_ONE_HANDBOOK.md`
8. テスト: `source/tests/test_v9_engine.py`
