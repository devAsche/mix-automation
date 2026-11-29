# v9 設計書: 決定論的ガードレール設計・役割別マルチプラグイン・Studio One 5.5 完結構成

## v9.2 での改善点（距離感の安定と「オケの内側への馴染み」の両立）

v9.1 で距離感の安定性は大きく改善した一方、両曲ともボーカルの主張が強すぎる印象が残りました。実測ログから 4 つの要因を特定し、v9.2 で一括調整しています。

1. **全体レベルの引き下げ（約 1.0 dB）**: v9.1 で `k_vi_lu` が `+0.75〜+0.81 LU`（全体 `voc_minus_inst_lu` はエバ `+1.35 LU`）まで上がっていたのを、`vocal_target_offset_lu = -0.35 LU` 基準へ下げてオケの内側へ収めます。
2. **サビ連動の控えめな Mid アンマスキング**: 上限を `1.2 -> 0.75 dB` に抑え、A・B メロでは `0.45` 倍（約 0.34 dB）へ弱めて「オケ中央に穴が開いて声が浮く」現象を防ぎます。
3. **空間の横幅と初期反射の馴染み改善**: v9.1 で `-18.2〜-18.3 dB` と極端にモノラルだったボーカルバスに対し、ダブラー（LPF 7.5 kHz）とルームの初期反射をわずかに増やし、ダッキングを `6.2〜6.4 -> 3.0〜5.0 dB` へ緩めて歌唱中もオケの空間へ溶け込ませます。
4. **語頭アタックの整えと 2mix グルー強化**: RComp アタック `22 -> 14 ms`、GR `2.2 -> 2.4 dB`、CLA-76 並列 `8/16% -> 5/11%`（GR 6.5 dB）、中域サチュ `18 -> 14%` で飛び出しを丸め、2mix 並列グルーを `GR 3.0 dB / Wet 36%` に深めて下げても埋もれない一体感を作ります。
5. **1 回でスイートスポットを探せる 3 段階馴染み A/B 書き出し**: `--v9-ablation` 時に `dry_stage0`・`blend_base`・`blend_tuck_-0.8dB`・`blend_front_+0.7dB` の 4 本を `-14 LUFS` 揃えで高速書き出しします（グルー較正の再利用で時短）。

---

## v9.4 での拡張（役割別マルチプラグイン ＆ Studio One 5.5 フル実プラグイン完結化）

「補正済み音声を投げて Studio One 5.5 内で完結して手直し・仕上げできる」および「各役割のプラグインを複数持ち、曲に合わせて使い分けられる」ことを目的に、以下を実装しています。

### 1. 役割別マルチプラグイン（`src/mix_automation/v9/plugin_slots.py`）
全 16 役割に対して手持ちの実機 VST3 プラグインを安全に差し替え可能にしました（一覧確認: `mix-auto list-v9-plugins`）。

| 役割（role） | 既定（`ryo_default`） | 選択可能なプラグイン |
| :--- | :--- | :--- |
| `sculpt_eq` | `persistent_q` | `persistent_q` |
| `level_comp1` / `level_comp2` | `waves_rcomp` | `waves_rcomp`, `waves_c1`, `vca_compressor`, `none` |
| `parallel_comp` | `waves_cla76` | `waves_cla76`, `vca_compressor`, `none` |
| `body_comp` | `uad_la2a` | `uad_la2a`, `waves_cla3a`, `waves_rcomp`, `none` |
| `color_eq` | `none` | `none`, `slick_eq`, `uad_pultec_eqp1a`, `uad_pultec_meq5` |
| `deesser` | `rx10_deess` | `rx10_deess`, `soothe2`, `none` |
| `mid_saturator` | `saturation_knob` | `saturation_knob`, `izotope_trash2`, `none` |
| `lead_limiter` | `khs_limiter` | `khs_limiter`, `waves_l1`, `none` |
| `doubler` | `vocal_doubler` | `vocal_doubler`, `waves_doubler2`, `none` |
| `room_reverb` | `phoenix_verb` | `phoenix_verb`, `none` |
| `main_reverb` | `rev_plate_140` | `rev_plate_140`, `exponential_r2`, `none` |
| `delay` | `khs_dual_delay` | `khs_dual_delay`, `waves_h_delay`, `dsp_delay`, `none` |
| `master_saturator` | `saturation_knob` | `saturation_knob`, `none` |
| `master_glue` | `vca_compressor` | `vca_compressor`, `waves_rcomp`, `none` |
| `master_limiter` | `wave_breaker` | `wave_breaker` |

- **曲別ラックプリセット（`--v9-rack`）**: `ryo_default`（既定）、`clean_c1`（C1 ×2 + CLA-3A + L1）、`ballad_silky`（SlickEQ + soothe2 + R2 + H-Delay）、`rock_punch`（RComp + VCA + CLA-76 + CLA-3A + L1）、`fast_vca`（高速テスト用）、およびオケ密度から自動選択する `auto`。
- **個別上書き**: `--v9-plugin body_comp=waves_cla3a --v9-plugin main_reverb=exponential_r2` や `--v9-plugins-json <file.json>` で任意の役割だけ差し替え可能。

### 2. Studio One 5.5 フル実プラグイン完結書き出し（`--v9-s1-mode live` 既定）
レンダー時に較正済み VST3 インスタンスからネイティブ Steinberg `.vstpreset`（JUCE `<VST3PluginState>` リーク 0 件）を `PresetCollector` で直接キャプチャし、追加ロード時間ゼロで `.song` へ展開します。

- **`Vocal Lead`**（1ch モノラルトラック、出力先: ステレオ `Vocal Bus`）:
  - RX 掃除＋音節マイクロレベリング済みのクリーンなモノラル波形（`-18 dBFS` 較正基準）を、セクション境界ごとに分割した **編集可能なクリップゲインイベント**（`AudioEvent`）として配置。
  - インサートに選択ラックの全実機プラグイン（`Persistent Q` → 均しコンプ×2 [`RCompressor Mono` / `C1 comp Mono` 自動選択] → オプトコンプ [`LA-2A` / `CLA-3A Mono`] → [任意カラー EQ] → ディエッサー → リミッター [`kHs Limiter` / `L1 limiter Mono`] → 手直し用 `Persistent Q` [1.8 kHz パンチバンド OFF 仕込み]）を直列展開。
  - 各直列コンプは実測 GR 分のユニティメイクアップを実プラグインへ書き込むため、Studio One 内でも後段の入力レベルが Python 較正時と一致。
  - ポストフェーダーセンドから全 6 本の FX チャンネルへ配線。
- **`Vocal Bus`**（`AudioGroupChannel`、出力先: `メイン`）:
  - `Vocal Lead` と全 FX チャンネルを束ね、フェーダー 1 本で声と空間のまとまりを上下微調整できる構成。
- **独立ライブ FX チャンネル**（`AudioEffectChannel`、出力先: `Vocal Bus`、`soloSafe=1`）:
  - `FX Parallel Comp`、`FX Mid Saturation`（`Persistent Q 240Hz-4kHz` + サチュ）、`FX Doubler`（ダブラー + `Persistent Q` Mid -6 dB / 7.5 kHz LPF）、`FX Room`、`FX Plate`、`FX Delay`（各リターンに実機 `Persistent Q` 帯域フィルター付き）。
- **補助・比較トラック**: `Inst (Unmasked)`、ミュート済みの `Inst (Raw Ref)`、`Lead (Raw Backup)`、`Ref v9 (pre-master)`。
- **マスター（`メイン`）**: `Saturation Knob` → 並列グルー → `Wave Breaker`（較正済み `drive_db` 入り）。
