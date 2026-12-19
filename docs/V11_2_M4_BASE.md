# v11.2 M4 — `v11.2-base`（土台の浄化・Studio One 完全一致化）

- 実施日: 2026-12-19（Claude Opus 5.5）
- ブランチ: `claude/v11.2-m4-base`（M0 `claude/v11.2-m0-perceptual-metrics` の上）
- 設計: [V11_2_ARCHITECTURE_DESIGN.md](./V11_2_ARCHITECTURE_DESIGN.md) 第 1 章 R1〜R6・第 3 章・第 8 章 M4
- 使い方: `mix-auto v11-mix <曲> --slice --v11-2-base`（`--legacy-v11` で v11.0、指定なしで従来どおり v11.1）

## 1. 可逆スイッチ（`V11FeatureFlags`）

既定値は v11.1 のまま変えていない。`V11FeatureFlags.v11_2_base()` が M4 の組み合わせ。

| スイッチ | v11.2-base | 内容 |
| :--- | :-: | :--- |
| `dynamic_onset_tamer` | OFF | v11.1 の 4.4〜5.6 kHz 動的カット。母音核の 3〜6 kHz を 0.5〜1.4 dB 削って埋もれさせた（M0 実測）ため撤去 |
| `f0_adaptive_hpf` | OFF | `hpf_jnd_rule` に置き換え |
| `hpf_jnd_rule` | ON | 最低音域（F0 下位 10%）の基音の平均減衰が 1 JND（0.5 dB）以内に収まる最も高い HPF。70/160 Hz の上下限なし |
| `formant_aware_resonance` | ON | 共振ノッチは「無声摩擦音（/s/ /sh/ /ts/）にも同じ山がある＝マイク・部屋の固定の色」だけ。歌声のフォルマントは削らない。Soothe2 もこの確認済みの強さで判断 |
| `deesser_target_calibration` | ON | RX De-ess のしきい値を実レンジ（−60〜0 dB、旧アダプタは −18 dB で頭打ち）で、歯擦音の過多量 S が 1 JND に収まるよう実測較正。有声フレームの高域は 1 JND までしか削らない。過多がなければバイパス |
| `graph_first_parity` | ON | 下記 2 の 7 か所の Python / Studio One の差をなくす |
| `mid_occupancy_v2` | OFF | 修正版の値は計測・記録するが、v11 の 0〜1 への換算式が飽和する（snow mile で 1.0）ため M7 で X 指標側に移すまで使わない |
| `dynamic_lowmid_tamer` / `onset_based_comp1_attack` | ON | v11.1 のまま（ブラインドで悪化の証拠なし） |

## 2. Graph-First（`.song` と同じグラフをそのまま Python で鳴らす）

| 旧 v11 の差 | v11.2-base |
| :--- | :--- |
| 段ごとの Python だけの −18 dBFS 戻し | 廃止。RComp / C1 は残差を自分の Gain / Makeup に入れて再レンダー、CLA-3A は自分の Gain ノブで等ラウドネス較正 |
| Saturation Knob の Python だけの帯域分割 | `.song` と同じ全帯域インサート（実測で差の大半は +2.9 dB の音量のみ、形の差は ±0.3〜0.8 dB） |
| FX リターンの Python バターワース | `.song` と同じ Persistent Q を実際に通す（Delay にも追加） |
| Plate / Delay の numpy ダッキング | Studio One 純正 Compressor（サイドチェイン、Lead からの post-fader センド）＋ Python 双子。しきい値は旧ダッキングの歌唱中平均量に一致するよう較正 |
| Vocal Bus コンプと配置ゲインの順序 | 距離オートメーションは Lead のボリューム（書き出す折れ線そのもの）、配置は Vocal Bus のフェーダー（バスコンプの後）。センドとキーはオートメーション後の Lead から（2 パス目で再レンダー） |
| マスターの押し込みゲイン | Wave Breaker 自身の Drive に入れる。Python だけのクリップ保護も廃止 |

**未確認（要 Studio One 実機）**: 純正 Compressor の検出方式は非公開のため、Python 双子（フィードフォワード・ソフトニー・対数領域アタック／リリース）は暫定。下記 4 の書き出し照合で確定させる。

## 3. 3 曲のレンダーと試聴

- 出力: `data/outputs_v11/verify_v11_2_m4/<曲>/v11_2_base/`（`.song` 付き）
- 旧版の再現確認: `legacy_v11_0_recheck`（snow mile）を 2026-12-19 の旧版レンダーとヌル比較
- ブラインド: `data/outputs_v11/verify_v11_2_m4/blind_eval/`（v11.0 と v11.2-base、X/Y は曲ごとに乱数で割当、`blind_key.json`）。試聴前に各指標がどちらを良いと予測するかを `predictions_sealed.json` に封印

（数値は下の 5 に追記）

## 4. Studio One 書き出し照合（1 回だけ・ユーザー作業）

1. `data/outputs_v11/verify_v11_2_m4/<曲>/v11_2_base/<曲>_v11_live.song` を Studio One 5.5 で開く
2. ソング → ミックスダウンをエクスポート（WAV 24bit / 44.1 kHz、範囲はソングの先頭から最後まで）
3. 書き出した WAV を同じフォルダに置く → `scripts/analysis/compare_renders.py` で `<曲>_v11_mix.wav` とヌル比較

差が大きい場合は、純正 Compressor の双子と、プラグインの状態復元のどちらが原因かを段ごとのソロ書き出しで切り分ける。

## 5. 結果

### 5.1 旧版の再現性（可逆性の確認）

`--legacy-v11` で snow mile を再レンダーし、2026-12-19 の旧版と比較: **全段の較正値が完全一致**、波形差は −59 dB（リバーブ等のプラグイン自身の実行ごとの揺らぎ。聴感上は同一）。M0 / M4 の変更は旧経路の音を変えていない。

注意: 2026-12-19 の比較レンダーは各曲自身のアンカー意図を使っていた。意図を指定せずにレンダーすると全アンカーの混合予測になり別の音になる（`legacy_v11_0_blended_intent` はその確認用で、比較には使わない）。v11.2-base は 12-19 と同じ意図・キュー重みで固定してレンダーした。

### 5.2 v11.2-base の中身（3 曲、旧 v11.0 との差）

| | snow mile | エバ | demon's shot |
| :--- | :--- | :--- | :--- |
| HPF | 85 → **102.7 Hz**（F0_p10 162 Hz） | 85 → **117.1 Hz**（F0_p10 196 Hz） | 100 → **71.3 Hz**（F0_p10 109 Hz） |
| 共振ノッチ | 1010 / 1694 / 3009 Hz（−2.7 / −2.0 / −1.7）→ **1694 / 3009 Hz（−0.8 / −1.7）** | 1133 / 3009 / 1794 Hz（−2.7 / −1.7 / −1.6）→ **1510 Hz（−0.6）のみ** | なし → なし |
| Soothe2 | あり → **なし** | あり → **なし** | あり → あり（bright_harsh） |
| 直列コンプ GR | RComp 4.6 ＋ LA-2A **7.7**（旧 5.7） | CLA-76 4.3 ＋ LA-2A 7.9 | RComp 2.7 ＋ CLA-3A 6.9 |
| ディエッサー | しきい値 −16.4 dB、歯擦音 −5.2 dB（有声高域 −0.07） | −13.6 dB、−4.0 dB（−0.02） | −26.7 dB、−6.3 dB（−0.17） |
| Vocal Bus フェーダー | −0.83 dB | −3.92 dB | −0.28 dB |
| K-LUFS V−I | −2.48（旧 −2.12） | −1.20（旧 −1.04） | −0.17（旧 −0.40） |

- snow mile は Soothe2 と 1 kHz ノッチがなくなった分コンプへの入力の揺れが増え、出力の揺れ目標が同じため LA-2A の圧縮が 2 dB 深くなった。「上から潰す量を減らす」のは M5（音節ライド＋軽い直列コンプ）の役割。
- 声とオケの比は 3 曲とも旧版から 0.4 LU 以内（JND 0.5 dB 未満）。

### 5.3 処理時間（36 秒スライス 1 本）

| 段 | 秒 |
| :--- | :-: |
| 全曲の診断（F0・固定共振の確認を含む） | 36 |
| チェーン実行（実機 VST3 較正込み・2 パス目を含む） | 115〜122 |
| 音声読込・`.song` 書き出し | 3〜4 |

時間の大半は実機 VST3 の較正ループ。M1（Rust）・M3（常駐ホスト・ツイン較正）の主対象。

### 5.4 ブラインド試聴

- コンソール: `data/outputs_v11/verify_v11_2_m4/blind_eval/index.html`（`python -m http.server 8766 --bind 127.0.0.1 --directory data/outputs_v11/verify_v11_2_m4/blind_eval` → http://127.0.0.1:8766/ ）
- 判定結果と、封印した予測（`predictions_sealed.json`）との照合はこの下に追記する。
