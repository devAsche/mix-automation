# R5b 1'（サビの埋もれを処理で直す）実装メモ

仕様: [spec_1prime.md](./spec_1prime.md)（6 章の差し替えが優先）。r5b モード = 区間地図（SectionMap）を渡したときだけ動く。渡さなければ R5 と出力がビット一致（`tests/test_v8_r5b_sections.py::test_r5_chain_bit_identical_without_section_map`、HEAD 77470cb の出力の sha256 と比較）。

## 使い方

- 初期値: `scripts/match/r5b_init.py` → `data/processed/v8r_sections/<曲>/init_r5b.json`（R5 の render の mix_report の knobs と VCA・LA-2A の較正値から換算。Fall in Love は R5 が無いのでエバから）。
- 探索: `scripts/match/run_match_fast.py <曲> --r5b --budget-min 20` → `data/outputs_v8r5b/knobs/<曲>.json`。
- レンダー: `mix-auto mix <曲> --engine v8 --r5b --v8-knobs <knobs.json> -o <別フォルダ>`。

**較正は初期値づくりにだけ使う。** r5b の探索中・レンダー中、RCompressor・CLA-76・LA-2A はつまみの値をそのまま設定する（GR は測って log に残すだけ）。

## チェーン（lead_tone の r5b 部分、`chain._comp_r5b`）

区間トリム（trim_db）→ Waves RCompressor 2 段直列（threshold = 入力の P.56 アクティブレベル + rcompN_thr_rel_db）→ Waves CLA-76 並列（ratio 4 固定、wet をアクティブレベルで dry に揃え、mix = cla76_mix_other + cla76_chorus_extra × chorus_env）→ UAD LA-2A（Peak Reduction をサビ用・それ以外用で 2 回レンダーし chorus_env で混ぜる）→ 戻し（restore_db、±1.5 dB）。ride の後に `section_post`（サビ頭・区間フェーダー）、ダブラーにサビ上乗せ。

## 段 A のつまみ（12 個、2026-11-28 の決定）

rcomp1_thr_rel_db・rcomp2_thr_rel_db（−24…+12）、rcomp2_makeup_db、rcomp_attack・rcomp_release（2 段共通、log 尺度）、rcomp_ratio、cla76_input、cla76_mix_other、cla76_chorus_extra、la2a_peak_reduct_other・la2a_peak_reduct_chorus、pre_level_strength。

固定したもの:
- rcomp1_makeup_db = 0（RComp 2 の threshold が入力レベルに付いてくるので効かない）
- la2a_gain = R5 の値（35）（後ろの lead_post_comp_trim で打ち消される）
- CLA-76 attack = 2・release = 7（1176 の目盛り 1〜7、7 が最速。プラグインの parameter はこの目盛りの値そのもの）。理由: 1176 の一般的な使い方：アタック遅め・リリース速めで子音の頭を通す。rulebook には時間の数値なし（2.7 は混ぜ量 8% のみ）。

探索の終わりに cla76_mix_other・cla76_chorus_extra が範囲の端にいるかを result に残す（final_at_limits）。探索中は GR の参照レンダーを省く（GR はエンジンのレンダーでだけ測る）。

## 初期値（r5b_init.py）

R5 の knobs を土台に、曲全体の front 出力（区間トリム込み）で較正: RComp 1・2 をそれぞれ GR 2.5 dB、RComp 2 の make-up = 2 段の GR の和（LA-2A が R5 と同じくらい叩かれるように）、LA-2A の Peak Reduction（サビ・それ以外とも）を GR 2.5 dB（凌さん「軽く何段か」）。

## 区間の境目

検出した境目から ±3 s 以内で最も近いリードの休み（0.25 s 以上）の中の、元の境目に最も近い点に置く（休みの始まり〜次の歌い出しの 0.1 s 前の範囲。元の境目が休みの中なら動かさない）。3 s より遠くには動かさない。区間が 5.5 s（検出器の最小区間）より短くなる移動はしない。

"sec" 項: 型の抜粋窓にこちら側のメインだけのフレームが 3 s 未満なら、その型は使わず（窓も足さない）、regions_r5b.json の section_excerpts.dropped に残す。

## Waves の使い回し（`scripts/analysis/waves_reuse_check.py`、2026-11-28）

| plugin | 別の音・設定を通した後の使い回し | 2 回目の新規読み込み |
|---|---|---|
| RCompressor Stereo | ビット一致 | ビット一致 |
| CLA-76 Stereo | ビット一致 | ビット一致 |

読み込みは 1 個 約 23〜25 s。match のワーカーは `chain.plugin_cache` で 1 回だけ読み込む。エンジンも RComp は 1 インスタンスで 2 段を通す。

## 時定数

- Softube VCA（R5 の換算用、`scripts/analysis/vca_time_constants.py`）: attack 0.25→2 ms、0.4→3、1→12、2→20、4→60 ms。release 0.25→50、1→104、2→136、4→212 ms。
- RCompressor の attack / release は実機の値が ms（attack 0.5〜500、release 5〜5000、既定 16 / 160 ms、ARC は既定のまま）。探索は log 尺度（`match.LOG_KNOBS`）。

---

# R5b 結果（2026-11-29、Claude 作業）

## 0. 「修正後」優先の読み込み

`pipeline.discover_song_assets`: 名前から「修正後」を除いて一致する旧ステムは読まない（`assets["stems_superseded"]`、mix_report `vocal_sources.stems_superseded`）。エバ: main 1〜3 は修正後だけ（旧 3 本は除外）。ファイルは消さない。

## 1'. プロの区間別の声−オケ差（`scripts/analysis/section_targets.py`）

定義: K 重みの声/オケのエネルギー比（dB）。対象はメインだけのフレーム（リード活動・非リード不活動）。区間は v7 の構造解析で、A・B メロは区別しない（verse）。rel = 型 − verse。

| 曲 | 本数 | サビ rel | quiet rel |
|---|---|---|---|
| エバ | 4 | +0.93 | +1.17 |
| L&D | 3 | +2.22 | −0.88 |
| FiL | 1 | −0.21 | +1.59 |
| 全曲の中央値 | | +0.93 | +1.17 |

**どちらを使うか:** 目的関数の "sec" 項は、曲ごとのプロ（その曲のカバー）と比べる。理由は、曲によって差が大きい（−0.2〜+2.2 dB）ためで、全曲の値は参考にだけ使う。FiL はカバーが 1 本だけで不安定。

**境目の精度:** 凌さんの発言と比べると 1〜2 s ずれていた。SFU のサビ入り 0:53 → 検出 0:54.3、エバ 1:31 の音数の変化 → 1:29.7、エバの歌い出し 0:20 → 0:22.3。そこでリードの休みに吸着させる（±3 s 以内）。エバ 2:15〜2:41 はメインの声が無い（旧・修正後とも無音）のに、Quiet/Chorus と判定される。トリムは活動 0 s なので 0。

## 1'. 探索（各 20 分、6 並列）

| 曲 | 初期値の距離 | 段 A 後 | 最終 | 段 A 評価数 / 世代 | 段 B 評価数 / 世代 |
|---|---|---|---|---|---|
| エバ | 1.29 | 0.574 | 0.574 | 72 / 6 | 36 / 3（改善なし） |
| FiL | 3.57 | 2.21 | 0.78 | 48 / 4（停滞） | 96 / 8 |

1 評価の時間: 段 A 25 s、段 B 8.5 s（エバ）。

| つまみ | エバ | FiL |
|---|---|---|
| RComp1 thr rel / RComp2 thr rel | +5.6 / −9.9 dB | −2.7 / **+11.9 dB（上限付近、実質かからない）** |
| RComp2 make-up | 7.6 dB | 7.8 dB |
| RComp attack / release / ratio | 4.1 ms / 79 ms / 3.5 | 8.8 ms / **11.9 ms** / 3.9 |
| CLA-76 input / mix（他・サビ） | −34.2 / 9% · 16% | −32.0 / 18% · 26% |
| LA-2A Peak Reduction 他 / サビ | 63 / 21 | 45 / 30 |
| ダブラー サビ上乗せ | 0 dB | **+5.6 dB** |
| サビ頭 / フェーダー サビ・quiet | 0 / 0・0 | +0.45 / −0.25・0.01 |
| vocal_offset_lu | +1.56 | −1.03 |

CLA-76 の mix は、両曲とも範囲の端に張り付いていない。

レンダーで測った GR（エバ）: RComp1 2.5 dB、**RComp2 12.4 dB**、LA-2A 2.1 dB。

## 1'. 区間ごとの声−オケ差（kVI、メインだけのフレーム、声 = lead_dry + 全センド）

| 曲 | 型 | プロ | R5 | R5b | プロ rel | R5 rel | R5b rel |
|---|---|---|---|---|---|---|---|
| エバ | verse | +1.32 | +1.94 | +1.00 | 0 | 0 | 0 |
| エバ | サビ | +2.53 | +1.24 | +2.16 | +0.93 | −0.71 | **+1.17** |
| エバ | quiet | +2.81 | +2.72 | +2.41 | +1.17 | +0.78 | +1.42 |
| FiL | verse | −2.65 | – | −2.37 | 0 | – | 0 |
| FiL | サビ | −2.87 | – | +0.48 | −0.21 | – | **+2.84** |
| FiL | quiet | −1.06 | – | −1.48 | +1.59 | – | +0.89 |

部分ラウドネス余裕 PLm（section_balance.py、VocalBus vs inst_ducked）: エバ サビ +10.1〜+10.9 dB、verse +8.3〜+9.8 dB。FiL サビ +8.6〜+10.1 dB、verse +6.7〜+8.2 dB。

どのつまみが効いたか（1 行）: エバのサビの改善は、主に LA-2A の区間別 Peak Reduction（サビ 21・他 63 → サビ以外をより強く押さえる）と CLA-76 のサビ上乗せで出ている。フェーダー・サビ頭・ダブラーは 0 のまま。FiL のサビは、ダブラー +5.6 dB とサビ頭で前に出すぎている（プロより +3 dB）。

## 2. 自動の補正 EQ（`v8/auto_eq.py`、`scripts/analysis/auto_eq_check.py`）

- 山の探し方: 250〜700 Hz と 2〜5 kHz は 1/12 oct LTAS − 1 oct 包絡、8〜14 kHz は 1/48 oct − 1/3 oct。しきい値はエバで決め（1.0 / 1.0 / 0.5 dB）、L&D で確かめた。帯域ごとの上限は 1・2・2。
- ゲイン・Q: 中低 −3.5 dB Q 2.5、2〜5 kHz −2 dB Q 3.5、8〜14 kHz −2 dB Q 3.3。足す帯域は作らない。
- 高域の幅広い帯域（8.3 kHz Q 0.6、−3〜0 dB）: Pultec は R5 の固定値のまま全曲同じ。帯域の量は、トーン処理前の声と元のオケの 6〜16 kHz の差 g から決める（**2 点だけの仮の規則**: g 5.10 → 正味 0 dB、g 8.07 → 正味 +1.5 dB、正味 0〜+2 dB に制限）。正味 = Pultec（+1.76 dB）+ この帯域、5〜16 kHz の平均（1 kHz 基準）。FiL で確かめる（FiL の g は 5.16 → −2.30 dB）。

Pultec（UAD EQP-1A、100 CPS boost 2 / atten 3、10 KCS、hf_q 4.5）単体の実測（5〜16 kHz の平均、1 kHz 基準）:

| hf boost | 0 | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|
| dB | +1.25 | +1.32 | +1.51 | +1.76 | +2.07 | +2.42 | +2.79 | +3.62 |

凌さんの設定との比較（凌さんが設定したときの声 = R5 の lead_dry）:

| 曲 | g | 8.3k 帯域 | 応答差 dB RMS（200 Hz〜16 kHz） | 凌の細い削りとの一致 | 凌に無い自動の削り |
|---|---|---|---|---|---|
| エバ | +5.10 | −2.34（凌 −2.55） | 1.45 | 3/5 | 583・3001 Hz |
| L&D | +8.07 | −0.35（凌 なし） | 0.69 | 3/4 | 583・2331 Hz |

エバの 3001 Hz は凌さんの 2666 Hz と 204 セント離れていて、一致の基準 200 セントをわずかに外れる。2〜5 kHz の 2 本目（エバ 1.67、L&D 1.61）は、しきい値では分けられない。

適用の順位（`correction_eq.resolve_source`）: 明示の `--correction-eq` > `profiles/correction_eq/index.json`（曲ごと: エバ・L&D）> `<voice>.json` > 自動。適用した EQ は `<出力>/correction_eq_applied.json` に書き、S1 書き出しの Persistent Q に入れる。

## 3. レンダーと .song

| 曲 | 補正 EQ | .song |
|---|---|---|
| エバ | 凌さんの設定（index） | `data\outputs_v8r5b\render\エバ_v8\s1_export\エバ_v8r5b.song` |
| FiL | 自動 | `data\outputs_v8r5b\render\Fall_in_Love_v8\s1_export\Fall_in_Love_v8r5b.song` |

元の状態は `_v8r5b_orig.song` に残してある。書き出しの確認（.song の経路、M/S コンプなし）: エバ LUFS 差 +0.11 LU、FiL +0.04 LU、どちらも check OK。

## Waves

WaveShell 14.12 から CLA-76・CLA-3A・C1・RCompressor・H-Delay・L1 を読める（ダイアログなし、1 個あたり約 25〜30 s）。CLA-2A は入っていない。14.17・14.19・14.21 のシェルは 2〜3 個しか含まない（Gemini 時代の監査が失敗した理由）。

## 判断が必要な点

1. **FiL のサビが前に出すぎている**（プロ比 +3 dB）。理由は 3 つ。
   - ダブラーのサビ上乗せ +5.6 dB。
   - FiL のプロは 1 本だけ（FemmeFatale）。
   - "sec" 項は、声 = lead + 全センドで測っているので、ダブラーを足すと数値上は「前に出た」ことになる。

   対策の候補: ダブラーのサビ上乗せの上限を下げる（例 +3 dB）、"sec" をドライのリードだけで測る、FiL は 2 本目のカバー（HonamiKanon）を R2 で通す。
2. **RComp の時間特性が曲で大きく違う。** FiL は release 12 ms と非常に速く、2 段目は実質かかっていない（thr +11.9）。エバは 2 段目の GR が 12.4 dB と深い。凌さんの「軽く何段か」とは合わない。
   - 候補: 各段の GR を 1〜4 dB に制限する罰を足す。release の下限を 30 ms に上げる。
3. 段 A が停滞しやすい（FiL は 4 世代で止まった）。つまみ 12 個に対して評価数が少ない。
4. エバ 2:15〜2:41（メインの声が無い区間）が Quiet/Chorus と判定される。この区間のトリムは 0 なので音には影響しないが、構造解析の型判定は改善の余地がある。
