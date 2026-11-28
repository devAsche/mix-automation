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
