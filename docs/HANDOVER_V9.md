# v9 開発引継ぎメモ（2026-11-30、チャット版 Gemini -> Antigravity）

## 背景と方針転換
v8（R4〜R5b）まで続けていた「他人のプロカバーとの数値距離を CMA-ES でブラックボックス最適化する」アプローチは、数値が良化しても耳で悪化する（R5b の Fall in Love でダブラー +5.6 dB、RComp release 12 ms、2 段目 GR 12.4 dB 等）報酬ハッキングに陥っていた。
そのため、既存の v7 / v8 を一切壊さない独立エンジン `--engine v9` を新設し、1 曲数分で決定論的に「破綻せずオケに混ざる 85 点の Studio One セッション」を立ち上げる設計へ切り替えた。

## ここまでの変遷（エバ・Fall in Love での実曲検証）
- **v9.0**: 音節マイクロレベリング、オケ対比＋共鳴ノッチ＋動的低中域 EQ（Pultec 高域ブースト撤廃）、安全ガードレール付きコンプ（RComp x2 -> CLA-76 並列 -> LA-2A）、Mid 限定アンマスキング、オケ解析空間計画、100% 実機 VST3 マスターを実装。Fall in Love は声質が理想に近づき 85% 近くまで改善したが、実装ミス（`section_drive_envelope` の未戻し `trim_db`、LA-2A サビ側のメイクアップ欠如、全体中央値での音節均し、K-LUFS と帯域比の混在）により両曲とも A・B メロが浮き、サビが約 4 LU 埋もれた。
- **v9.1**: 上記 4 点をすべて修正し、セクション内音節レベリング、LA-2A サビ側レベル補償、コンプ後段のセクション別バランス仕上げ、CLA-76 実測 8 dB GR 較正を導入。試聴の結果、**距離感の安定性は大きく改善**した一方、両曲とも**ボーカルの主張が強すぎる**状態になった（エバ `voc_minus_inst_lu +1.35 LU`、Fall in Love `+0.75 LU`、`vocal_side_mid_db -18.2 dB` と狭く、Mid アンマスキング 1.2 dB が常時効いていたため）。
- **v9.2（最新コード・実曲試聴前）**: 距離感の安定を保ったままオケの内側へ馴染ませる調整を実装済み（単体テスト 14 件 PASS、ruff 0 件）。
  - 全体配置基準を `vocal_target_offset_lu = -0.35 LU` へ引き下げ（約 -1.0 dB）。
  - Mid アンマスキングを上限 `0.75 dB` に抑え、サビ以外は `0.45` 倍へ弱める区間連動を追加。
  - RComp アタック `14 ms`・GR `2.4 dB`、CLA-76 並列 `5/11%`（GR `6.5 dB`）、2mix 並列グルー `GR 3.0 dB / Wet 36%` で下げても埋もれない密度と接着感を確保。
  - ダブラー（LPF 7.5 kHz）とルームを少し足し、空間ダッキングを `3.0-5.0 dB` へ緩めて幅と馴染みを改善。
  - `--v9-ablation` で `dry_stage0` / `blend_base` / `blend_tuck_-0.8dB` / `blend_front_+0.7dB` の 4 本（-14 LUFS）を書き出す構成へ変更。

## 変更ファイルと検証コマンド
- `src/mix_automation/v9/`（`__init__.py`, `config.py`, `dsp.py`, `chain.py`, `engine.py`, `s1_export.py`）
- `src/mix_automation/cli.py`（`--engine v9` および `--v9-*` オプション追加）
- `scripts/s1/export_v9_song.py`
- `tests/test_v9_engine.py`（14 テスト）、`tests/test_v8_foundation.py`（未知エンジン例を `"v9"` -> `"v99"` に更新）
- `docs/V9_DESIGN.md`

検証: `.venv\Scripts\python.exe scripts\dev_check.py`（ruff 基準 129 件から増加 0、pytest 全通過）
