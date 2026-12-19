# AGENTS.md — MIX Automation 開発エージェント共通エントリー

このリポジトリ（`C:\MIX_automation` / `devAsche/mix-automation`）で作業を開始するエージェント（T3 Code / Claude Code / Antigravity / Codex 等）は、まず以下の資料を順に読んで現在地と不変条件を把握してください。

1. **[docs/V11_2_ARCHITECTURE_DESIGN.md](docs/V11_2_ARCHITECTURE_DESIGN.md)** — **最新（2026-12-19）の `v11.2` 抜本アーキテクチャ設計書**。`v11.1` 真ブラインド試聴の敗因フォレンジック、知覚空間／審美座標／実装空間の 3 層分離、PC 内全 592 エントリ VST3 の客観監査（`Plugin Atlas`＋デジタルツイン）、固定値 0 化（P/D/A/E 4 層台帳）、Rust 高速聴覚コア（`mixcore`）＋常駐ホスト（`mixhostd`）、Studio One 5.5 Graph-First 1:1 設計、M0〜M9 段階実装計画。
2. **[docs/HANDOVER_T3_CODE_V11.md](docs/HANDOVER_T3_CODE_V11.md)** — **現行実装（`v11.0` / `v11.1`）の引継ぎ・実測履歴資料**。現行コードの構成、3 曲×4 ラウンド（計 12 回）＋`v11.1` 真ブラインド試聴結果、未コミット `v9/` 差分の取り扱い注意。
3. **[docs/V11_ARCHITECTURE_AND_CONTEXT.md](docs/V11_ARCHITECTURE_AND_CONTEXT.md)** — v9/v10 破綻の教訓、ユーザーとの議論で確定した 5 原則、OSS 調査、`v11` の設計思想。
4. **[GEMINI.md](GEMINI.md)** — プロジェクト全体の不変条件、ローカル実機環境（Windows / RTX 5060 Ti / Studio One 5.5）、VST3 規約。

## 最重要ガードレール（抜粋）
- 破壊的コマンド（`git checkout --`、ファイル削除等）は必ず事前確認を取る。特に `src/mix_automation/v9/` に残っている未コミットの実験差分を勝手に巻き戻したりコミットへ混ぜたりしないこと。
- 実機 VST3 を使う `mix-auto` レンダリングは必ず 1 曲／1 回ずつ直列実行すること（並列禁止）。
- 1 曲向けの対症療法（固定マジックナンバーや特定帯域の禁止ルール）を避け、複数曲で再現した物理・心理音響上の原因を構造的に解消すること。
- 変更後は `ruff` と `pytest`（`--basetemp C:\MIX_automation\.pytest_tmp_run`）で検証し、`devAsche/mix-automation` へ記録・プッシュすること。
