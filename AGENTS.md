# AGENTS.md — MIX Automation 開発エージェント共通エントリー

このリポジトリ（`C:\MIX_automation` / `devAsche/mix-automation`）で作業を開始するエージェント（T3 Code / Claude Code / Antigravity / Codex 等）は、まず以下の資料を順に読んで現在地と不変条件を把握してください。

1. **[docs/HANDOVER_T3_CODE_V11.md](docs/HANDOVER_T3_CODE_V11.md)** — **最新（2026-12-19）の引継ぎ資料**。現行主力エンジン `v11` の構成、3 曲×4 ラウンド（計 12 回）のブラインド試聴アンカー結果、3 曲横断で確定した次の構造改修リスト、未コミット `v9/` 差分の取り扱い注意。
2. **[docs/V11_ARCHITECTURE_AND_CONTEXT.md](docs/V11_ARCHITECTURE_AND_CONTEXT.md)** — v9/v10 破綻の教訓、ユーザーとの議論で確定した 5 原則、OSS 調査、`v11` の設計思想。
3. **[GEMINI.md](GEMINI.md)** — プロジェクト全体の不変条件、ローカル実機環境（Windows / RTX 5060 Ti / Studio One 5.5）、VST3 規約。

## 最重要ガードレール（抜粋）
- 破壊的コマンド（`git checkout --`、ファイル削除等）は必ず事前確認を取る。特に `src/mix_automation/v9/` に残っている未コミットの実験差分を勝手に巻き戻したりコミットへ混ぜたりしないこと。
- 実機 VST3 を使う `mix-auto` レンダリングは必ず 1 曲／1 回ずつ直列実行すること（並列禁止）。
- 1 曲向けの対症療法（固定マジックナンバーや特定帯域の禁止ルール）を避け、複数曲で再現した物理・心理音響上の原因を構造的に解消すること。
- 変更後は `ruff` と `pytest`（`--basetemp C:\MIX_automation\.pytest_tmp_run`）で検証し、`devAsche/mix-automation` へ記録・プッシュすること。
