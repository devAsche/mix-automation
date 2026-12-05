# v9 知覚・物理・事前学習モデル統合オーディット（v9.12.2）

## 収録コンポーネント
1. **物理・聴覚指標（`src/mix_automation/v9/perceptual_metrics.py`）**: 上向きマスキング込み ERB `MUR`・グリンプス比・5 帯域パーセンタイル・倍音衝突指数・粒立ち・`DistIQR`・`DRR / C50 / IACC_gap`。
2. **Sony Fx-Encoder++ GPU ブリッジ（`src/mix_automation/v9/fx_encoder_bridge.py` + `scripts/analysis/fxenc_worker.py`）**:
   - メインの `.venv` を汚さず、専用環境 `.venv_fxenc`（Python 3.10 / CUDA 12.8）をサブプロセス経由で 1 バッチ呼び出しし、44.1 kHz アクティブ 10 秒窓最大 4 区間の平均から 128 次元 FX 埋め込みを抽出・キャッシュ（`data/processed/fxenc_cache.json`）。
   - `data/processed/roformer_stems/` のプロ分離ボーカル群（44 曲）との上位 5 曲コサイン類似度（`ProTop5`）、重心類似度（`ProCent`）、およびエバ `v9.8.0` アンカー類似度（`Eva9.8`）を算出。
3. **Meta Audiobox Aesthetics 連携**: `--pretrained` 指定時に `PQ / PC / CE / CU` を併記。未導入や例外時は理由を明示。
4. **v9.12.2 単体コーラス／奇数ハモリ左右対称修正（`harmony.py`）**: 単体コーラス（心做し `Choir1` 等）が左 `-0.48` に片寄っていたバグを修正し、`pan_lr = 0.0`（中央）＋対称ステレオ `FX Doubler` センド（`-3.0 dB`）で左右バランスよく広がるよう変更。

## 実行コマンド（読み取り専用）
```powershell
.\.venv\Scripts\python.exe scripts\analysis\audit_v9_metrics.py --pretrained
```
