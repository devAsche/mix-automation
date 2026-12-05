# v9.12.3 設計書: 閉ループ EQ の最終配置基準化・倍音衝突のレベル不変化・Audiobox/FxEnc 修正

## v9.12.3 での 4 つの重要修正（`v9_perceptual_audit_3.md` 実測からの発見）

1. **閉ループ EQ の「未配置レベル計測バグ」修正（`perceptual_controller.py` / `engine.py`）**:
   - v9.12.0〜v9.12.1 では、`solve_closed_loop_tonal_glimpse_eq` が最終バランス配置（心做し `-3.38 dB`）より**前**の `+3.08 LU` 状態で `GlmpHi` を測っていたため、「すでに `0.47` と高い」と誤認して上中域の明瞭度補正を `0.0 dB` でスキップし、最終配置後に `0.359` まで落ちていました。
   - `target_k_vi_lu=space_plan.vocal_target_offset_lu` へ仮配置した状態で `GlmpHi`・`MUR(int)` を評価するよう修正し、奥へ引っ込めた状態でも粒立ちと歌詞の抜けが確保されるようにしました。
2. **倍音衝突アンマスキングのレベル不変化（`harmonic_collision_mid_unmask`）**:
   - v9.12.0〜v9.12.1 では声とオケの絶対レベル差により `mean_gr_900_4400_db = 0.103 dB` とほとんど効いていませんでした。フレームごとに帯域内平均パワーで正規化してから衝突度 `sqrt(Pk * Pm) / (0.5*(Pk+Pm))` を算出する方式へ改め、未配置レベル差に左右されず衝突倍音だけを的確に整理できるようにしました。
3. **Meta Audiobox Aesthetics の `torchcodec` エラー回避（`perceptual_metrics.py`）**:
   - ファイルパス渡し（内部で `torchaudio.load` → `torchcodec` 要求）をやめ、`soundfile` で読み込んだ最大 3 本の 15 秒アクティブ窓テンソル（`{"wav": tensor, "sample_rate": sr}`）を直接渡して平均化する形へ変更。追加パッケージ不要で動作します。
4. **Sony Fx-Encoder++ のプロ比較拡張（`fx_encoder_bridge.py` / `audit_v9_metrics.py`）**:
   - 従来の `.wav` 限定検索を `.wav` / `.flac` へ広げ、さらに `data/references/` のプロ 2mix 音源とも `Master.wav` を比較できるようにしました。なお、エバ（高密度ロック）の `VocalBus` にバラードの `VocalBus` を直接近づけるのは異ジャンル比較で逆効果になるため、`Master` 対プロ 2mix 群および同系統プロ曲との比較で評価します。
