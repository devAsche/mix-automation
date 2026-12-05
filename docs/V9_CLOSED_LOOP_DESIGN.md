# v9.13.0 設計書: ステイルマスク配置バグ修正・合算後統合ポリッシュ・音量揃え事前学習評価

## v9.13.0 の 3 つの進化
1. **配置段階のステイルマスク（`+1.1 LU` ズレ）バグの修正（`engine.py` / `dsp.py` / `config.py`）**:
   - 従来の `_render_stage_mix` は、コンプ・距離制御・EQ よりも**前**の生ボーカルから作った `active_mask` を使って `solve_vocal_balance_gain_db` と `Vocal Bus Glue` を較正していたため、心做しのようなダイナミックレンジの大きいバラードでは目標 `-0.30 LU` に対して実着地が `+0.81〜+1.01 LU` へ `+1.1 LU` もズレていました。
   - `perceptual_closed_loop >= 0.5` では処理後の `lead_base` から最新 `active_mask` を取り直すように修正し、目標曲線も耳で好評だった実着地水準（バラード約 `+0.62 LU`・ミドル約 `+0.85 LU`・高密度ロック約 `+1.37 LU`）へ整合させました。
2. **合算後ジョイント・マクロポリッシュ（`src/mix_automation/v9/macro_polish.py`）**:
   - リード・ハモリ・空間リターンをすべて合算した**実 Vocal Bus** に対して、厳格な安全幅（レベル `±0.65 dB`・空間 `±1.8 dB`）の中で `GlmpHi` / `MUR(int)` / `DRR` / `IACC_gap(M)` の残差を同時に整え、結果を Studio One のライブフェーダーへ 1:1 反映します。
3. **事前学習モデル評価のラウドネス正規化（`perceptual_metrics.py` / `fxenc_worker.py` / `fx_encoder_bridge.py`）**:
   - `v9_perceptual_audit_5.md` で判明した「音圧の高い旧マスター（`-8.7 LUFS`）が音圧の低いバラード（`-10.1 LUFS`）より `Audiobox PQ` や `Fx-Encoder++` で高く出てしまう問題」を解消するため、両モデルへの入力窓を評価直前にラウドネス揃え（`-14 LUFS` / `-16 dB RMS`）するよう統一しました。
