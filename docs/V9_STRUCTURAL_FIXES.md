# v9.14.0 設計書: 構造バグの整理（次段階の 3 指標組み込み前の土台整備）

## 可逆性の保証
- `V9Profile.perceptual_closed_loop = 0.0` を指定すると、前段 EQ・`SlickEQ` の縮小・閉ループ距離制御・閉ループ EQ・合算後ポリッシュがすべてバイパスされ、`v9.11.0` の開ループ挙動へ戻せます。
- 既存の `tests/test_v9_*.py` をすべて無修正で維持しつつ、`tests/test_v9_14_structural_fixes.py` を追加しています。

## 整理した 5 つの構造バグ
1. **Vocal Bus Glue の `-0.9 dB` 挿入損失ズレと配置目標の引き上げすぎ修正（`chain.py` / `macro_polish.py`）**:
   - `_calibrate_vca` が Softube VCA の `neutral` 挿入損失を含めずにメイクアップしていたため、マスター（`vb_placed`）と未 glue ステム・`perceptual_audit` が常に約 `+0.9 dB` ズレていました。実入力対実出力の減衰量（`gr_db(x, cal.audio)`）でユニティゲインを合わせるよう修正し、`clean_post_chain_target_kvi_lu` も本来の奥まった配置水準（バラード `-0.20 LU`・ミドル `+0.05 LU`・高密度ロック `+0.80 LU`）へ戻しました。
2. **ハイの三重ブースト解消と張り上げ高域ガード＋Soothe2 収束修正（`dsp.py` / `chain.py` / `perceptual_controller.py`）**:
   - 閉ループ有効時は前段の開ループ固定ハイブースト（`backing_guided_eq_profile` と `SlickEQ` 高域）を `0.48x` へ抑えて後段の閉ループ EQ に役割を一元化し、閉ループ側も `max_glimpse_boost_db = 1.8 dB` に引き締めつつ `5.4 kHz` 動的ハイガードを追加しました。`Soothe2` の探索下限も `0.4 -> 0.1` へ広げて未収束張り付きを解消しています。
3. **空間の二重閉ループブースト廃止（`engine.py` / `macro_polish.py`）**:
   - ハモリ合算前の単独 `v9_12_closed_loop_space` を廃止し、ハモリを含めた全 Vocal Bus 合算後の `solve_post_assembly_joint_polish` 1 回だけで空間 `DRR / IACC_gap` とレベル微調整（`±0.45 dB`）を閉じる構造へ一本化しました。
4. **オケ物理タイトさの LRA 誤判定修正と波形の太さ・固定感復元（`perceptual_controller.py` / `config.py`）**:
   - `measure_backing_dynamic_tightness` を曲全体ではなく上位 40% 高エネルギーフレーム（サビ相当）の 300–4000 Hz クレスト＋250 ms ローカル変動幅へ改め、落ちサビが静かな曲でコンプが不当に緩むバグを解消しました。クリッパーはオフのまま、`rcomp1/2`・並列 `CLA-76`・`micro_level` を胴体密度が保てる水準へ整えています。
5. **オク上ハモリ（`super_octave`）専用ロール化とハモリ 13 dB 暴れ修正（`harmony.py`）**:
   - `+9 st` 以上を `super_octave` へ分離（HPF `420 Hz`・LPF `3800 Hz`・`2.5 kHz -2.2 dB`・`-14.5 dB / N`）し、リードのハイを汚さない構造にしました。あわせてハモリのプリ正規化を P56 基準、フェーダー較正を共通アクティブ区間の上位 50% K 重みエネルギー基準へ改め、トラック間の 13 dB 暴れを防いでいます。
