# v11.2 Harmony lanes（スイッチ `harmony_lanes`）

2026-12-19、demon's shot の録り直し（main1/main2 ＋ ハモ 4 本）で、v11 エンジンがリード以外のボーカルステム（ダブル・ハモ・オクターブ・コーラス）を**読み込んだうえで捨てていた**ことが判明した（`load_song_audio_pair` は lead_mono だけを返す）。設計書 3.1 の「Harmony / Double Lanes（存在時: AudioTrack → Harm Bus）」の最小実装を入れた。

## 仕組み（`src/mix_automation/v11_2/harmony.py`）

- リード以外の全ステムを 1 本ずつトラックにする。役割はファイル名（`_classify_filename_role`）、名前で決まらなければ従来どおりリードとの音程差（`_infer_role_by_pitch_offset`）で決める。
- 各トラックはフェーダーとセンターパンだけを持ち、インサートは入れない。行き先は `Harmony Bus`（AudioGroupChannel、インサートなし）→ メイン。Python レンダーと `.song` は同じグラフになる（モノラルは Studio One のパン則 −3.01 dB をかけ、ステレオは等倍）。
- フェーダー値 ＝ リードの聴こえ上のアクティブラウドネス（Lead チャンネル × オートメーション × Vocal Bus フェーダー）＋ 相対値 − そのレーン自身のアクティブラウドネス。上限は Studio One フェーダー最大の +10 dB（超えたら `fader_limited` を記録）。
- 相対値は A 層の暫定値。音程ハモ・ダブルは `HARMONY_REL_LEAD_DB = −8 LU`、オクターブ（上下）は `OCTAVE_REL_LEAD_DB = −12 LU`（オクターブはリードと融合して音色を変えるので一段下げる）。ブラインド試聴ではまだ決めていない。
- ハモ自体の処理（EQ・コンプ・ディエッサー・パン・空間）はまだ行わない（次のマイルストーン以降）。

## 可逆性

- `V11FeatureFlags.harmony_lanes`。`v11_2_base()`（既定）で ON、`--v11-1` / `--legacy-v11` では OFF。
- `mix-auto v11-mix … --no-harmony-lanes` で従来どおりハモを落とす。
- ハモのステムがない曲では何も変わらない。

## 出力

- `s1_stems/Harmony_NN.wav`（無加工の元レベル）、`.song` に `Harm <名前>` トラックと `Harmony Bus`。
- `v11_report.json` の stage_log `harmony_lanes` に、レーンごとの役割・相対値・フェーダー・ラウドネスを記録。

## 2026-12-19 の録り直しの扱い

`data/raw/demon's shot/` には旧テイク（`main 1` / `main 2`、12/18）と新テイク（`main1` / `main2` / ハモ 4 本、12/19）が同居している。両者は別録音（相関 ≈ 0）で、そのまま回すと新旧のリードが混ざる。raw には触らず、新テイクとオケだけを `data/v11_inputs/20261219_retake/demon's shot/` にコピーして入力にした。

ユーザーはこの出力を Studio One で手直しする。ただし手直しは「こう聴こえるといい」という音のスケッチで、チェーンの正解ではない。手直し後のパラメータや数値は目標値として扱わず、聴感上の方向（声の前後・明るさ・アタック・空間）だけを読み取り、ブラインド試聴で確かめる仮説にとどめる。
