# v11.3 計画書の測定スクリプト

[docs/V11_3_PLAN.md](../../../docs/V11_3_PLAN.md) の 1 章と 8.3 の数字を出したもの。出力は短い表だけ。

中間ファイルは `data/processed/v11_3/`（コミットしない）。`compression_depth.py render` は 4 曲で約 3 GB 使うので、別の場所に置くときは環境変数 `V11_3_WORK` を設定する。既存の出力とプロファイルは読むだけで、変更しない。

| スクリプト | 内容 | 計画書 | 時間・条件 |
| :--- | :--- | :-: | :--- |
| `slice_vs_full.py [曲]` | 判定に使った抜粋の M5 と、フル尺の M5 が同じ音かを比べる | 1.1 | 1 曲 約 1 分。先に下の `render --only A_base B_M5` |
| `ride_drift.py [曲]` | 音節ごとの音量調整が、36 秒の抜粋とフル尺で同じ動きになるか。M5 と `opus_v11_3` の局所版を比べる | 1.1、8.2-1a | 1 曲 約 1 分。レンダー不要 |
| `metric_record.py` | 耳の台帳と、すべての指標の成績表。まぐれの水準、0.5 dB 以上の差だけの成績、「聞き取りやすい方」「近い方」と勝敗の関係 | 1.2 | 初回 約 5 分、GPU |
| `lyric_clarity.py ref <曲>` | リードから歌詞を書き起こす | 1.3 | 1 曲 約 1 分、GPU |
| `lyric_clarity.py moves <曲> [--model small]` | 何を動かすと聞き取りやすさが変わるか。フェーダーの目盛りは曲ごとに測って `fader_curves.json` に残す | 1.3 | 1 曲 約 3 分、GPU。先に下の `render` |
| `compression_depth.py render <曲>` | 圧縮とライドの組み合わせ 6 通りをフル尺で | 1.4 | 1 通り 約 100 秒、**実機 VST3。ほかのレンダーと同時に走らせない** |
| `compression_depth.py report / why / quiet <曲>` | 比較表／効いている所の切り分け／静かな所を持ち上げる試作 | 1.4 | 各 1〜2 分、GPU |
| `compression_depth.py targets` | 2 段目のコンプが目標に届いた回数（手元の全レンダー） | 1.4 | 数秒 |
| `section_balance.py <曲>` | 区間ごとの声−オケと、1〜4 kHz でオケより下に沈む音節 | 1.5、1.9 | 1 曲 約 20 秒。先に `render --only A_base B_M5` |
| `intake_audit.py [フォルダ]` | 読み込みの検査 | 1.5 | 8 曲で約 3 分 |
| `render_time.py [曲]` | 待ち時間の内訳、9 指標の計算時間、プラグインの使い回しの確認 | 1.6 | 約 5 分、**実機 VST3** |
| `planner_constants.py [--list]` | `planner.py` のどの固定値で設定が変わるか（5 曲と架空の 9 曲） | 1.7 | 約 4 分 |
| `listening_design.py` | 採用と資格の決まり、試聴回数の計算 | 1.8、5.2、8.3 | 約 3 分 |

例:

```powershell
.venv\Scripts\python.exe scripts\analysis\v11_3\metric_record.py
.venv\Scripts\python.exe scripts\analysis\v11_3\compression_depth.py render "snow mile"
.venv\Scripts\python.exe scripts\analysis\v11_3\compression_depth.py report "snow mile"
```

曲名は `common.py` の `SONGS` にあるものだけ。`心做し` と `ラブ&デストロイ` は未調整の確認用に取ってあるので、`intake_audit.py` 以外では使わない。
