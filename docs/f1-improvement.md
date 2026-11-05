# 伴奏の楽器判別修正とF1再測定

2026-11-05。比較元は `dc7c30d`。モデル重みは変更していません。

## 結果と採用範囲

otherへ31種類の楽器をまとめて指定すると、smallが余分なパートを出し、mediumではギターが消える問題を確認しました。
楽器未指定の場合は伴奏を自動判別させ、その後に対応楽器だけを残す処理へ変更しました。楽器を明示的に指定した採譜、ボーカル・ベース・ドラムの処理は維持しています。

全曲を同じ区間・モデル・分離設定・参照MIDIで比較しました。数値は実際に出力したMIDIを再読込して採点した、楽器込みonset micro F1です。

| 対象 | 改善前 | 改善後 | 原曲の直接採譜 |
| --- | ---: | ---: | ---: |
| small / 元のdev 3区間 | 0.2495 | 0.3803 | 0.5205 |
| medium / 元のdev 3区間 | 0.3357 | 0.4068 | 0.5400 |
| small / 追加test 3区間 | 0.2635 | 0.2479 | 0.1859 |
| small / 6区間を合算 | 0.2536 | 0.3397 | 0.4163 |

**元の3曲では改善しましたが、test 3区間の主指標は退行しました。** smallの6区間合計では8.6ポイント増えていますが、主にdev側の改善によるものです。全般的な精度向上・公開MuScriptor超えの達成とは扱いません。

有音程onset+offset F1は、devでsmallが0.0298→0.0632、mediumが0.0440→0.0899。testはsmallが0.2271→0.1858でした。
smallの楽器不問onset F1も、devで0.4412→0.4171へ低下しています。改善は楽器分類を含む指標を中心としたもので、音高・音長を含むすべての指標が向上したわけではありません。

新設定を標準とし、詳細の「伴奏の楽器判別」から「従来方式（比較用）」へ戻せるようにしました。APIでは `accompaniment_auto=false` です。
キャッシュは楽器指定が異なる採譜だけを再計算し、同じ分離音・他パートの採譜は再利用できます。既存の編集・プロジェクトを上書きする変更はありません。

## 曲別の結果

| 曲 | small 前 | small 後 | medium 前 | medium 後 |
| --- | ---: | ---: | ---: | ---: |
| Bon Jovi / Living On A Prayer | 0.1484 | 0.2722 | 0.3055 | 0.3209 |
| Nirvana / Smells Like Teen Spirit | 0.5685 | 0.5773 | 0.4277 | 0.3854 |
| The Clash / Should I Stay or Should I Go | 0.2826 | 0.4242 | 0.3390 | 0.4696 |
| Muse / New Born | 0.2535 | 0.1984 | 未測定 | 未測定 |
| Metallica / Fade To Black | 0.3158 | 0.4706 | 未測定 | 未測定 |
| Radiohead / No Surprises | 0.2466 | 0.2178 | 未測定 | 未測定 |

MIDI出力時には同音・同時刻の重複整理と音長の切り詰めが入ります。内部ノート配列で測ったsmall/devの0.3799等と、上のMIDI再読込後の値はわずかに異なります。

## 追加データと測定条件

元の3区間は[前回の記録](band-benchmark.md)と同じものです。
追加分も [MulTTiPop](https://huggingface.co/datasets/gclef-cmu/multtipop) の固定revision `341cd7f31d29d092862fe7bdd49f9ccdce7825b0` から取得しました。

| test ID | 曲・区間 | 秒数 | 参照ノート数 |
| --- | --- | ---: | ---: |
| LAgQMKprgyO | Muse / New Born / Instrumental | 13.500 | 234 |
| KexEONDLm_B | Metallica / Fade To Black / Verse | 9.590 | 98 |
| ZbgOByGwmnY | Radiohead / No Surprises / Intro | 13.777 | 173 |

合計6区間は約89.92秒、参照1,791ノートです。追加の3曲は結果を見る前にバンド・区間とMIDIの妥当性で選び、IDの順序も保存しました。
参照MIDIは公式metadataのSHA-256と照合し、音声・正解・クリップのハッシュ一致を確認しています。録音とMIDIはローカルのみで保持し、Git・配布ZIPへ収録していません。利用条件と引用は前回の記録を参照してください。

Windows 11 / Ryzen 5 PRO 6650H / RAM 16GiB、small/mediumのCPU float32、Demucs htdemucs standard、工程キャッシュ無効、モデル取得済みで実行しました。採点は50msのonset許容・50centの音高許容、offsetは音長20%または50msの大きい方です。
旧test経路は `dc7c30d` の独立したdetached worktreeで実行しました。
修正後testの分離候補は、後述の自動選択試行が保存した `candidates.separated` を再採点しています。自動選択結果を新しい標準の結果として使っていません。伴奏判別処理は試行と採用版で同じです。

追加testの結果を見て、伴奏判別の閾値やモデルを調整していません。ただし最終的な試行の採否には結果を利用しています。3曲だけで一般化を判断できず、今後これらを調整に使えば別の評価用曲が必要です。
複数実験・テストの同時実行があったため、今回は速度改善を主張しません。処理時間・RAMの生データはローカルの各 `resources.json` と評価レポートに保持しています。

## 不採用とした試行

- 原曲とstemを既存スコアで自動選択し、僅差は原曲を残す方式：devのsmallでは0.5205でしたが、追加testで0.1866まで低下しました。Muse/Radiohead等で分離の方が良い候補を採れず、標準化は不採用です。製品の既存の任意自動選択の挙動は変更していません。
- 原曲が見つけた楽器だけで伴奏stemを制約する試行：元のdev区間で一貫した改善が得られず、不採用です。

次の課題は、原曲に存在しない楽器を一律に捨てず、分離候補の信頼性を評価できる候補選択と、ギター音色の分類です。今回の6区間の正解ノートを推論時へ渡す選択、曲名・ID別の分岐、評価のための正解MIDIの書き換えは行っていません。

## このPCで確認する

STEMLINE `http://127.0.0.1:8876` の履歴へ、`【F1改善比較】` の6プロジェクトを新規追加しました。改善前・改善後・直接採譜と参照MIDIを楽器ごとに切り替えられます。
元の3曲にはsmall/mediumの両モデル、testの3曲にはsmallを入れています。ブラウザの描画・試聴は未確認ですが、API経由でプロジェクトの復元と各候補のMIDI出力がローカルの出力バイト列と一致することを確認しました。

出力は `output/f1-improvement-20261105/<ID>/` のMIDIと `comparison.stemline.zip`。公式の `reference.mid` は無変更です。
UIの参照候補では未対応GM名を同じ番号の `program_N` 表記に変換していますが、採点には公式MIDIを使用しています。
[詳細な測定JSON](benchmarks/f1-routing-20261105.json)には全楽器のTP・precision/recall・onset/offset指標、入力と出力のハッシュ、不採用試行の指標を含めています。

Webサーバーを再起動した後、現在のAPIからNirvanaのsmall/compare/CPUジョブを新規実行し、分離候補の内部onset F1が0.5714で再現しました。MIDI再読込後の0.5773とは重複整理の分だけ異なります。

## 再現コマンド

```powershell
uv run --frozen --extra test --extra evaluate python -m evaluation.multtipop --output .data/benchmarks/f1-test --split test --song-ids LAgQMKprgyO KexEONDLm_B ZbgOByGwmnY --download-audio

$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:HF_HUB_OFFLINE='1'
uv run --frozen --extra test --extra evaluate python -m evaluation.pipeline .data/benchmarks/f1-test/manifest.json --output .data/benchmarks/new-routing-run --engine-python .engine/Scripts/python.exe --model small --device cpu --qualities standard --cache-mode cold
```

従来の楽器指定方式は、別の空の出力先へ `--legacy-accompaniment` を付けて実行します。調整や対照比較には `--auto-select` を付けず、同じモデル・区間・キャッシュ条件を維持してください。

自動テスト207件成功。JavaScript構文チェック、従来方式から新方式へのキャッシュ切り替え、明示的な楽器指定、他stemの混入防止、設定を含むプロジェクト復元を確認しました。
