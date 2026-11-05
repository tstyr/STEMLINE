# 実録音バンド曲と対応MIDIのCPU比較

2026-11-05。Windows / Ryzen 5 PRO 6650H / RAM 16GiBでの開発用測定。
本書は修正前 `dc7c30d` の記録です。[伴奏判別修正後の6区間比較](f1-improvement.md)を追加しました。
この比較はローカルの直接採譜とstem分離後の採譜の比較です。公開Webサービスの出力との比較ではありません。

## 使用データ

[MulTTiPop](https://gclef-cmu.org/multtipop/) のdev splitから、次の3区間を使用しました。
単純な合成テスト音ではなく、指定されたYouTube動画の実録音です。音源全曲を保存せず、metadataで指定された区間のみを取得しています。

| ID | アーティスト / 曲 | 区間 | 秒数 | 正解MIDIのノート数 |
| --- | --- | --- | ---: | ---: |
| Abm_bYrLoak | Bon Jovi / Living On A Prayer | Chorus | 16.506 | 450 |
| JkmZBLQamqn | Nirvana / Smells Like Teen Spirit | Instrumental | 9.327 | 77 |
| ROmNKwQzgNw | The Clash / Should I Stay or Should I Go | Verse | 26.817 | 759 |

合計約52.65秒・1,286ノート。楽曲・区間の選択は推論前に行い、結果を見て有利な曲へ変更していません。
事前確認したThe Policeの `nZgWprEVxry` とWeezerの `ANmprMlnxyM` は、ドラムのnote-offが欠けていたため除外しました。正解データの自動補修は行っていません。

データの取得元は [gclef-cmu/multtipop](https://huggingface.co/datasets/gclef-cmu/multtipop)、固定revisionは `341cd7f31d29d092862fe7bdd49f9ccdce7825b0`。
各 `aligned.mid` のSHA-256を公式 `meta.json` と照合しました。音源は44.1kHz・16bit・ステレオWAVへ変換し、指定区間との長さの差が0.1秒以内であることを確認しています。

MIDI/metadataはCC-BY-4.0、録音の権利は元の権利者に帰属します。音源・MIDI・取得ログはローカルの `.data/benchmarks/` のみに保存し、Git・配布ZIPへ収録しません。学習には使用しません。
引用：Nathan Pruyne, Benjamin Stoler, William Chen, Chien-yu Huang, Shinji Watanabe, Chris Donahue, “MulTTiPop: A Multitrack Transcription Dataset for Pop Music”, 2026, [arXiv:2607.08756](https://arxiv.org/abs/2607.08756)。元のLakh MIDI DatasetはColin Raffelによるものです。

## 比較条件

- 各モデル内で、同じWAVバイト列・正解MIDI・区間を直接採譜と分離採譜へ渡しました。
- MuScriptor small / medium、CPU、float32、batch_size=1、prelude_forcing=true。
- 標準分離：Demucs htdemucs、shifts=1 / overlap=0.5 / segment=7、4パート。
- `instruments=[]`。正解MIDIから楽器一覧を与えません。分離経路の内部ルーティングは実装どおりです。
- `specialists=false`、`auto_select=false`、`refine_other=false`、`memory_safe=true`。
- cold：工程キャッシュ無効、ヒット0。重みは取得済み。HF_HUB_OFFLINE=1で推論しました。
- OMP/MKLのスレッド数は4。推論は1件ずつ実行しました。GPU・有料APIは使用していません。

onsetは50ms、音高は50centの許容、1対1の最大マッチングです。
onset+offsetはドラムを除き、終了時刻の許容を正解音長の20%または50msの大きい方とします。
集計値は全曲のTP・正解数・予測数を足して計算したmicro F1です。MIDIのGMプログラムを既存の楽器グループへ対応させ、参照ラベルを手作業で変更していません。
音声区間外の予測onsetを除き、区間末尾を超えるoffsetを切り詰めて採点します。

時間はエンジンの子プロセス起動から終了までで、Python/torchのimport、モデル読み込み、分離、採譜を含みます。ダウンロード・ジョブ待ち時間は含みません。
各条件1回の観測で、OSキャッシュや常駐アプリの影響があります。smallのThe Clash分離採譜中は自動テストも実行したため、厳密な速度ベンチマークではありません。

## 測定結果

**この3区間では、分離経路は直接採譜を上回りませんでした。** small / mediumの両方で、3曲すべての楽器込みonset F1が低下しました。
出力したMIDIを再読込して採点し、今回の条件では内部ノート配列の集計値と一致することを確認しました。

| モデル / 経路 | 楽器込みonset F1 | 楽器不問onset F1 | 有音程onset+offset F1 | 総処理時間 | 最大プロセスRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| small / 直接 | 0.5205 | 0.5482 | 0.0866 | 82.6秒 | 0.98GiB |
| small / 分離 | 0.2495 | 0.4412 | 0.0298 | 202.0秒 | 1.24GiB |
| medium / 直接 | 0.5400 | 0.5629 | 0.1061 | 201.2秒 | 2.50GiB |
| medium / 分離 | 0.3357 | 0.3865 | 0.0440 | 279.9秒 | 2.75GiB |

F1は正答率そのものではありません。正解数はonsetで1,286、有音程onset+offsetで1,018です。
楽器不問onsetも音高の一致を必要とし、ドラムを含む既存の評価定義です。

| 曲 | small 直接 | small 分離 | medium 直接 | medium 分離 |
| --- | ---: | ---: | ---: | ---: |
| Bon Jovi | 0.3083 | 0.1484 | 0.3279 | 0.3055 |
| Nirvana | 0.6383 | 0.5685 | 0.6349 | 0.4277 |
| The Clash | 0.6343 | 0.2826 | 0.6565 | 0.3390 |

主要楽器のonset micro F1：

| 楽器 | small 直接 | small 分離 | medium 直接 | medium 分離 |
| --- | ---: | ---: | ---: | ---: |
| ドラム | 0.7719 | 0.7299 | 0.7568 | 0.7238 |
| エレキベース | 0.8493 | 0.7405 | 0.8690 | 0.7266 |
| 歪みギター | 0.4359 | 0.1011 | 0.4848 | 0.0000 |

smallの分離経路は予測数が808→1,488へ増え、precisionが0.675→0.233へ低下しました。アコギ・クリーンギター・シンセ等への振り分けも増えています。
mediumの分離経路は814→525音へ減り、recallが0.441→0.236へ低下しました。特にotherからギター等のノートが出ず、全体の出力がドラム・ベース・ボーカルのみになっています。
分離アーティファクト、モデルの入力分布、楽器指定の影響等を切り分ける必要があります。モデルのサイズだけで品質を断定せず、このデータでは速度に対してmedium直接採譜の改善幅は限定的と判断します。

追加の切り分けとして、Nirvanaの同一other stem（SHA-256一致）をmediumで楽器指定なしに採譜すると、歪みギター19音が出ました。標準経路の31楽器を指定したother採譜は0音でした。
したがって、この区間のギター欠落には楽器指定の影響が確認でき、otherへの広い楽器リスト指定を最初に見直す根拠が得られました。これは1区間の診断で、修正後の精度向上を検証したものではありません。製品の採譜経路は変更しておらず、この追加実行を上の集計へ混ぜていません。

全楽器・各区間のonset/offset、TP/precision/recall、時間、RAM、ハッシュは [測定JSON](benchmarks/multtipop-dev3-cpu-20261105.json) に保存しました。
推論元のserverコードは両モデルで同一です。small開始後に取得スクリプトを追加したため、評価ツール全体のsource hashは異なります。JSONには共通serverコードのhashも記録しています。

## ローカルで比較する

実行中のSTEMLINE（このPCは `http://127.0.0.1:8876`）の履歴へ、`【バンド評価】` で始まる3つのプロジェクトを追加しました。
各プロジェクトに公開参照MIDI・small直接/分離・medium直接/分離の5候補と、原曲区間・4stemを入れています。楽器ごとの候補を切り替えて確認できます。
APIで候補のノート件数とMIDIダウンロードを確認しました。ブラウザの描画・操作・試聴は未確認です。

`output/band-validation-20261105/<ID>/` に各候補のMIDIと `comparison.stemline.zip`、全体の `metrics.json` と `web-projects.json` を保存しました。
`reference.mid` は公式の元MIDIをそのまま保持しています。UIから参照候補をMIDIへ再出力すると標準の同音重複整理が入るため、評価の正解には取得した元MIDIを使います。
ユーザーの既存プロジェクトの上書き・削除や、製品の標準経路・モデル重みの変更は行っていません。

## 再実行

Python 3.12 / uv / Node 22以上と、導入済みのCPU推論環境を使用します。
取得スクリプトは固定revisionのMIDIを照合し、既存ファイルが異なる場合は上書きせず停止します。

```powershell
uv run --frozen --extra test --extra evaluate python -m evaluation.multtipop --output .data/benchmarks/multtipop-dev-3 --download-audio

$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
$env:HF_HUB_OFFLINE='1'
uv run --frozen --extra test --extra evaluate python -m evaluation.pipeline .data/benchmarks/multtipop-dev-3/manifest.json --output .data/benchmarks/new-small-run --engine-python .engine/Scripts/python.exe --model small --device cpu --qualities standard --cache-mode cold
```

mediumは別の空の出力先へ `--model medium` で実行します。`--download-audio` を省略すると、指定された各フォルダーにある `audio.wav` を検証します。
ダウンロード用のyt-dlpはuvxの隔離環境で起動し、アプリのロックファイル・依存関係は変更しません。取得ログには一時URL等が含まれるため公開しません。

## 解釈上の制約

正解はコミュニティ由来のMIDIを実録音へ時間整列したものです。パートの欠落・重複、実際の音色とは異なる代理のGMラベル、音長や整列の誤差があり得ます。
実際に参照MIDIには、同一音型のacoustic/electric bass、歌メロに相当する可能性のあるflutes/bassoon等のラベルが含まれます。ここでは正解を推測で書き換えません。

3曲のdev区間は代表性のあるholdout評価ではなく、歌入り全曲・日本語曲・奏法・歌詞同期の評価でもありません。
このデータで改善方法を調整した場合、別の未使用曲で再検証が必要です。今回の結果だけでMuScriptor公開サービスに対する優位性や、全バンド曲への一般化を主張しません。
