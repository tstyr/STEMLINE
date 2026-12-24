# Windows CPU実機検証

> 以下のコマンドと環境は、記録した当時のPython版（v0.4まで）のものです。現在の手順は[README](../README.md)を参照してください。

実施日：2026-11-05。実曲での精度向上・MuScriptor公開Webサービス超えは未測定です。

同日追記：実録音バンド曲と対応MIDIを取得して行った追加比較は [band-benchmark.md](band-benchmark.md) を参照してください。以下は先に行った合成音・API操作の検証記録です。

## ソースの統合

引き継ぎ対象の `fe34211` にある修正優先順位・メモリ対策は、検証開始時のmain `7f741b5` に未収録でした。`feature/stem-first-optimizations` 上へmainの音色・奏法機能を統合し、両方を保持して確認しました。mainへの追加マージは行っていません。

## 実機と環境

- NucBox M8 / AMD Ryzen 5 PRO 6650H、Windows 11 Pro、ビルド26300。
- 物理RAM 16GiB、OSが利用可能な総RAMは約13.7GiB。開始時の空きRAMは約4.8GiB。
- 検証開始時の空き容量はC: 約11.7GiB、E: 約30.1GiB。
- 内蔵AMD Radeon Graphicsのドライバーは32.0.21045.20006。
- Web環境 `.venv`：Python 3.12.13、既存の `uv.lock` を変更せず同期。
- 推論環境 `.engine`：Python 3.12.13、torch 2.15.0+cpu / torchaudio 2.11.1+cpu。実際のimportと推論が成功。
- MuScriptorのコードは導入スクリプトの固定コミット `8a1ef88672cc23c26619adaff37ec48d82c0b906`、Demucs 4.0.1。
- モデルはローカルにある利用者の認証情報で取得可能なことを確認。利用条件への同意・認証情報の作成や変更は行っていない。

GPUの検証・GPU用ランタイム導入は利用者の指示で後日としました。外部GPUや有料APIへ音源を送信していません。

## 自動検証とWindows向け修正

以下をWindowsの既定文字コードの環境で実行し、196テスト成功。追加のPython UTF-8モード指定なしで通ることを確認しました。

```powershell
uv sync --frozen --extra test --extra evaluate
uv run --frozen --extra test --extra evaluate pytest -q
node --check web/app.js
node --check web/studio.js
node --check web/workspace.js
node --check web/tones.js
```

テスト内のUTF-8 JSONの読み書きがWindowsのcp932に依存していたため、encodingを明示しました。CIはUbuntuとWindowsの両方で実行する構成へ変更しました。既存依存パッケージの非推奨警告と、短い合成信号に対するlibrosa警告は残っています。

起動ポートを指定できるようにし、Windows仮想環境のPythonランチャーの子プロセスも検証して停止するようにしました。配布ZIPへ `evaluation/pipeline.py` とサンプルmanifestを含め、評価用のprivateディレクトリを含めない回帰テストを追加しました。

## small / mediumの実推論

入力は今回作成した6秒・44.1kHzステレオの合成ピアノ/ベースです。既知ノートをそのまま返す操作デモではなく、実際にDemucsとMuScriptorを実行しました。

入力SHA-256：`67078bbadfc8abff53d09658206c5d9203d5749ba48f2d665fd5aa48bc86b803`

両方ともCPU、stem分離、fast（shifts=0 / overlap=0.25）、ピアノとエレキベースを指定、memory_safe=true、工程キャッシュ無効。モデル重みは事前取得済みです。

| モデル | エンジン観測区間 | ピークプロセスRAM | 出力 |
| --- | ---: | ---: | --- |
| small | 11.486秒 | 約1.08GiB | ピアノ8音 |
| medium | 30.580秒 | 約2.55GiB | ピアノ8音・ベース10音 |

時間は `resources.json` の開始前〜完了の観測時刻差です。分離・モデル読み込み・採譜を含み、ジョブ待ち時間、Python/torch等の初期import、モデルの初回ダウンロードを含みません。mediumはsmallの後に同じ1ワーカーのキューで実行しました。

音数の増加を精度向上と判定していません。短い合成音の結果であり、歌入りの完成曲の精度・長時間の処理速度・実際のメモリ不足時の復帰を示すものではありません。

## APIを通した操作確認

HTTPでログインし、実際のアップロード→キュー→モデル推論→ファイル保存→出力を確認しました。

- 実推論で4つのstemが生成され、RAM計画と工程ごとの使用量が保存される。
- バンド/個別MIDI・MusicXMLのZIPを取得し、MIDI note_onの件数が保存ノート数と一致する。
- 実推論結果を別のプロジェクトへ復元し、音高・BPM・テンポ変更を編集して保存する。
- float WAVの分離音声を含めてZIP保存/再復元し、編集ノートとテンポ変更を保持する。
- 復元したプロジェクトからMIDIを出力し、編集した音高を確認する。
- 修正候補APIがstemの音声を調べる。未保存の重複ノートを検証用に渡すと候補として表示し、保存済みノートを自動変更しない。

ブラウザ操作ツールはWork設定で無効のため、クリック・描画・試聴の実操作は未検証です。APIでの確認をブラウザ実操作の成功とは扱っていません。VSTの実プラグイン試聴・歌唱の認識も今回の検証対象外です。

## このPCで再開する

8765番は既存の別アプリが利用していたため、STEMLINEは次のコマンドで8876番・1ワーカー・ループバック限定で起動します。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Start.ps1 -Port 8876
```

アクセスキーはローカルで読み込み、ブラウザのフラグメントからログインに使用して消去します。チャット・Git・検証結果には記載していません。`-NoBrowser` を付けるとブラウザを開かず起動します。

音源・モデル・生の検証JSONと出力は `.data` / `output/cpu-validation-20261105` に保持し、Gitや配布ZIPへ含めません。

## 実曲での比較準備

実曲と対応する正解MIDIは今回提供されていないため、実曲のonset/offset指標は未測定です。ローカルの `.data/benchmarks/real-template/manifest.json` に設定例を用意しました。配布ソースの `evaluation/pipeline.example.json` からも作成できます。

音源と正解MIDIをmanifestの `private/` に配置し、双方を同じ元音源タイムラインに揃えた後で実行してください。出力先は毎回新しい空ディレクトリにします。

```powershell
uv run --frozen --extra test --extra evaluate python -m evaluation.pipeline .data/benchmarks/real-template/manifest.json --output .data/benchmarks/real-small-001 --engine-python .engine/Scripts/python.exe --model small --device cpu --qualities fast standard --cache-mode cold
```

同じモデル・区間・楽器・キャッシュ条件で、直接採譜とstem分離後の採譜を比較します。モデルをmediumへ変える場合は別の出力先で同じ入力を使用します。公開サービスとの比較には別途、そのサービスから取得した同一音源のMIDIが必要です。
