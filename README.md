# STEMLINE

音程バーと色変わり歌詞付きの動画は「カラオケ制作」から作成できます。[カラオケ制作の手順](docs/karaoke.md)

完成曲を楽器別MIDIへ変換する、個人用のWebワークベンチ。
**目標はMuScriptor公開Webサービスの精度を超えること。現時点では未達成・未検証です。**

[仕様書](docs/specification.md) に精度の合格条件、処理PCへの接続、開発段階を記載しています。

v0.3の出力・テンポ・専門処理・範囲編集・歌詞再同期・TAB・GPU管理・再開は [Studioの操作手順](docs/studio-v03.md) を参照してください。
v0.4の部分再採譜・プロジェクト保存/復元・導入チェックリスト・外部GPU予算は [ワークスペースの追加機能](docs/workspace-v04.md) を参照してください。精度分析はデバッグ用にまとめています。
[Windows実機でのCPU検証記録](docs/windows-cpu-verification.md)：small/mediumの合成音での実推論、編集・復元・修正候補のAPI確認と実測RAM。GPUは未検証です。
[実録音バンド曲と対応MIDIの比較](docs/band-benchmark.md)：MulTTiPopの3区間を使い、直接採譜とstem分離後の採譜をCPUで測定する手順と結果。
[伴奏判別のF1修正と6区間の再測定](docs/f1-improvement.md)：元の3曲で改善、追加testでは退行も確認。従来方式との切り替えと全測定値を記録しています。
[ドラム・ベースの専門モデルと候補の統合](docs/band-experts.md)：調整に使っていない49曲での結果、採用しなかった方法、残る課題。
[Rustへの移行](docs/rust-port.md)：v0.5で本体をPythonからRustへ書き換えた際の、速度・容量・出力の比較と、以前の版からの更新手順。

## 現在の実装

- 日本語Web UI、スマートフォン対応、解析履歴・進行状況・中止・再実行。
- Demucsで4パートにstem分離してからMuScriptorで楽器別採譜する標準経路と、原曲の直接採譜との比較。両方と専門モデルを1つにまとめる「高精度」が画面の既定です。
- ドラム・ベースの専門モデル（任意導入）。ドラムは5種類の打楽器と強弱を出力します。
- NVIDIA / AMD Radeonの両方で同じ推論エンジン（DirectX 12）を使うGPU処理。PythonやPyTorchは不要です。
- パートごとの候補選択、ノート編集・保存、簡易MIDI試聴、楽器別MIDIのZIP出力。
- エンジン診断、このPCからはキー不要・外部接続はアクセスキー認証、Tailscale Serve用の接続スクリプト。
- 正解MIDIと公開サービス出力を比較する評価ツール。
- 任意のRunPod / 自前GPU APIに接続するアダプターと、配置用のワーカー。
- 歌詞の自動抽出・入力歌詞の同期、行の編集と再生表示、LRC/SRT/VTT/TXT/JSON出力、日本語歌詞のMIDI埋め込み。
- 楽器・区間を指定した別ジョブでの再採譜、変更内容の確認・反映、競合検出と反映の取り消し。
- 音源・採譜候補・編集・歌詞・テンポ・解析設定のプロジェクトZIP保存と、別プロジェクトへの復元。
- 読み取り専用の導入チェックリスト、外部GPUの予算確保・新規送信停止・手入力による料金確認。
- 分離音と採譜MIDIを使い、登録済みVST音源・エフェクトの近い設定を探索する「音色合わせ」（実験的）。シンセ・ギター・ベース・ドラムに対応し、最大3候補の試聴・設定ZIPを出力します。探索済み候補で最大30秒を複数パート再演奏し、分離ボーカルを重ねたWAVも作成できます。帯域別の強弱・左右の広がりを原音に合わせ、VST設定はstateと明示的なパラメータ値で復元します。[導入と制限](docs/tone-matching.md)。
- ギター・ベースの[奏法指定](docs/articulations.md)：パームミュート、ハンマリング/プリング、単音のスライド/ベンド/ビブラート、スラップ等をノートへ手動指定。音源ごとのキースイッチ・CC登録でVST再生に反映し、プロジェクトや楽譜にも注記を保存します。奏法の自動判定ではありません。
- 解析結果の上部にある「VST演奏をエクスポート」から、採譜・編集済みのパートをWAV・FLAC・MP3で個別取得できます。全パートの「分離ボーカルを伴奏に重ねる」では、分離した歌声の単体と、VST伴奏を合わせたミックスも出力します。分離済みの歌声がなければ書き出し時に分離します。Windowsでは `scripts/Install-AudioExport.ps1` で補完音源を準備します。登録済みの音色プロファイルがあるパートはそのVSTチェーンが優先されます。
- 専用音源は処理PCの `.data/audio-vst/configuration.json` でパート別に設定できます。Windowsでは `scripts/Configure-DedicatedAudioVst.py` が、配置済みのDrumlaboohとsfizz用のキット・音源を試奏し、音が出ることを確認してから登録します。[専用音源の配置](docs/tone-matching.md#専用音源での演奏書き出し)

外部GPUと歌詞の設定は [追加機能の手順](docs/cloud-and-lyrics.md) を参照してください。
外部GPUは既定で無効です。契約・APIキー・ワーカー配置後に利用を開始できます。有料APIへの接続試験は未実施です。

AI推論には処理PCへのエンジン導入と、利用者自身によるHugging Faceのモデル利用条件への同意が必要です。
モデルを導入しなくても、画面の「操作デモ」で保存・編集・出力を確認できます。デモはAI推論ではありません。
公開サービスに対する精度優位と、外出先からの実接続は未検証です。

## 帰宅後：処理PCで起動

配布ZIP（`output/stemline-0.5.0.zip`、約8MB）をWindows 11 PCへコピー・展開します。ZIPには実行ファイルが入っているので、開発ツールは不要です。
[Visual C++ 再頒布可能パッケージ](https://aka.ms/vs/17/release/vc_redist.x64.exe)がない場合は、`Setup.ps1` が案内します。
認証情報はPCごとに作成します。`.data` を別PCへコピーしないでください。

```powershell
# 展開したフォルダーで実行。推論エンジン・FFmpeg・日本語辞書（計約135MB）を取得して起動します
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Setup.ps1

# ドラム・ベースの専門モデルも使う場合
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Install-Engine.ps1 -WithBandModels
```

ソースから使う場合は、[Rust](https://rustup.rs/)（`winget install --id Rustlang.Rustup -e`）と、
[Visual Studio Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe) の「C++によるデスクトップ開発」が必要です。
同じ `Setup.ps1` がビルドしてから導入します。以前のPython版からの更新は[移行手順](docs/rust-port.md#以前の版からの更新)を参照してください。

セットアップ後は、フォルダー直下の `Start-STEMLINE.bat` をダブルクリックすると、STEMLINEが起動し、既定のブラウザーが開きます。PC専用の `.data/Start-Local.ps1` がある場合は、そのGPU設定とポートを使います。

8765番を別アプリが使用している場合は、`Setup.ps1 -NoStart` で準備し、`Start.ps1 -Port 8876` で起動します。`Connect-Tailscale.ps1` と `Register-Startup.ps1` にも同じ `-Port 8876` を指定してください。起動スクリプトは選択したポートを診断用の `STEMLINE_PORT` に設定し、別アプリのポートを変更・停止しません。

Hugging Faceで使うモデルの利用条件に同意し、処理PCのターミナルでログインします。
トークンはチャットやWeb UIへ貼らず、次のコマンドの入力欄に入力してください（画面には表示されません）。

```powershell
.\stemline.exe login
```

モデル：[small](https://huggingface.co/MuScriptor/muscriptor-small) / [medium](https://huggingface.co/MuScriptor/muscriptor-medium) / [large](https://huggingface.co/MuScriptor/muscriptor-large)

取得済みのモデルは `.data/models/muscriptor-large.safetensors`（small / mediumも同様）に置くと、STEMLINEがそのファイルを使用します。以前 `hf auth login` でログインした情報と、取得済みのモデルはそのまま使えます。

画面の「接続・設定 → 再診断」を実行し、small・CPU・stem分離して採譜・30秒から確認します。
初回のモデル取得が成功するまでは、Hugging Faceへのログインだけで推論成功とは判定しません。

## 外出先から接続

処理するPC自身で `http://127.0.0.1:8765`（ポート指定時はその番号）を直接開く場合は、アクセスキーは不要です。`localhost` / `::1` からの直接接続も同様です。起動スクリプトはキーをURLへ含めません。
Tailscale等のプロキシ経由・別のPCからの接続では、以下のアクセスキー認証を使用します。

1. 処理PC・自分のPC・スマホにTailscaleを入れ、同じtailnetでログインします。
2. 処理PCで以下を実行します。必要に応じて表示されるHTTPSの許可画面を完了します。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Connect-Tailscale.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Show-AccessKey.ps1
```

3. 外出先端末でTailscaleを接続し、表示された `https://処理PC名.tailnet名.ts.net` を開きます。
4. 処理PCで表示したSTEMLINEアクセスキーを入力します。解析・編集・取得はブラウザで操作します。

ルーターのポート開放は不要です。Funnelによる一般公開は行いません。
処理PCは起動したままにし、Windowsの電源設定でスリープを無効にしてください。
ログオン時の自動起動を希望する場合：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Register-Startup.ps1
```

これはログオン時の起動です。電源投入直後・ログオン前に動くWindowsサービスではありません。
Tailscaleを切った端末から到達できないことも確認してください。
外部接続を停止する場合は処理PCで `tailscale serve reset` を実行します。

## GPU実行（NVIDIA / AMD Radeon）

推論にはMicrosoftの[ONNX Runtime](https://onnxruntime.ai/)（DirectML版）を使います。DirectX 12に対応したGPUなら、
NVIDIAでもRadeonでも同じ実行ファイルと同じ設定で動きます。CUDA・ROCm・PyTorchの導入は不要で、GPUのドライバーだけを新しくしてください。

- 複数のGPUがある場合は、専用メモリが最も多いものを使います。環境変数 `STEMLINE_GPU` にGPU名の一部（例：`7600`）を設定すると選択できます。
- 画面の「CPU」を選ぶと、GPUを使わずに処理します。
- 採譜モデルのうち重みが2GBを超えるもの（large）は半精度、それ以外は全精度で計算します。`STEMLINE_PRECISION` を `half` / `full` にすると固定できます。
- `.\stemline.exe check` で、認識しているGPUを表示します。

GTX 1070とRX 7600で確認した範囲と、まだ確認していない範囲は[Rustへの移行](docs/rust-port.md#gpuの確認状況)に記載しています。

## ドラム・ベースの専門モデル

導入すると、分離したドラムとベースを専用の採譜モデルで処理します。未導入なら従来どおり動作します。
画面の「採譜方法」で **高精度** を選ぶと、原曲の直接採譜・分離後の採譜・専門モデルを1つの候補に統合します。
実測値、採用しなかった方法、残る課題は [バンド採譜の精度改善](docs/band-experts.md) にまとめています。

| モデル | 取得元 | ライセンス |
| --- | --- | --- |
| ドラム | [ADTOF](https://github.com/MZehren/ADTOF)（約5MB） | **CC BY-NC-SA 4.0（非営利のみ・継承）** |
| ベース | [xavriley/midi-transcription-models](https://huggingface.co/xavriley/midi-transcription-models)（約99MB） | MIT |

重みはSTEMLINEに同梱せず、`Install-Engine.ps1 -WithBandModels` で各配布元の固定版をSHA-256で照合して `.data/models/band` に保存します。
「ドラム・ベースの専門モデル」を「専門モデルだけで採譜」にすると、Hugging Faceへのログインなしでドラムとベースだけを採譜できます。

## 精度比較

```powershell
.\stemline.exe evaluate compare evaluation/manifest.json --output evaluation/report.json
```

`evaluation/manifest.example.json` を複製し、同一音源に対する正解MIDI・公開Webサービス出力・候補MIDIを指定します。
公開Webサービスで使われるモデルは不明なら不明と記録します。ローカルモデルをbaselineの代わりにしません。
評価では楽器分類、ノート開始、ノート終了、曲単位の差の信頼区間を確認します。
自動指標の合格だけでは、修正作業の時間や実機試験を含む最終目標達成とはしません。

## 開発と検証

```powershell
cargo test --profile quick       # 単体テストと、記録済みの応答との比較
cargo run --profile quick -- serve --port 8765
```

`tests/contract` は、Python版の最後の版が同じデータに返した応答の記録です。APIの応答・保存ファイル・出力音声を、この記録と比べます。
テストにはFFmpegと、NumPyの入ったPythonが必要です（VSTを鳴らす部分を、テスト用の小さな音源に置き換えるため）。
FFmpegは `stemline install` で `.data/runtime` に入れたものを `STEMLINE_FFMPEG` で、Pythonは `STEMLINE_TEST_PYTHON` で指定できます。

Pythonが残っているのは次の2か所だけで、どちらも通常の利用では不要です。

- `vst/host.py` と `scripts/*.py`：VST音源を鳴らすDawDreamerがPythonのモジュールとしてだけ提供されているため。`Install-Tones.ps1` が専用の環境 `.tones` に入れます。
- `cloud/`：貸しGPU（Linux / NVIDIA）で動かす任意のワーカー。料金が発生する環境でしか確認できないため、書き換えていません。

MIDI変換は「stem分離して採譜」が標準です。分離モデル（Demucs）は初回に自動で取得します。
「音源分離して比較」は分離後の採譜に加えて原曲も直接採譜します。分離候補が既定出力です。
分離品質・無音省略・伴奏の追加分離は「分離品質・専門処理・再開・GPU利用条件」で調整できます。
分離による精度向上は未検証のため、同一音源の正解MIDIとの比較が必要です。
[8項目の最適化と実機での精度・時間比較](docs/pipeline-optimization.md)に実施手順をまとめています。
[音漏れ・修正候補の優先表示・メモリ対策](docs/review-and-memory.md)も利用できます。

保存先は `.data`（環境変数 `STEMLINE_DATA` で変更可）。推論エンジンを別場所に置く場合は `STEMLINE_ONNXRUNTIME` に `onnxruntime.dll` の場所を設定します。
サーバー再起動後はログインし直します。解析結果は保持し、中断した解析は手動再実行できます。
v0.3ではテンポ・拍子推定、テンポ変更の手動補正、楽譜MusicXML・PDF・TABに対応します。
PDFにはMuseScore 4が必要です。音色合わせは別途VST・初期state・探索パラメータの登録が必要で、忠実な復元精度とWindows実機互換性は未検証です。既存のMIDI試聴は簡易音源のままです。

配布ZIPの作成：`powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Make-Package.ps1`

MuScriptorのモデルはCC BY-NC 4.0。初期構成は個人の非商用利用向けです。

