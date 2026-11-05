# 分離音から近い音色を探す（実験的）

シンセ・ギター・ベースの採譜済みMIDIを、処理PCに導入したVST音源とエフェクトで鳴らし、分離音と比較して設定を探索します。
初版は学習済みの音色推定モデルを使用せず、初期設定を基準とする離散パラメータ探索です。
音の一致・元の機材や設定の特定・汎用的な奏法推定は保証しません。
無料VSTを利用できますが、音源やライブラリは同梱・自動取得しません。

## 処理PCで一度だけ行う準備

Windows 11・64bit・Python 3.12を想定します。アプリとは独立した`.tones`環境へ導入するため、採譜エンジンのPyTorchを変更しません。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Install-Tones.ps1
```

無料の音源候補：

| 用途 | 候補 | 注意 |
| --- | --- | --- |
| シンセ | [Vital Basic](https://vital.audio/) | 初期パッチを準備する |
| エレキギター | [Standard Guitar](https://unreal-instruments.wixsite.com/unreal-instruments/standard-guitar)を[sforzando](https://www.plogue.com/products/sforzando.html)で再生 | 先に音源を読み込み、演奏音域を確認する |
| ベース | [Ample Bass P Lite](https://www.amplesound.net/en/download.asp) | Lite版の奏法・音域の制限に従う |
| ギター／ベースのアンプ | [Neural Amp Modeler](https://www.neuralampmodeler.com/)など | モデル・必要ならキャビネットIRも先に準備する |

これらすべてのプラグインの実機互換性は未検証です。DawDreamerで読み込めるVSTと、ホストへ公開されるパラメータだけが対象です。
無料製品でも配布条件は別々なので、導入元の条件を確認してください。

### 初期音色とパラメータ名を保存

STEMLINEのフォルダーで実行します。パスは実際の配置へ変更してください。

```powershell
New-Item -ItemType Directory -Force .\tone-states
.\.tones\Scripts\python.exe -m server.tone_worker --inspect 'C:\Program Files\Common Files\VST3\Vital.vst3' --edit --save-state .\tone-states\vital.state > .\tone-states\vital-parameters.json
```

GUIが開いたら最初の音色を設定し、GUIを閉じるとstateとパラメータ一覧を保存します。
サンプル音源ではここでサンプルを読み込み、アンプではモデルやIRを読み込みます。
GUIのログが出る製品では出力JSONの前にログが混じる場合があります。

### プロファイルを登録

`docs/tone-profiles.example.json`を`.data/tone-profiles.json`へコピーします。
`STEMLINE_DATA`を設定している場合は、その保存先へ配置します。
プラグインとstateを絶対パスへ変更し、`REPLACE_WITH_EXACT_PARAMETER_NAME`を一覧中の正確なパラメータ名へ置き換えます。
値は画面のHzやdBではなく、DawDreamerの正規化された0〜1です。スイッチも有効な値を明示します。
初めはフィルター・エンベロープ・歪み・EQなど、3〜5個のパラメータに限定してください。

`chain`の先頭をMIDI音源、2番目以降をオーディオエフェクトにします。各要素にplugin・state・searchを設定します。
ギター・ベースは音源のstateとアンプのstateを別に用意してください。探索しないエフェクトは`"search": []`にできます。
音源が奏法をホストパラメータで公開していれば探索対象にできますが、キースイッチの自動生成・弦選択・奏法の音符単位推定は初版にはありません。
異なる楽器・奏法・アンプを比較する場合は別プロファイルとして登録し、それぞれ探索してください。

対応楽器名：`acoustic_guitar`, `clean_electric_guitar`, `distorted_electric_guitar`, `acoustic_bass`, `electric_bass`, `synth_lead`, `synth_pad`, `synth_strings`。
プロファイルは処理PC上で編集する設定です。ブラウザから任意のVSTパス・state・コードを受け取りません。

別の場所を使う場合は、起動前に`STEMLINE_TONE_PROFILES`へ設定ファイルの絶対パス、`STEMLINE_TONE_PYTHON`へ専用Pythonのパスを設定します。
標準では`.tones`、次に既存の採譜エンジンのPythonを使います。

## 画面での操作

1. stem分離して採譜し、対象パートのノートを修正します。ベースはbass、ギターは「伴奏の追加分離」のguitarを推奨します。
2. 解析結果の「音色合わせ」で導入状態を更新します。
3. 対象パート・分離音・プロファイルを選びます。音が鳴り始める少し前から0.25〜12秒の区間を指定します。
4. 12〜96回で探索し、最大3候補を比較元と聴き比べます。候補数は異なる設定の数で減る場合があります。
5. 「音色設定・試聴・MIDIのZIP」を取得します。音符や既存の採譜候補は変更しません。

探索はローカルのみで、外部GPUへ送信しません。1回につき最大256音、全体で同時1件、5分で終了します。
中止・プラグインの異常終了・タイムアウトは採譜プロセスと分離して扱います。サーバー停止で中断した探索は履歴に残り、再実行できます。
履歴は直近20件を表示します。MIDIを変更した場合、探索結果に変更の警告を表示します。

## 出力と再利用

- `reference.wav`：指定した分離音の区間。原曲への黙示的なフォールバックはしません。
- `phrase.mid`：探索時に使用したMIDI。音色設定をMIDI自体へ埋め込むものではありません。
- 各候補の`preview.wav`：安全なピーク・音量に調整した試聴音声。
- 各候補の`processor-N.state`：DawDreamerの状態ファイル。`.vital`や`.vstpreset`などDAW共通のプリセットではありません。
- 各候補の`settings.json`：プラグイン名・全公開パラメータの名前と0〜1値。
- `manifest.json`：対象区間・楽器・比較指標・音符変更の警告。

stateは同じプラグインの同じバージョンで、DawDreamerの`processor.load_state(path)`により再利用します。
一般的なDAWへ移す場合はパラメータのホスト値を対応させるか、プラグイン固有のプリセット保存に対応する追加アダプターが必要です。
元のプラグイン・ライブラリ・サンプルは別途必要です。プラグインによってはstateにサンプル本体やローカルパスを含むので、個人利用のバックアップとして扱ってください。
現在、プロジェクトZIPの保存・復元には音色探索結果を含めません。音色設定ZIPを別に保存します。

## 比較指標と限界

同じMIDI・同じ長さで鳴らし、音量を正規化した複数解像度の対数スペクトルと音量包絡を比較します。
最初の試行はstateをそのまま鳴らす基準候補で、その後に離散候補のランダム探索と最良候補付近の探索を行います。
指標は小さいほど近い値ですが、知覚上の類似率や成功確率ではありません。初期stateが大きく違う場合、少ない探索では近づきません。
既知のMIDIを使うため、採譜ミス・奏法差・分離残渣・別楽器の混入・LFO位相・ランダムなサンプル切替・長い残響で評価が乱れます。
音の途中で区間を切るとアタックを捏造するため、左端をまたぐ対象ノートがある区間は拒否します。
無料音源の機能・音域を超える奏法は再現できません。複数のシンセやギターが同じstemにある場合は区間や分離を見直してください。

自動検証は音響比較・探索・API認証・入力制限・状態管理を対象にします。実曲の音色再現精度、Windows上の無料VST、RX 7600での処理時間は未検証です。
