# 分離音から近い音色を探す（実験的）

シンセ・ギター・ベース・ドラムの採譜済みMIDIを、処理PCに導入したVST音源とエフェクトで鳴らし、分離音と比較して設定を探索します。
初版は学習済みの音色推定モデルを使用せず、初期設定を基準とする離散パラメータ探索です。
ギター・ベースではノート単位の奏法指定をキースイッチ・CC・単音ピッチベンドへ反映できます。[奏法の登録・制限](articulations.md)を参照してください。奏法の自動判定ではありません。
音の一致・元の機材や設定の特定・汎用的な奏法推定は保証しません。
無料VSTを利用できますが、音源やライブラリは同梱・自動取得しません。

## 処理PCで一度だけ行う準備

Windows 11・64bitを想定します。VSTを鳴らすDawDreamerはPython用の部品なので、[uv](https://docs.astral.sh/uv/)（`winget install --id astral-sh.uv -e`）を使って専用の`.tones`環境（約0.2GB）へ導入します。音色合わせと演奏の書き出しを使わない場合は不要です。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Install-Tones.ps1
```

以前の版で作成した`.tones`環境もそのまま使えます。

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
.\.tones\Scripts\python.exe vst\host.py --inspect 'C:\Program Files\Common Files\VST3\Vital.vst3' --edit --save-state .\tone-states\vital.state > .\tone-states\vital-parameters.json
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
音源が奏法をホストパラメータで公開していれば探索対象にできます。さらにプロファイルの`articulations`で、ノートに指定した奏法用のキースイッチ・CCを生成できます。弦選択や奏法の音符単位の自動推定は行いません。
異なる楽器・奏法・アンプを比較する場合は別プロファイルとして登録し、それぞれ探索してください。

対応楽器名：`acoustic_guitar`, `clean_electric_guitar`, `distorted_electric_guitar`, `acoustic_bass`, `electric_bass`, `synth_lead`, `synth_pad`, `synth_strings`, `drums`。
プロファイルは処理PC上で編集する設定です。ブラウザから任意のVSTパス・state・コードを受け取りません。

### ドラムキットの準備

例の`drum-kit`を実際のドラムVSTと初期stateへ書き換えます。`instruments`は`["drums"]`専用にします。
キットを読み込んだ状態を保存し、音源がホストに公開するキック・スネア・ハイハットのレベル、チューニング、減衰、EQなどから探索対象を指定します。
ホストに公開されないノブや、サンプルファイルの自動選択には対応しません。別のキットを試す場合は別プロファイルを用意します。

通常のドラムMIDIはチャンネル10です。チャンネル1固定の音源なら`"midi_channel": 1`に変更できます。省略するとドラムは10、他の楽器は1になります。
`note_map`でSTEMLINE側のGMノート番号から、音源側のノート番号へ変換できます。例：`"note_map": {"36": 60, "38": 62, "42": 66}`はキック36→60、スネア38→62、クローズドハイハット42→66です。
指定しなかった番号はそのまま通します。同時打ち・強弱を保ち、元の採譜ノートと通常のMIDI出力は変更しません。
誤採譜した打楽器の種類や打点は先に修正してください。ハイハットの開閉やチョークの挙動は使用音源に依存します。

別の場所を使う場合は、起動前に`STEMLINE_TONE_PROFILES`へ設定ファイルの絶対パス、`STEMLINE_TONE_PYTHON`へ専用Pythonのパスを設定します。
標準では`.tones`、次に既存の採譜エンジンのPythonを使います。

## 画面での操作

1. stem分離して採譜し、対象パートのノートを修正します。ベースはbass、ギターは「伴奏の追加分離」のguitarを推奨します。ドラムは標準分離で作るdrumsを使用します。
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
- `playback.mid`と`playback.json`：音源側の番号・チャンネルへ変換した再生用MIDIと変換設定。ドラムの非GMキットにも使えます。
- 各候補の`preview.wav`：安全なピーク・音量に調整した試聴音声。
- 各候補の`processor-N.state`：DawDreamerの状態ファイル。`.vital`や`.vstpreset`などDAW共通のプリセットではありません。
- 各候補の`settings.json`：プラグイン名・全公開パラメータの名前と0〜1値。
- `manifest.json`：対象区間・楽器・比較指標・音符変更の警告。

stateは同じプラグインの同じバージョンで再利用します。ただし、Surge XTなど一部の音源ではホストから適用した値がstateに残らない場合があります。
デモ作成ではstateを読み込んだ後、`settings.json`の値を**パラメータ名で再適用**します。番号が変わっていても名前が一意なら対応し、不明な名前を黙って無視しません。
動的な表示名などで名前が一致しない場合は、保存したプラグイン本体のSHA-256が一致するときだけ保存時の番号で復元します。サンプルライブラリ自体はハッシュしません。古い候補で値を復元できない場合は音色探索を再実行してください。
探索時に適用した値はプラグインのstate保存とは別に記録します。MIDI CCの疑似パラメータは保存・再適用から除外します。
独自のDawDreamer処理で再利用する場合もstateだけで済ませず、settingsの名前・正規化値を対応付けてください。
一般的なDAWへ移す場合はパラメータのホスト値を対応させるか、プラグイン固有のプリセット保存に対応する追加アダプターが必要です。
元のプラグイン・ライブラリ・サンプルは別途必要です。プラグインによってはstateにサンプル本体やローカルパスを含むので、個人利用のバックアップとして扱ってください。
現在、プロジェクトZIPの保存・復元には音色探索結果を含めません。音色設定ZIPを別に保存します。

### stateに保持されない固定値

各`chain`要素へ`parameters`を追加できます。初期stateを読み込むたびに適用し、探索対象が同じ名前なら探索値が上書きします。
検索値と同様、表示上のHz・dBではなくホストの0〜1値です。最大64件、名前は一覧の正確な値に合わせます。

```json
"parameters": [
  {"name": "A Filter 1 Type", "normalized_value": 0.025}
]
```

上記はLinuxで確認したSurge XT 1.3.4の一例です。他の製品・バージョンにはそのまま流用しません。

## 最大30秒のVSTデモと分離ボーカル

音色合わせの下部にある「選んだ音色でデモを作る」を使います。

1. 必要なギター・ベース・シンセ・ドラムで音色探索を完了します。
2. 各パートの候補を選びます。不要なパートは「含めない」にします。
3. 0.25〜30秒の区間、原音への音量追従の強さ、左右の広がりを指定します。
4. 歌声を加える場合は「分離したボーカルを含める」を選びます。分離済みの`vocals`が必須で、原曲ミックスへのフォールバックはしません。
5. 完成デモ・VST伴奏のみ・比較元の分離音ミックスを聴き比べ、完成デモの44.1kHz/24bit WAVを取得します。

デモには現在保存したノートを使います。音色探索時の短いフレーズの繰り返しではありません。
最大2秒の助走を付けて区間開始をまたぐノートを発音し、出力時に助走を除きます。2秒より長いアタック・残響や特殊なレガートは忠実に再現できないことがあります。
全体4096音・各パート1024音・最大9パートです。同じ楽器の候補は1つだけ選択できます。探索とデモを合わせて同時1件、5分で中断します。
音符変更後は履歴に警告を表示します。作成中は中止でき、再起動で途切れたデモは中断扱いになります。

### 音量追従と音源の配分

音源をVSTで再演奏した後、比較元の**32帯域の音量包絡**から滑らかなゲインを求めます。原曲の楽器の波形・位相は完成ミックスへコピーしません。
強さ0では音量の配分のみ、0.35・0.65・0.85で帯域別の強弱への追従を増やします。VST固有の音色や採譜の違いは残ります。ボーカルにはこの追従処理をかけません。
左右差が不足する場合はVST出力から左右成分を作り、分離音のステレオの強さに合わせます。原音と同じ左右の演奏内容や位相を復元するものではありません。

ギターとシンセが同じ比較stemを使う場合は、帯域別のエネルギーを使って両者の音量をまとめて配分します。各音源を個別にstemと同じ音量へ上げることによる二重計上を避けます。
元の`other`と、その追加分離結果である`guitar`/`accompaniment`は重複するため同時に使えません。追加分離したギターとシンセなら、それぞれ`guitar`と`accompaniment`を選ぶか、同じstemを共有します。
これはシンセ専用の独立分離モデルの自動導入ではありません。既存stemに混ざった別楽器・分離残渣は比較にも影響します。

音響指標はボーカルを除いた伴奏で計算し、音量追従前後を記録します。同じ参照音へ合わせる適合指標であり、知覚上の類似率や独立した再現精度の評価ではありません。
原音の伴奏を聴けるのは「比較元」のプレイヤーです。完成ミックスの元音声は選択した分離ボーカルだけです。

### 処理資源と対応範囲

FFTはfloat32、帯域の計算は各周波数ビンが最大2帯域に属する疎行列を使います。比較元の帯域包絡をキャッシュし、VSTチェーンと各stemを順番に処理します。
複数パートのFFT・プラグインを同時に保持せず、共有stemの音量推定には間引いた32帯域の特徴を使います。中間の未調整音声は作成完了時に削除します。
デモWAVはジョブの`tone-demos`に保存します。現時点ではプロジェクトZIPへは含めないため、必要なWAVは別途取得してください。

無料のVSTと録音サンプルを使えます。今回の検証で使った構成はSurge XT（シンセ/ベース）、sfizz＋Karoryfer ShinyguitarのSFZ＋AIDA-X（ギター）、Drumlabooh＋Gretsch Jazzkit（ドラム）です。
SFZをVSTサンプラーで鳴らす構成はSF2 SoundFontによる再生とは異なります。製品の導入やサンプル取得、キットの初期読み込みは自動化していません。
VST・サンプル・モデル・実曲音源はリポジトリに含めません。Windows上の全製品の互換性を保証するものではありません。

## 比較指標と限界

同じMIDI・同じ長さで鳴らし、音量を正規化した複数解像度の対数スペクトルと音量包絡を比較します。
ドラムでは低域・中域・高域の音量変化と立ち上がりも比較し、キックの低域やハイハットの高域、アタックの違いを評価します。結果の`metric`に指標名を保存します。
最初の試行はstateをそのまま鳴らす基準候補で、その後に離散候補のランダム探索と最良候補付近の探索を行います。
指標は小さいほど近い値ですが、知覚上の類似率や成功確率ではありません。初期stateが大きく違う場合、少ない探索では近づきません。
既知のMIDIを使うため、採譜ミス・奏法差・分離残渣・別楽器の混入・LFO位相・ランダムなサンプル切替・長い残響で評価が乱れます。
音の途中で区間を切るとアタックを捏造するため、旋律楽器では左端をまたぐ対象ノートがある区間は拒否します。
ドラムでは区間内で打ったノートのみを鳴らし、区間前の打点を再発音しません。区間前のシンバルなどの残響は再現しないため、打ち始める前から区間を選んでください。
無料音源の機能・音域を超える奏法は再現できません。複数のシンセやギターが同じstemにある場合は区間や分離を見直してください。

自動検証は音響比較・探索・API認証・入力制限・状態管理を対象にします。実曲の音色再現精度、Windows上の無料VST、RX 7600での処理時間は未検証です。

## 専用音源での演奏書き出し

Windowsでは以下を `.data/audio-vst/dedicated` の下に置きます。プラグインやサンプルは処理PCに保存します。

| 音源 | 配置 |
| --- | --- |
| [sfizz 1.2.3](https://github.com/sfztools/sfizz-ui/releases/tag/1.2.3) | `sfizz-vst/commoncf/VST3/sfizz.vst3` |
| [Drumlabooh 14.1.0](https://github.com/psemiletov/drumlabooh/releases/tag/14.1.0) | Windows VST3を `drumlabooh-vst/drumlabooh.vst3`、付属のSixties Basicキットを `sixties-kit` |
| [Meta Piano・Meta Nylon Guitar](https://github.com/facebookincubator/Meta-open-sound/tree/514c926efecdb3c7812bf00eedf8e5c8d61dd681/systems/instruments) | リポジトリの `systems/instruments` 以下を `meta-instruments/systems/instruments` に配置 |
| [Emilyguitar](https://github.com/sfzinstruments/karoryfer.emilyguitar/releases/tag/v1.001) と [Swagbass](https://github.com/sfzinstruments/karoryfer.swagbass/releases/tag/v1.001) | ZIPをそれぞれ `guitar` と `bass` に展開 |

`scripts/Install-AudioExport.ps1` の実行後、`.tones/Scripts/python.exe scripts/Configure-DedicatedAudioVst.py` で専用音源を登録できます。ドラムキットの未収録打点の一部は、近い音色の打点に割り当てます。ギターのアンプは既存の書き出し設定を使用します。

TONE3000とそのファクトリープリセットを導入済みの場合、`.tones/Scripts/python.exe scripts/Configure-AudioAmps.py` でクリーンギター、歪みギター、エレキベースに専用のアンプチェーンを設定できます。「分離音を参考に強弱・音量を調整」では、利用可能な分離音を使って初期ベロシティと書き出し音量を調整します。同じ分離音を参照する楽器には、ノートが鳴っている時間に応じて音量を配分します。

Guitar Rig 7 の「Heavy Fire Seeker」と [AVL Drumkits の Red Zeppelin 2023](https://www.bandshed.net/sounds/AVLDrumkits_SFZ/) を使う場合は、公式のキットを展開し、専用音源の登録後に以下を実行します。

```powershell
.tones/Scripts/python.exe scripts/Configure-RockAudioVst.py 'F:/Samples/Red_Zeppelin_2023_repack.sfz'
```

`--guitar-sfz` でハムバッカーのDI音源など別のギター用SFZを指定できます。スクリプトはキック、スネア、ハイハットなどとギターの代表音域で音が出ることを確認してから書き出し設定を切り替えます。

ドラムの近接マイクを中心にした構成と、ネック側ピックアップのDIベースを使う場合は、[DrumGizmo MuldjordKit の SFZ 版](https://github.com/sfzinstruments/DrumGizmo.MuldjordKit) と [Fashionbass](https://github.com/sfzinstruments/karoryfer.fashionbass) をそれぞれ展開します。

```powershell
.tones/Scripts/python.exe scripts/Configure-RhythmAudioVst.py 'F:/Samples/MuldjordKit/Stereo/DrumGizmo MuldjordKit.sfz' 'F:/Samples/Fashionbass/fashionbass_clean.sfz'
```

ドラムは近接マイクを軸にオーバーヘッドを加え、アンビエンスとトリガー音を抑えます。ドラムキットの打点割り当ては音声書き出し時に適用されます。ベースは低域を残したDI音を使用します。
