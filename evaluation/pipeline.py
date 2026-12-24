"""Compare direct and stem-first transcription on identical clips and reference MIDI.

This measures the local pipeline; it never claims to beat a public Web service.
Run with licensed real recordings on the inference machine. Synthetic regression
fixtures exercise the evaluator but are not evidence of musical accuracy.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluation.compare import count_matches, metrics, read_midi
from server.cache import digest_file
from server.options import Options

ROOT = Path(__file__).resolve().parent.parent


def score(reference, predicted):
    definitions = {'onset_instrument': (True, False), 'onset_agnostic': (False, False),
                   'onset_offset_pitched': (True, True)}
    return {name: metrics(count_matches(reference, predicted, aware, offset))
            for name, (aware, offset) in definitions.items()}


def run_engine(directory, options, python):
    (directory/'options.json').write_text(json.dumps(options, ensure_ascii=False), encoding='utf-8')
    started = time.perf_counter()
    with (directory/'engine.log').open('wb') as log:
        completed = subprocess.run([python, '-u', '-m', 'server.engine', '--job-dir', str(directory)],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
    elapsed = time.perf_counter()-started
    if completed.returncode:
        raise RuntimeError(f'推論失敗: {directory}/engine.log を実機で確認してください')
    result = json.loads((directory/'result.json').read_text(encoding='utf-8'))
    return result, elapsed


def benchmark(manifest_path, output, variants, model='small', device='auto', engine_python=None,
              cache_mode='cold', execute=run_engine):
    import imageio_ffmpeg
    import soundfile as sf
    manifest_path, output = Path(manifest_path).resolve(), Path(output).resolve()
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    songs = manifest.get('songs', [])
    if not songs or len({song['id'] for song in songs}) != len(songs):
        raise ValueError('重複しない音源IDを1件以上指定してください')
    if cache_mode not in {'cold', 'warm'}:
        raise ValueError('cache_mode must be cold or warm')
    # Validate all inputs before spending time on a model or emitting partial results.
    for song in songs:
        for field in ('audio', 'reference'):
            if not (manifest_path.parent/song[field]).is_file():
                raise ValueError(f'{song["id"]}: {field} がありません')
        Options(start=song.get('start', 0), duration=song.get('duration', 60), instruments=song.get('instruments', []))
    configurations = {'direct': Options(model=model, device=device, mode='direct', use_cache=cache_mode=='warm').model_dump()}
    for name, options in variants.items():
        if name == 'direct' or not name.replace('-', '').replace('_', '').isalnum():
            raise ValueError('比較候補名を確認してください')
        selected = Options.model_validate({'auto_select': False, 'experts': 'off', **options, 'model': model, 'device': device, 'mode': 'separated',
            'backend': 'local', 'task': 'midi', 'remote_consent': False, 'use_cache': cache_mode=='warm'})
        configurations[name] = selected.model_dump()
    if output.exists() and any(output.iterdir()):
        raise ValueError('出力先は空のディレクトリを指定してください（過去の計測を上書きしません）')
    output.mkdir(parents=True, exist_ok=True)
    python = engine_python or os.environ.get('STEMLINE_ENGINE_PYTHON', sys.executable)
    source_hash = hashlib.sha256()
    for path in sorted([*ROOT.glob("server/*.py"), *ROOT.glob("evaluation/*.py")]):
        source_hash.update(str(path.relative_to(ROOT)).encode())
        source_hash.update(path.read_bytes())
    rows, totals, part_totals = [], defaultdict(lambda: np.zeros(3, dtype=int)), defaultdict(lambda: np.zeros(3, dtype=int))
    for index, song in enumerate(songs):
        folder = output/f'{index:03d}'
        folder.mkdir()
        original = manifest_path.parent/song['audio']
        clip = folder/'clip.wav'
        # All variants read exactly the same resampled, clipped audio bytes.
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', '-v', 'error', '-i', str(original),
            '-ss', str(song.get('start', 0)), '-t', str(song.get('duration', 60)),
            '-vn', '-ac', '2', '-ar', '44100', str(clip)], check=True)
        duration = sf.info(clip).duration
        start = song.get('start', 0)
        reference = [{**note, 'start': max(0, note['start']-start), 'end': min(duration, note['end']-start)}
            for note in read_midi(manifest_path.parent/song['reference'])
            if note['end'] > start and note['start'] < start+duration]
        if not reference:
            raise ValueError(f'{song["id"]}: 選択区間の正解MIDIが空です')
        row = {'id': song['id'], 'audio_sha256': digest_file(original), 'clip_sha256': digest_file(clip),
               'reference_sha256': digest_file(manifest_path.parent/song['reference']), 'duration': duration, 'variants': {}}
        for name, config in configurations.items():
            directory = folder/name
            directory.mkdir()
            shutil.copy2(clip, directory/'audio.wav')
            config = {**config, 'start': start, 'duration': duration, 'instruments': song.get('instruments', [])}
            prime = None
            if cache_mode == 'warm':
                _, prime = execute(directory, config, python)
            result, elapsed = execute(directory, config, python)
            notes = result['candidates'][result.get('default_candidate', 'direct')]['notes']
            predicted = [{**n, 'end': min(duration, n['end'])} for n in notes if 0 <= n['start'] < duration and n['end'] > n['start']]
            values = score(reference, predicted)
            parts = {instrument: score([n for n in reference if n['instrument']==instrument],
                [n for n in predicted if n['instrument']==instrument])
                for instrument in sorted({n['instrument'] for n in reference+predicted})}
            row['variants'][name] = {'metrics': values, 'by_instrument': parts, 'seconds': elapsed,
                'real_time_factor': elapsed/duration, 'prime_seconds': prime, 'options': config,
                'cache_hits': result.get('cache', {}).get('hits', 0), 'runtime': result.get('runtime'),
                'resources':result.get('resources'),'recovery_events':result.get('recovery_events',[]), 'cache_revision': result.get('cache', {}).get('revision')}
            for metric, value in values.items():
                totals[(name, metric)] += [value['tp'], value['reference'], value['predicted']]
            for instrument, definitions in parts.items():
                for metric, value in definitions.items():
                    part_totals[(name, instrument, metric)] += [value['tp'], value['reference'], value['predicted']]
        rows.append(row)
        # Preserve completed measurements if a later model or clip fails.
        (output/'measurements.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    aggregates = {}
    for name in configurations:
        aggregates[name] = {metric: metrics(totals[(name, metric)]) for metric in rows[0]['variants'][name]['metrics']}
        aggregates[name]['seconds'] = sum(row['variants'][name]['seconds'] for row in rows)
        aggregates[name]['by_instrument'] = {instrument: {metric: metrics(part_totals[(name, instrument, metric)])
            for metric in rows[0]['variants'][name]['metrics']}
            for instrument in sorted({key[1] for key in part_totals if key[0] == name})}
    deltas = {name: {'onset_f1': aggregates[name]['onset_instrument']['f1']-aggregates['direct']['onset_instrument']['f1'],
        'offset_f1': aggregates[name]['onset_offset_pitched']['f1']-aggregates['direct']['onset_offset_pitched']['f1'],
        'seconds': aggregates[name]['seconds']-aggregates['direct']['seconds']} for name in variants}
    report = {'kind': 'local-pipeline-comparison', 'dataset_kind': manifest.get('dataset_kind', 'unspecified'),
        'cache_mode': cache_mode, 'source_sha256': source_hash.hexdigest(), 'model': model, 'device': device, 'songs': rows, 'aggregate': aggregates,
        'delta_vs_direct': deltas, 'accuracy_improvement_verified': False,
        'limitations': ['実曲での優位性はデータセットと楽器別指標を確認して判断してください',
            '公開Webサービスとの比較・最終目標の達成判定ではありません', '初回取得やウォームアップも処理時間に影響します']}
    (output/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', choices=['small', 'medium', 'large'], default='small')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--qualities', nargs='+', choices=['fast', 'standard', 'quality'], default=['standard'])
    parser.add_argument('--refine-other', action='store_true')
    parser.add_argument('--specialists', action='store_true')
    parser.add_argument('--auto-select', action='store_true')
    parser.add_argument('--experts', choices=['auto', 'off', 'only'], default='off',
                        help='Use installed drum/bass experts (off keeps earlier reports comparable)')
    parser.add_argument('--legacy-accompaniment', action='store_true',
                        help='Compare the previous broad accompaniment conditioning instead of automatic discovery')
    parser.add_argument('--chunk-seconds', type=int, choices=[0, 30, 60], default=0)
    parser.add_argument('--cache-mode', choices=['cold', 'warm'], default='cold')
    parser.add_argument('--engine-python')
    args = parser.parse_args()
    variants = {quality: {'separation_quality': quality, 'refine_other': args.refine_other,
        'accompaniment_auto': not args.legacy_accompaniment,
        'experts': args.experts, 'specialists': args.specialists, 'auto_select': args.auto_select, 'chunk_seconds': args.chunk_seconds} for quality in args.qualities}
    result = benchmark(args.manifest, args.output, variants, args.model, args.device, args.engine_python, args.cache_mode)
    for name, delta in result['delta_vs_direct'].items():
        print(f'{name}: onset F1差 {delta["onset_f1"]:+.4f}, offset F1差 {delta["offset_f1"]:+.4f}, 時間差 {delta["seconds"]:+.2f}s')


if __name__ == '__main__':
    main()
