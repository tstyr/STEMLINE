import json

import numpy as np
import pytest
import soundfile as sf

from server.activity import analyze
from server.cache import Cache
from server.checkpoint import merge_chunks, transcribe_cached
from server.options import Options
from server.selection import select
from server.separation import PRESETS, settings, shift_seed
def note(instrument="voice", pitch=60, start=.1, end=.3):
    return dict(instrument=instrument, pitch=pitch, start=start, end=end, velocity=80)


def audio(tmp_path, name="audio.wav", amplitude=.1, seconds=1):
    path = tmp_path/name
    t = np.arange(round(44100*seconds))/44100
    sf.write(path, np.tile((amplitude*np.sin(2*np.pi*440*t))[:,None], (1,2)), 44100, subtype="FLOAT")
    return path



def test_activity_preserves_very_quiet_and_antiphase_audio(tmp_path):
    path = audio(tmp_path, amplitude=1e-3)
    assert not analyze(path)['silent']
    y, sr = sf.read(path)
    y[:,1] *= -1
    sf.write(path, y, sr, subtype='FLOAT')
    assert not analyze(path)['silent']  # Never average opposite channels before gating.
    audio(tmp_path, amplitude=2e-6)
    assert analyze(path)['silent']
    assert not analyze(path, -120)['silent']


def test_silent_input_does_not_allocate_transcription_model(tmp_path, monkeypatch):
    monkeypatch.setenv('STEMLINE_CACHE_ROOT', str(tmp_path/'cache'))
    path = audio(tmp_path, amplitude=0)
    def forbidden():
        pytest.fail('model must not be loaded for silence')
    cache = Cache(tmp_path)
    assert transcribe_cached(forbidden, path, ['voice'], 'voice', cache, {}, lambda **kw:None, 0, 1) == []


def test_skip_silence_can_be_disabled(tmp_path, monkeypatch):
    from server import engine
    monkeypatch.setenv('STEMLINE_CACHE_ROOT', str(tmp_path/'cache'))
    path = audio(tmp_path, amplitude=0)
    monkeypatch.setattr(engine, 'transcribe', lambda *a: [note()])
    result = transcribe_cached(lambda: object(), path, ['voice'], 'voice', Cache(tmp_path),
        {'skip_silence':False}, lambda **kw:None, 0, 1)
    assert result == [note()]


def test_transcription_cache_tracks_actual_stem_content(tmp_path, monkeypatch):
    from server import engine
    monkeypatch.setenv('STEMLINE_CACHE_ROOT', str(tmp_path/'cache'))
    audio(tmp_path)
    path = audio(tmp_path, 'stem_vocals.wav')
    calls = []
    monkeypatch.setattr(engine, 'transcribe', lambda *a: calls.append(1) or [note()])
    cache = Cache(tmp_path)
    def run():
        return transcribe_cached(lambda: object(), path, ['voice'], 'voice', cache, {}, lambda **kw:None, 0, 1)
    run(); run()
    assert len(calls) == 1
    audio(tmp_path, 'stem_vocals.wav', amplitude=.2)
    run()
    assert len(calls) == 2


def test_quality_presets_are_bounded_and_shift_seed_is_restored():
    import random
    assert PRESETS['fast']['shifts'] < PRESETS['standard']['shifts'] < PRESETS['quality']['shifts']
    assert all(0 <= p['overlap'] < 1 and p['segment'] == 7 for p in PRESETS.values())
    state = random.getstate()
    with shift_seed(0):
        first = random.random()
    assert random.getstate() == state
    with shift_seed(0):
        assert random.random() == first
    with pytest.raises(ValueError):
        Options(separation_quality='unbounded')


def test_selection_revision_does_not_invalidate_separation_or_transcription(tmp_path, monkeypatch):
    monkeypatch.setenv('STEMLINE_CACHE_ROOT', str(tmp_path/'cache'))
    audio(tmp_path)
    cache = Cache(tmp_path)
    stem_key, note_key = cache.key('stems', {}), cache.key('vocalsの採譜', {})
    selection_key = cache.key('selection-features', {})
    cache.revisions['selection'] = 'next-selector'
    assert cache.key('stems', {}) == stem_key
    assert cache.key('vocalsの採譜', {}) == note_key
    assert cache.key('selection-features', {}) != selection_key
    cache.revisions['transcription'] = 'next-transcriber'
    assert cache.key('stems', {}) == stem_key
    assert cache.key('vocalsの採譜', {}) != note_key


def test_support_features_are_compressed_and_reused(tmp_path, monkeypatch):
    monkeypatch.setenv('STEMLINE_CACHE_ROOT', str(tmp_path/'cache'))
    audio(tmp_path)
    cache = Cache(tmp_path)
    values = np.zeros((92, 5000), dtype=np.float32)
    cache.put_array('selection-features', {}, values)
    assert np.array_equal(cache.get_array('selection-features', {}), values)
    path = next((tmp_path/'checkpoints').glob('*.npz'))
    assert path.stat().st_size < values.nbytes/10


def test_candidate_selection_uses_stem_not_louder_interfering_original(tmp_path):
    sr = 16000
    t = np.arange(sr)/sr
    original, stem = tmp_path/'audio.wav', tmp_path/'stem_vocals.wav'
    sf.write(original, np.sin(2*np.pi*440*t), sr)
    sf.write(stem, .2*np.sin(2*np.pi*261.6256*t), sr)
    candidates = {'separated': {'notes':[note(pitch=69)]}, 'specialist': {'notes':[note(pitch=60)]}}
    result = select(candidates, original, baseline='separated', stem_paths={'voice':stem})
    assert result['decisions']['voice']['support_audio'] == 'stem_vocals.wav'
    assert result['notes'][0]['pitch'] == 60


def test_long_note_continuation_extends_across_chunk_left_edge():
    first = note(start=20, end=35)
    continuation = note(start=0, end=20)  # Chunk [25, 65] sees the clipped tail.
    chunks = [(0,30,0,35,[first]), (30,60,25,65,[continuation])]
    result = merge_chunks(chunks)
    assert len(result) == 1 and result[0]['start']==20 and result[0]['end']==45


def test_chunk_merging_preserves_repeated_attacks_and_drum_hits():
    first = note(start=29, end=35)
    continuation = note(start=4, end=20)
    repeated = note(start=7, end=8)
    chunks = [(0,30,0,35,[first]), (30,60,25,65,[continuation,repeated])]
    result = merge_chunks(chunks)
    assert len(result)==2 and result[1]['start']==32 and result[0]['end']==32
    drums = [(a,b,c,d,[{**n,'instrument':'drums'} for n in notes]) for a,b,c,d,notes in chunks]
    assert merge_chunks(drums)[0]['end']==35


def test_specialist_handles_silence_and_estimates_a_synthetic_bass(tmp_path):
    from server.specialists import monophonic, drums
    path = audio(tmp_path, amplitude=0, seconds=.3)
    assert monophonic(path, 'voice') == [] and drums(path) == []
    t = np.arange(16000)/16000
    sf.write(path, .3*np.sin(2*np.pi*110*t), 16000)
    notes = monophonic(path, 'electric_bass')
    assert notes and all(n['pitch']==45 for n in notes)
    assert all(0 <= n['start'] < n['end'] <= 1 for n in notes)


def test_drum_specialist_can_emit_simultaneous_kick_and_hat(tmp_path):
    from server.specialists import drums
    sr = 22050
    t = np.arange(sr)/sr
    envelope = np.where(t>=.2, np.exp(-np.maximum(0,t-.2)*40), 0)
    waveform = envelope*(np.sin(2*np.pi*80*t)+np.sin(2*np.pi*7000*t))
    path = tmp_path/'drums.wav'
    sf.write(path, waveform, sr)
    notes = drums(path)
    kicks = [n for n in notes if n['pitch']==36 and abs(n['start']-.2)<.05]
    hats = [n for n in notes if n['pitch']==42 and abs(n['start']-.2)<.05]
    assert kicks and hats


def test_benchmark_generates_instrument_metrics_and_measures_same_clip(tmp_path):
    from evaluation.pipeline import benchmark
    from server.music import midi_bytes
    path = audio(tmp_path)
    (tmp_path/'truth.mid').write_bytes(midi_bytes([note()]))
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'dataset_kind':'synthetic-test-only', 'songs':[
        {'id':'synthetic', 'audio':path.name,'reference':'truth.mid','duration':1}]}), encoding="utf-8")
    seen = []
    def execute(directory, options, python):
        seen.append((options['mode'], (directory/'audio.wav').read_bytes()))
        notes = [] if options['mode']=='direct' else [note()]
        return {'candidates':{'test':{'notes':notes}}, 'default_candidate':'test'}, .1
    output = tmp_path/'out'
    report = benchmark(manifest, output, {'standard':{}}, execute=execute)
    assert seen[0][1]==seen[1][1]
    assert report['dataset_kind']=='synthetic-test-only'
    assert report['delta_vs_direct']['standard']['onset_f1']==1
    assert report['aggregate']['standard']['by_instrument']['voice']['onset_instrument']['f1']==1
    assert (output/'report.json').is_file()
    assert not report['accuracy_improvement_verified']
    with pytest.raises(ValueError, match='出力先'):
        benchmark(manifest, output, {'standard':{}}, execute=execute)
