"""Pipeline regressions without downloading gated models or running paid APIs."""
import io
import json
import sys
import types
import zipfile

import numpy as np
import pytest
import soundfile as sf

from server import engine, runner
from server.options import Options, needs_stems
from server.selection import select


def note(instrument, pitch=60):
    return dict(instrument=instrument, pitch=pitch, start=.01, end=.08, velocity=80)


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    monkeypatch.setenv('STEMLINE_CACHE_ROOT', str(tmp_path/'cache'))
    job = tmp_path/'job'
    job.mkdir()
    sf.write(job/'audio.wav', np.full((4410, 2), .1), 44100)
    calls = []
    monkeypatch.setitem(sys.modules, 'torch', types.SimpleNamespace(
        __version__='test', cuda=types.SimpleNamespace(is_available=lambda: False)))
    class Model:
        @staticmethod
        def load_model(*args, **kwargs):
            calls.append('load')
            return object()
    monkeypatch.setitem(sys.modules, 'muscriptor', types.SimpleNamespace(TranscriptionModel=Model))
    def separate(folder, device, config=None, refine=False, on_window=None):
        calls.append('separate')
        for stem in runner.STEM_GROUPS:
            sf.write(folder/f'stem_{stem}.wav', np.full((4410, 2), 1.25), 44100, subtype='FLOAT')
        return list(runner.STEM_GROUPS)
    monkeypatch.setattr(runner, 'separate', separate)
    def transcribe(model, path, instruments, *args):
        calls.append((path.name, instruments))
        return [note(instrument) for instrument in (instruments or runner.PROGRAMS)] + [note('not_requested')]
    monkeypatch.setattr(engine, 'transcribe', transcribe)
    return job, calls


def execute(job, **kwargs):
    runner.run(job, Options(**kwargs).model_dump(), lambda **event: None)
    return json.loads((job/'result.json').read_text(encoding="utf-8"))


def test_default_separates_first_routes_parts_and_loads_model_once(pipeline):
    job, calls = pipeline
    result = execute(job)
    assert calls[:2] == ['separate', 'load']
    assert calls.count('load') == 1
    assert {name for name, _ in calls[2:]} == {f'stem_{stem}.wav' for stem in runner.STEM_GROUPS}
    assert set(result['candidates']) == {'separated'}
    assert result['default_candidate'] == 'separated'
    assert {n['instrument'] for n in result['candidates']['separated']['notes']} == set(sum(runner.STEM_GROUPS.values(), []))
    assert result['separation'] == {**runner.SEPARATION, 'refine_other': False}
    calls.clear()
    cached = execute(job)
    assert calls == []  # All stems and transcriptions reused; no model allocation.
    assert cached['candidates'] == result['candidates']
    assert cached['cache']['hits'] == 5


def test_legacy_accompaniment_toggle_reuses_stems_but_not_wrong_transcription(pipeline):
    job,calls=pipeline
    legacy=execute(job,accompaniment_auto=False)
    assert ('stem_other.wav',runner.STEM_GROUPS['other']) in calls
    calls.clear()
    improved=execute(job,accompaniment_auto=True)
    assert calls==['load',('stem_other.wav',[])]
    assert improved['cache']['hits']==4
    assert improved['candidates']==legacy['candidates']  # Fake decoder returns the same valid parts.


def test_selected_instrument_only_transcribes_its_stem(pipeline):
    job, calls = pipeline
    result = execute(job, instruments=['electric_bass'])
    assert calls == ['separate', 'load', ('stem_bass.wav', ['electric_bass'])]
    assert result['candidates']['separated']['notes'] == [note('electric_bass')]


def test_accompaniment_discovers_instruments_without_broad_conditioning(pipeline, monkeypatch):
    job, calls = pipeline
    def transcribe(model, path, instruments, *args):
        calls.append((path.name, instruments))
        if path.name == 'stem_other.wav':
            assert instruments == []
            return [note('distorted_electric_guitar'), note('drums'), note('voice')]
        return []
    monkeypatch.setattr(engine, 'transcribe', transcribe)
    result = execute(job)
    assert result['candidates']['separated']['notes'] == [note('distorted_electric_guitar')]


def test_explicit_accompaniment_instrument_remains_constrained(pipeline):
    job, calls = pipeline
    result = execute(job, instruments=['distorted_electric_guitar'])
    assert calls == ['separate', 'load', ('stem_other.wav', ['distorted_electric_guitar'])]
    assert result['candidates']['separated']['notes'] == [note('distorted_electric_guitar')]


def test_comparison_runs_stems_before_original_and_combines_them_without_experts(pipeline):
    job, calls = pipeline
    result = execute(job, mode='compare', instruments=['voice'], experts='off')
    assert calls == ['separate', 'load', ('stem_vocals.wav', ['voice']), ('audio.wav', ['voice'])]
    assert set(result['candidates']) == {'separated', 'direct', 'band'}
    assert result['default_candidate'] == 'band'


def test_explicit_legacy_direct_does_not_require_separation(pipeline):
    job, calls = pipeline
    result = execute(job, mode='direct', instruments=['voice'])
    assert calls == ['load', ('audio.wav', ['voice'])]
    assert result['default_candidate'] == 'direct'
    assert result['stems'] == []


def test_separation_failure_never_falls_back_to_direct(pipeline, monkeypatch):
    job, calls = pipeline
    def fail(*args, **kwargs):
        raise RuntimeError('separation failed')
    monkeypatch.setattr(runner, 'separate', fail)
    with pytest.raises(RuntimeError, match='separation failed'):
        execute(job)
    assert calls == [] and not (job/'result.json').exists()


def test_auto_selection_retains_single_stem_candidate():
    assert select({'separated': {'notes': [note('voice')]}}, None, baseline='separated')['notes'] == [note('voice')]
    assert select({'separated': {'notes': []}}, None, baseline='separated')['notes'] == []


@pytest.mark.parametrize('options,expected', [({}, True), ({'mode':'compare'}, True),
    ({'mode':'direct'}, False), ({'mode':'direct','specialists':True}, True),
    ({'task':'lyrics'}, False), ({'task':'lyrics','lyrics_source':'vocals'}, True)])
def test_separation_prerequisite_matches_task(options, expected):
    assert needs_stems(options) is expected


def test_default_upload_and_retranscription_require_demucs(connected, server, monkeypatch):
    monkeypatch.setattr(server, 'probe', lambda **kw: {'engine_ready':True, 'device':'cpu'})
    response = connected.post('/api/jobs', files={'file':('song.wav', b'invalid')}, data={'options':'{}'})
    assert response.status_code == 503 and '分離' in response.json()['detail']
    parent = connected.post('/api/demo').json()['id']
    response = connected.post(f'/api/jobs/{parent}/notes/retranscribe', json={
        'start':0, 'end':1, 'instruments':['voice']})
    assert response.status_code == 503 and '分離' in response.json()['detail']


def test_separated_output_download_and_float_stem_project_roundtrip(connected, server):
    identifier = connected.post('/api/demo').json()['id']
    directory = server.DATA/'jobs'/identifier
    job = server.detail(identifier)
    result = job['result']
    result['candidates'] = {'separated': {'label':'分離', 'notes':[note('voice', 65)]}}
    result['default_candidate'] = 'separated'
    result['stems'] = ['vocals']
    # Use a real 44.1 kHz stereo source to exercise float stem project import.
    waveform = np.full((round(job['duration']*44100), 2), .1, dtype=np.float32)
    sf.write(directory/'audio.wav', waveform, 44100, subtype='PCM_16')
    sf.write(directory/'stem_vocals.wav', waveform*15, 44100, subtype='FLOAT')
    server.atomic_json(directory/'result.json', result)
    with server.db() as conn:
        conn.execute('UPDATE jobs SET options=?,demo=0 WHERE id=?', (json.dumps(Options(mode='separated',auto_select=False).model_dump()),identifier))
    response = connected.get(f'/api/jobs/{identifier}/download?bundle=true')
    assert response.status_code == 200
    import mido
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        midi = mido.MidiFile(file=io.BytesIO(archive.read('all.mid')))
        assert [m.note for track in midi.tracks for m in track if m.type=='note_on'] == [65]
    archive = connected.get(f'/api/jobs/{identifier}/project?include_stems=true')
    assert archive.status_code == 200
    imported = connected.post('/api/projects/import', files={'file':('stems.zip',archive.content)})
    assert imported.status_code == 201
    restored_id = imported.json()['id']
    restored = connected.get(f'/api/jobs/{restored_id}').json()
    assert restored['result']['default_candidate'] == 'separated'
    assert restored['options']['mode'] == 'separated'
    assert set(restored['result']['candidates']) == {'separated'}
    samples, _ = sf.read(server.DATA/'jobs'/restored_id/'stem_vocals.wav')
    assert samples.max() == pytest.approx(1.5)  # No clipping at +/-1.


def test_chunked_transcription_preserves_float_stem_peaks(pipeline, monkeypatch):
    job, _ = pipeline
    def transcribe(model, path, instruments, *args):
        assert sf.info(path).subtype == 'FLOAT'
        samples, _ = sf.read(path)
        assert samples.max() == pytest.approx(1.25)
        return [note('voice')]
    monkeypatch.setattr(engine, 'transcribe', transcribe)
    result = execute(job, instruments=['voice'], chunk_seconds=30)
    assert result['candidates']['separated']['notes'] == [note('voice')]


@pytest.mark.parametrize("antiphase", [False, True])
def test_separator_preserves_peaks_and_configures_overlap(tmp_path, monkeypatch, antiphase):
    # Exercise actual normalization and WAV output with a fake tensor/model backend.
    from contextlib import nullcontext
    class Tensor(np.ndarray):
        def clamp_min(self, minimum):
            return np.maximum(self, minimum)
        def cpu(self):
            return self
        def numpy(self):
            return np.asarray(self)
    monkeypatch.setitem(sys.modules, 'torch', types.SimpleNamespace(
        from_numpy=lambda array: array.view(Tensor), inference_mode=nullcontext))
    model = types.SimpleNamespace(samplerate=44100, audio_channels=2,
        sources=list(runner.STEM_GROUPS), eval=lambda: None)
    def apply(model_arg, samples, **kwargs):
        assert model_arg is model
        assert np.max(np.abs(samples)) < 10
        assert kwargs['shifts'] == 1 and kwargs['overlap'] == .5
        assert kwargs['split'] and kwargs['segment'] == 7
        return np.repeat(samples[:, None], 4, axis=1)*10
    monkeypatch.setitem(sys.modules, 'demucs', types.ModuleType('demucs'))
    monkeypatch.setitem(sys.modules, 'demucs.pretrained', types.SimpleNamespace(get_model=lambda name: model))
    monkeypatch.setitem(sys.modules, 'demucs.apply', types.SimpleNamespace(apply_model=apply))
    source = np.tile(np.linspace(-.5, .5, 4410)[:,None], (1,2)).astype(np.float32)
    if antiphase:
        source[:,1] *= -1
    sf.write(tmp_path/'audio.wav', source, 44100, subtype='PCM_16')
    names = runner.separate(tmp_path, 'cpu')
    assert set(names) == set(runner.STEM_GROUPS)
    for name in names:
        path = tmp_path/f'stem_{name}.wav'
        assert sf.info(path).subtype == 'FLOAT'
        samples, _ = sf.read(path)
        assert samples.shape == source.shape
        assert samples.max() > 4.9 and samples.min() < -4.9


def test_refinement_routes_piano_guitar_and_residual_without_duplicates(pipeline, monkeypatch):
    job, calls = pipeline
    original_separate = runner.separate
    def separate(directory, device, config=None, refine=False, on_window=None):
        if not refine:
            return original_separate(directory, device, config)
        calls.append('refine')
        assert config['model']=='htdemucs_6s'
        for name in runner.REFINED_GROUPS:
            sf.write(directory/f'stem_{name}.wav', np.full((4410,2),.1),44100,subtype='FLOAT')
        return list(runner.REFINED_GROUPS)
    monkeypatch.setattr(runner,'separate',separate)
    result = execute(job, refine_other=True, instruments=['acoustic_piano','acoustic_guitar','violin'])
    assert calls[:3]==['separate','refine','load']
    paths = [entry[0] for entry in calls if isinstance(entry,tuple)]
    assert set(paths)=={'stem_piano.wav','stem_guitar.wav','stem_accompaniment.wav'}
    assert 'stem_other.wav' not in paths
    assert {n['instrument'] for n in result['candidates']['separated']['notes']}=={'acoustic_piano','acoustic_guitar','violin'}
    calls.clear()
    execute(job,refine_other=True,instruments=['acoustic_piano','acoustic_guitar','violin'])
    assert calls==[]


def test_only_bass_skips_unnecessary_refinement(pipeline):
    job, calls = pipeline
    execute(job,refine_other=True,instruments=['electric_bass'])
    assert calls==['separate','load',('stem_bass.wav',['electric_bass'])]


def test_refinement_preserves_remainder_and_uses_float_output(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from server.separation import separate, settings
    class Tensor(np.ndarray):
        def cpu(self): return self
        def numpy(self): return np.asarray(self)
    monkeypatch.setitem(sys.modules,'torch',types.SimpleNamespace(
        from_numpy=lambda a:a.view(Tensor),inference_mode=nullcontext))
    names=['drums','bass','other','vocals','guitar','piano']
    model=types.SimpleNamespace(samplerate=44100,audio_channels=2,sources=names,eval=lambda:None)
    def apply(model,samples,**kwargs):
        return np.repeat(samples[:,None],6,axis=1)/6
    monkeypatch.setitem(sys.modules,'demucs',types.ModuleType('demucs'))
    monkeypatch.setitem(sys.modules,'demucs.pretrained',types.SimpleNamespace(get_model=lambda _:model))
    monkeypatch.setitem(sys.modules,'demucs.apply',types.SimpleNamespace(apply_model=apply))
    source=np.tile(np.sin(np.arange(4410)/20)[:,None],(1,2)).astype('float32')
    sf.write(tmp_path/'stem_other.wav',source,44100,subtype='FLOAT')
    outputs=separate(tmp_path,'cpu',settings(model='htdemucs_6s'),refine=True)
    restored=sum(sf.read(tmp_path/f'stem_{name}.wav')[0] for name in outputs)
    # Mean restoration is per Demucs source; centered fixture avoids DC ambiguity.
    assert np.max(np.abs((restored-restored.mean())-(source-source.mean()))) < 1e-6


def test_silent_stems_skip_refinement_and_all_transcription(pipeline, monkeypatch):
    job, calls = pipeline
    def separate(directory, device, config=None, refine=False, on_window=None):
        assert not refine
        calls.append('separate')
        for name in runner.STEM_GROUPS:
            sf.write(directory/f'stem_{name}.wav', np.zeros((4410,2)),44100,subtype='FLOAT')
        return list(runner.STEM_GROUPS)
    monkeypatch.setattr(runner,'separate',separate)
    result=execute(job,refine_other=True)
    assert calls==['separate']
    assert result['candidates']['separated']['notes']==[]
    assert all(item['silent'] for item in result['activity'].values())
