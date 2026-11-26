import copy
import json
import sys
import types
from contextlib import nullcontext

import numpy as np
import pytest
import soundfile as sf

from server.cache import Cache
from server.checkpoint import transcribe_cached
from server.resources import ResourceLimit, ensure, plan
from server.review import review


def note(instrument='voice',pitch=69,start=.2,end=.6):
    return dict(instrument=instrument,pitch=pitch,start=start,end=end,velocity=80)


def tones(directory,weak=False):
    rate=16000
    t=np.arange(rate)/rate
    tone=.3*np.sin(2*np.pi*440*t)
    sf.write(directory/'stem_other.wav',tone,rate,subtype='FLOAT')
    voice=(np.random.default_rng(0).normal(0,.1,len(t))+.001*tone) if weak else tone
    sf.write(directory/'stem_vocals.wav',voice,rate,subtype='FLOAT')


def test_real_unison_is_flagged_but_never_removed_or_called_leakage(tmp_path):
    tones(tmp_path)
    notes=[note(),note('acoustic_piano')]
    before=copy.deepcopy(notes)
    result=review(notes,{},tmp_path)
    assert notes==before and not result['modified_notes']
    assert len(result['items'])==2
    assert all('unison' in {r['code'] for r in item['reasons']} for item in result['items'])
    assert not any(r['code']=='leakage' for item in result['items'] for r in item['reasons'])
    assert not result['score_is_probability']


def test_leakage_is_prioritized_when_other_stem_has_stronger_pitch_evidence(tmp_path):
    tones(tmp_path,weak=True)
    notes=[note(),note('acoustic_piano')]
    result=review(notes,{},tmp_path)
    assert result['items'][0]['index']==0
    assert 'leakage' in {r['code'] for r in result['items'][0]['reasons']}
    assert notes[0]['pitch']==69  # Recommendation only, never a correction.


def test_review_prioritizes_duplicates_and_candidate_disagreement(tmp_path):
    notes=[note(),note(start=.21,end=.61),note(pitch=30,start=.8,end=.82)]
    candidates={'a':{'notes':[note()]},'b':{'notes':[note()]}}
    result=review(notes,candidates,tmp_path,audio_budget=0)
    codes={item['index']:{r['code'] for r in item['reasons']} for item in result['items']}
    assert 'duplicate' in codes[1] and {'range','short','disagreement'}<=codes[2]
    assert result['audio_checked_count']==0 and result['audio_truncated']
    assert result['items'][0]['index']==2


def test_review_does_not_compare_drums_to_pitched_tracks(tmp_path):
    result=review([note('drums',36),note('electric_bass',36)],{},tmp_path,audio_budget=0)
    assert not any(r['code'] in {'unison','leakage'} for item in result['items'] for r in item['reasons'])


def test_review_audio_budget_and_limit_are_enforced(tmp_path):
    tones(tmp_path)
    notes=[note(start=.01*i,end=.01*i+.03) for i in range(30)]
    result=review(notes,{},tmp_path,limit=3,audio_budget=2)
    assert len(result['items'])==3 and result['audio_checked_count']==2


def test_resource_plan_bounds_long_audio_and_preserves_explicit_chunk():
    safe=plan(1200,{}, {'available_ram_bytes':8*1024**3},10*1024**3)
    continuous=plan(1200,{'memory_safe':False}, {'available_ram_bytes':8*1024**3},10*1024**3)
    assert safe['effective_chunk_seconds']==60 and safe['separation_window_seconds']==60
    assert safe['audio_buffer_lower_bound_bytes']<continuous['audio_buffer_lower_bound_bytes']/10
    assert plan(1200,{'chunk_seconds':30},{'available_ram_bytes':None})['effective_chunk_seconds']==30
    assert plan(30,{}, {'available_ram_bytes':None})['effective_chunk_seconds']==0


def test_resource_limits_are_actionable_and_unknown_capacity_is_not_assumed():
    estimate=plan(1200,{}, {'available_ram_bytes':1},1)
    with pytest.raises(ResourceLimit,match='RAM'):
        ensure(estimate)
    unknown=plan(30,{}, {'available_ram_bytes':None})
    assert unknown['available_ram_bytes'] is None
    ensure(unknown)
    disk=plan(30,{}, {'available_ram_bytes':8*1024**3},1)
    with pytest.raises(ResourceLimit,match='容量'):
        ensure(disk)


def test_oom_retries_once_with_short_chunks_and_reuses_recovery(tmp_path,monkeypatch):
    from server import engine
    monkeypatch.setenv('STEMLINE_CACHE_ROOT',str(tmp_path/'cache'))
    sf.write(tmp_path/'audio.wav',np.ones(40000)*.1,1000,subtype='FLOAT')
    calls,resets=[],[]
    def transcribe(model,path,*args):
        calls.append(sf.info(path).duration)
        if len(calls)==1:
            raise RuntimeError('CUDA out of memory')
        return [note(start=.1 if len(calls)==2 else 6,end=1 if len(calls)==2 else 7)]
    monkeypatch.setattr(engine,'transcribe',transcribe)
    cache=Cache(tmp_path)
    kwargs=dict(load_model=lambda:object(),path=tmp_path/'audio.wav',instruments=['voice'],stage='voice',
        cache=cache,settings={},emit=lambda **kw:None,begin=0,end=1,reset_model=lambda:resets.append(1))
    result=transcribe_cached(**kwargs)
    assert calls==[40,35,15] and resets==[1]
    assert len(result)==2 and result[1]['start']==31
    recovery=json.loads((tmp_path/'recovery.json').read_text(encoding="utf-8"))
    assert recovery['recovered']
    again=transcribe_cached(**kwargs)
    assert again==result and calls==[40,35,15]


def test_oom_retry_stops_after_one_failure(tmp_path,monkeypatch):
    from server import engine
    monkeypatch.setenv('STEMLINE_CACHE_ROOT',str(tmp_path/'cache'))
    sf.write(tmp_path/'audio.wav',np.ones(40000)*.1,1000,subtype='FLOAT')
    calls=[]
    def fail(*args):
        calls.append(1)
        raise MemoryError('memory')
    monkeypatch.setattr(engine,'transcribe',fail)
    with pytest.raises(ResourceLimit):
        transcribe_cached(lambda:object(),tmp_path/'audio.wav',['voice'],'voice',Cache(tmp_path),{},lambda **kw:None,0,1)
    assert len(calls)==2
    assert not json.loads((tmp_path/'recovery.json').read_text(encoding="utf-8"))['automatic_retry']


def test_unrelated_engine_error_is_not_treated_as_memory_shortage(tmp_path,monkeypatch):
    from server import engine
    monkeypatch.setenv('STEMLINE_CACHE_ROOT',str(tmp_path/'cache'))
    sf.write(tmp_path/'audio.wav',np.ones(40000)*.1,1000)
    def fail(*args): raise RuntimeError('license required')
    monkeypatch.setattr(engine,'transcribe',fail)
    with pytest.raises(RuntimeError,match='license required'):
        transcribe_cached(lambda:object(),tmp_path/'audio.wav',['voice'],'voice',Cache(tmp_path),{},lambda **kw:None,0,1)
    assert not (tmp_path/'recovery.json').exists()


def test_streamed_separation_bounds_input_and_preserves_all_frames(tmp_path,monkeypatch):
    from server.separation import separate,settings
    class Tensor(np.ndarray):
        def cpu(self): return self
        def numpy(self): return np.asarray(self)
    monkeypatch.setitem(sys.modules,'torch',types.SimpleNamespace(from_numpy=lambda a:a.view(Tensor),inference_mode=nullcontext))
    model=types.SimpleNamespace(samplerate=1000,audio_channels=2,sources=['vocals','bass','drums','other'],eval=lambda:None)
    lengths=[]
    def apply(model,samples,**kwargs):
        lengths.append(samples.shape[-1])
        return np.repeat(samples[:,None],4,axis=1)/4
    monkeypatch.setitem(sys.modules,'demucs',types.ModuleType('demucs'))
    monkeypatch.setitem(sys.modules,'demucs.pretrained',types.SimpleNamespace(get_model=lambda _:model))
    monkeypatch.setitem(sys.modules,'demucs.apply',types.SimpleNamespace(apply_model=apply))
    source=np.tile(np.sin(2*np.pi*np.arange(20000)/100)[:,None],(1,2)).astype('float32')
    sf.write(tmp_path/'audio.wav',source,1000,subtype='FLOAT')
    windows=[]
    outputs=separate(tmp_path,'cpu',{**settings(),'window_seconds':2}, on_window=lambda *values: windows.append(values))
    assert len(lengths)==10 and max(lengths)<=16000
    assert windows[0]==(0,2,20,1,10) and windows[-1]==(18,20,20,10,10)
    restored=sum(sf.read(tmp_path/f'stem_{name}.wav')[0] for name in outputs)
    assert restored.shape==source.shape
    assert np.max(np.abs(restored-source))<1e-6


def test_transcription_reports_blocks_and_notes_without_changing_results(monkeypatch):
    from server import engine

    class NoteEndEvent(types.SimpleNamespace):
        pass

    class ProgressEvent(types.SimpleNamespace):
        pass

    monkeypatch.setitem(sys.modules, 'muscriptor.events', types.SimpleNamespace(
        NoteEndEvent=NoteEndEvent, ProgressEvent=ProgressEvent))
    events = [ProgressEvent(completed=0, total=2),
              NoteEndEvent(start_event=types.SimpleNamespace(instrument='voice', pitch=60, start_time=.2), end_time=.5),
              ProgressEvent(completed=1, total=2), ProgressEvent(completed=2, total=2)]
    times = iter([0, 0, 6, 7, 8])
    monkeypatch.setattr(engine, 'time', types.SimpleNamespace(monotonic=lambda:next(times)))
    reports = []
    monkeypatch.setattr(engine, 'emit', lambda **event:reports.append(event))
    model = types.SimpleNamespace(transcribe=lambda *args, **kwargs:iter(events))

    notes = engine.transcribe(model, 'audio.wav', ['voice'], '採譜', .2, .6)

    assert notes == [{'instrument':'voice','pitch':60,'start':.2,'end':.5,'velocity':80}]
    assert [event['progress'] for event in reports] == pytest.approx([.2,.2,.4,.6])
    assert reports[1]['stage'] == '採譜 · 処理ブロック 0/2 完了 · ノート 1 件'
    assert reports[-1]['stage'] == '採譜 · 処理ブロック 2/2 完了 · ノート 1 件'


def test_review_ignores_stems_left_from_older_processing_settings(tmp_path):
    from server.review import stem_for
    tones(tmp_path)
    sf.write(tmp_path/'stem_piano.wav',np.zeros(16000),16000)
    assert stem_for('acoustic_piano',tmp_path,{'other'}).name=='stem_other.wav'
    assert stem_for('voice',tmp_path,set()) is None
