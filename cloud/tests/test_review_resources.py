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
def note(instrument='voice',pitch=69,start=.2,end=.6):
    return dict(instrument=instrument,pitch=pitch,start=start,end=end,velocity=80)


def tones(directory,weak=False):
    rate=16000
    t=np.arange(rate)/rate
    tone=.3*np.sin(2*np.pi*440*t)
    sf.write(directory/'stem_other.wav',tone,rate,subtype='FLOAT')
    voice=(np.random.default_rng(0).normal(0,.1,len(t))+.001*tone) if weak else tone
    sf.write(directory/'stem_vocals.wav',voice,rate,subtype='FLOAT')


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


