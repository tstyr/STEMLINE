import json
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError

from server.tone import DemoRequest, Profile, demo_notes
from server.tone_audio import ReferenceMatcher, bank, band_features, master, rms
from server.tone_demo import render_demo
from server.tone_worker import VSTChain

SR = 44100


def sine(seconds=1, hz=220):
    return .1*np.sin(2*np.pi*hz*np.arange(round(seconds*SR))/SR).astype('float32')


def config(tmp_path, instrument='electric_bass'):
    p, s = tmp_path/'test.vst3', tmp_path/'base.state'
    p.touch(); s.write_bytes(b'state')
    return {'id':'test', 'name':'Test', 'instruments':[instrument], 'chain':[
        {'plugin':str(p), 'state':str(s), 'search':[{'name':'Tone', 'values':[0,.5,1]}]}]}


def note(instrument='electric_bass', start=0, end=1):
    return dict(instrument=instrument, pitch=57, start=start, end=end, velocity=80)


def test_sparse_gain_following_improves_known_dynamic_color_and_does_not_copy_phase():
    t = np.arange(SR)/SR
    a = sine()+.06*np.sin(2*np.pi*1760*t)
    target = (sine()+.01*np.sin(2*np.pi*1760*t))*(.2+.8*(t>.5))
    a = np.stack([a,a]).astype('float32'); target = np.stack([target,target]).astype('float32')
    matcher = ReferenceMatcher(target)
    output = matcher.apply(a, .85, False)
    def metric(x):
        return np.mean(abs(np.log1p(20*band_features(x/rms(x)))-np.log1p(20*band_features(target/rms(target)))))
    assert metric(output) < metric(a)*.7
    assert np.allclose(output, ReferenceMatcher(-target).apply(a,.85,False), atol=1e-6)
    assert output.dtype == np.float32 and output.shape == a.shape
    assert bank().nnz <= 2*(2048//2+1)  # Sparse interpolation, not a dense product.
    assert np.max(abs(output[:, :SR//3])) < np.max(abs(output[:, 2*SR//3:]))


def test_silent_reference_and_invalid_audio_are_explicit():
    a = np.stack([sine(),sine()])
    assert not ReferenceMatcher(np.zeros_like(a)).apply(a).any()
    with pytest.raises(ValueError, match='無音'): ReferenceMatcher(a).apply(np.zeros_like(a))
    with pytest.raises(ValueError): ReferenceMatcher(a).apply(a, float('nan'))
    with pytest.raises(ValueError): ReferenceMatcher(a).apply(a[:, :-1])
    with pytest.raises(ValueError): ReferenceMatcher(np.full_like(a,np.nan))


def test_stereo_width_preserves_mono_and_linked_master_does_not_clip():
    a = np.stack([sine(),sine()])
    side = sine(hz=330)*.3
    target = a+np.stack([side,-side])
    out = ReferenceMatcher(target).apply(a,.35,True)
    assert rms(out[0]-out[1]) > 0
    assert np.isfinite(out.mean(0)).all()
    mix, instruments, gain = master(out*20, a*10)
    fade = np.ones(SR);fade[:1102]=np.linspace(0,1,1102);fade[-6615:]=np.linspace(1,0,6615)
    assert np.max(abs(mix)) < 1
    assert np.allclose(mix-instruments,a*10*gain*fade,atol=2e-6)


@pytest.mark.parametrize('change',[{'end':31},{'end':.1},{'strength':.9},{'strength':float('nan')},
                                   {'vocal_gain_db':13},{'plugin':'/arbitrary'},
                                   {'layers':[{'run_id':'../a','candidate':'candidate-0'}]}])
def test_demo_request_is_bounded_and_does_not_accept_paths(change):
    with pytest.raises(ValidationError):
        DemoRequest.model_validate({'end':30,'layers':[{'run_id':'a'*32,'candidate':'candidate-0'}],**change})


def test_demo_preroll_preserves_held_notes_without_changing_project():
    notes = [note(start=1,end=5),note(start=4,end=9),note(start=10,end=11)]
    seq, pre = demo_notes(notes,'electric_bass',4,8)
    assert pre == 2 and seq[0]['start'] == 0 and seq[0]['end'] == 3
    assert seq[1]['start'] == 2 and seq[1]['end'] == 6
    assert notes[0]['start'] == 1


def test_explicit_snapshot_restores_vst_that_loses_automation_on_state_reload(tmp_path):
    profile = Profile.model_validate(config(tmp_path))
    class Synth:
        value = 0
        def load_state(self,_): self.value=0
        def set_parameter(self,index,value): assert index==7;self.value=value
        def clear_midi(self): pass
        def add_midi_note(self,*args): pass
        def save_state(self,path): Path(path).write_bytes(b'does not store host value')
        def get_patch(self): return [(7,0)]  # Emulate a plugin's stale snapshot.
        def get_parameter_name(self,index): return 'Tone'
    synth = Synth()
    class Engine:
        def render(self,seconds): pass
        def get_audio(self): return np.array([sine()*synth.value])
    chain = VSTChain.__new__(VSTChain)
    chain.profile=profile;chain.processors=[synth];chain.controls=[(0,7,profile.chain[0].search[0])]
    chain.bindings=[{'Tone':[7]}];chain.engine=Engine()
    first = chain.render([2],[note()],1)
    chain.save(tmp_path)
    saved=json.loads((tmp_path/'settings.json').read_text(encoding="utf-8"))
    assert saved[0]['parameters'][0]['normalized_value']==1
    assert np.allclose(first,chain.render([-1],[note()],1,settings=saved))
    saved[0]['parameters'][0]['normalized_value']=float('nan')
    with pytest.raises(ValueError):chain.render([-1],[note()],1,settings=saved)


def test_dynamic_display_name_fallback_requires_exact_plugin_code(tmp_path):
    profile=Profile.model_validate(config(tmp_path))
    class Synth:
        value=0
        def load_state(self,_):self.value=0
        def clear_midi(self):pass
        def add_midi_note(self,*args):pass
        def set_parameter(self,index,value):assert index==7;self.value=value
    synth=Synth()
    class Engine:
        def render(self,seconds):pass
        def get_audio(self):return np.array([sine()*synth.value])
    chain=VSTChain.__new__(VSTChain);chain.profile=profile;chain.processors=[synth];chain.controls=[]
    chain.bindings=[{'FX display label':[7]}];chain.parameter_indices=[{7}];chain.plugin_digests=['same-native-code'];chain.engine=Engine()
    snapshot=[{'plugin':'test.vst3','plugin_sha256':'same-native-code','parameters':[{'index':7,'name':'FX Param 1','normalized_value':.8}]}]
    assert rms(chain.render([], [note()],1,settings=snapshot))>0
    snapshot[0]['plugin_sha256']='different-code'
    with pytest.raises(ValueError,match='再実行'):chain.render([], [note()],1,settings=snapshot)


def test_demo_worker_combines_shared_source_once_and_vocals_are_not_processed(tmp_path):
    a=sine();sf.write(tmp_path/'reference-other.wav',a,SR,subtype='FLOAT')
    voice=sine(hz=440)*.3;sf.write(tmp_path/'vocals.wav',voice,SR,subtype='FLOAT')
    layers=[]
    for instrument in ['clean_electric_guitar','synth_lead']:
        layers.append({'profile':config(tmp_path,instrument),'notes':[note(instrument)],'preroll':0,
                       'settings':[],'source':'other','instrument':instrument,'run_id':'a'*32,'candidate':'candidate-0'})
    body={'start':0,'end':1,'layers':layers,'strength':.65,'stereo':True,'include_vocals':True,'vocal_gain_db':0}
    (tmp_path/'request.json').write_text(json.dumps(body), encoding="utf-8")
    class Renderer:
        def __init__(self,profile): pass
        def render(self,*args,**kwargs): return a[None,:]
    result=render_demo(tmp_path,Renderer)
    mix,sr=sf.read(tmp_path/'mix.wav',always_2d=True);band,_=sf.read(tmp_path/'instrumental.wav',always_2d=True)
    assert result['original_instrumental_audio_in_mix'] is False and len(result['groups'])==1
    assert len(result['groups'][0]['layers'])==2
    assert mix.shape==(SR,2) and sr==SR and np.max(abs(mix))<1
    gain=result['mix_gain'];fade=np.ones(SR);fade[:1102]=np.linspace(0,1,1102);fade[-6615:]=np.linspace(1,0,6615)
    assert np.allclose(mix-band,voice[:,None]*gain*fade[:,None],atol=3e-7)
    assert not list(tmp_path.glob('dry-*.wav'))


def prepared_demo(connected,server,tmp_path,monkeypatch):
    from server import tones
    job=connected.post('/api/demo').json()['id'];root=server.DATA/'jobs'/job
    run='e'*32;folder=root/'tones'/run;candidate=folder/'candidate-0';candidate.mkdir(parents=True)
    conf=config(tmp_path)
    server.atomic_json(folder/'request.json',{'profile':conf})
    server.atomic_json(folder/'status.json',{'id':run,'status':'done','request':{'instrument':'electric_bass','source':'bass'}})
    server.atomic_json(folder/'result.json',{'candidates':[{'id':'candidate-0'}]})
    (candidate/'processor-0.state').write_bytes(b'state')
    server.atomic_json(candidate/'settings.json',[{'plugin':'test.vst3','parameters':[{'name':'Tone','normalized_value':.5}]}])
    sf.write(root/'stem_bass.wav',sine(4),SR);sf.write(root/'stem_vocals.wav',sine(4,440),SR)
    monkeypatch.setattr(tones,'probe',lambda:True)
    return job,root,{'start':0,'end':4,'layers':[{'run_id':run,'candidate':'candidate-0'}]}


def test_demo_routes_require_session(client):
    assert client.post('/api/jobs/'+'a'*32+'/tone-demos',json={}).status_code==401
    assert client.get('/api/jobs/'+'a'*32+'/tone-demos').status_code==401


def test_demo_api_lifecycle_download_staleness_and_no_paths(connected,server,tmp_path,monkeypatch):
    from server import tones
    job,root,body=prepared_demo(connected,server,tmp_path,monkeypatch)
    class Process:
        returncode=0
        def poll(self):return 0
        def communicate(self,timeout):return None,''
    def start(args,**kwargs):
        assert args[-2]=='--demo-dir';folder=Path(args[-1])
        for kind in ['mix','instrumental','reference']:sf.write(folder/f'{kind}.wav',sine(4),SR)
        server.atomic_json(folder/'result.json',{'duration_seconds':4,'original_instrumental_audio_in_mix':False})
        return Process()
    monkeypatch.setattr(server,'command',start)
    response=connected.post(f'/api/jobs/{job}/tone-demos',json=body)
    assert response.status_code==201
    run=response.json()['id'];folder=root/'tone-demos'/run;base=f'/api/jobs/{job}/tone-demos/{run}'
    process=tones.ACTIVE.get(str(folder))
    if process:tones.monitor(folder,process)
    response=connected.get(base)
    assert response.json()['status']=='done' and response.json()['stale'] is False
    assert str(tmp_path) not in response.text
    assert connected.get(base+'/audio').status_code==200
    assert connected.get(base+'/audio?kind=..%2Frequest.json').status_code==404
    assert connected.get(base+'/download').headers['content-type']=='audio/wav'
    assert connected.get(f'/api/jobs/{job}/tone-demos').json()[0]['status']=='done'
    jobdata=connected.get(f'/api/jobs/{job}').json();notes=jobdata['result']['candidates']['direct']['notes']
    edited=[{**n,'pitch':n['pitch']+1} if n['instrument']=='electric_bass' else n for n in notes]
    assert connected.put(f'/api/jobs/{job}/notes',json={'notes':edited,'bpm':120}).status_code==200
    assert connected.get(base).json()['stale'] is True


def test_demo_missing_vocals_and_invalid_candidates_do_not_fall_back(connected,server,tmp_path,monkeypatch):
    job,root,body=prepared_demo(connected,server,tmp_path,monkeypatch)
    (root/'stem_vocals.wav').unlink()
    assert connected.post(f'/api/jobs/{job}/tone-demos',json=body).status_code==422
    body['include_vocals']=False;body['layers'][0]['candidate']='candidate-9'
    assert connected.post(f'/api/jobs/{job}/tone-demos',json=body).status_code==422
    body['layers'][0]['candidate']='../reference'
    assert connected.post(f'/api/jobs/{job}/tone-demos',json=body).status_code==422


def test_demo_cancellation_and_restart_do_not_publish_partial_audio(connected,server,tmp_path,monkeypatch):
    from server import tones
    job,root,_=prepared_demo(connected,server,tmp_path,monkeypatch)
    run='f'*32;folder=root/'tone-demos'/run;folder.mkdir(parents=True)
    data={'id':run,'status':'running'};server.atomic_json(folder/'status.json',data)
    class Process:
        killed=False
        def poll(self):return None
        def kill(self):self.killed=True
    process=Process();tones.ACTIVE[str(folder)]=process
    base=f'/api/jobs/{job}/tone-demos/{run}'
    assert connected.post(base+'/cancel').json()['status']=='cancelled' and process.killed
    assert connected.get(base+'/audio').status_code==409
    tones.ACTIVE.pop(str(folder),None)
    server.atomic_json(folder/'status.json',data)
    assert connected.get(f'/api/jobs/{job}/tone-demos').json()[0]['status']=='interrupted'
