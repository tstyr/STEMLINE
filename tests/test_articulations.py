import copy
import io
import json
from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError

from server.articulations import LEAD, clipped_note
from server.music import Note, midi_bytes
from server.tone import Profile, phrase_midi, demo_notes, MatchRequest, fingerprint
from server.tone_worker import VSTChain


def note(pitch=60,start=0,end=.5,kind=None,**extra):
    n=dict(instrument='clean_electric_guitar',pitch=pitch,start=start,end=end,velocity=80)
    if kind:n['articulation']={'kind':kind,**extra}
    return n


def profile(tmp_path,**extra):
    path=tmp_path/'sound.vst3';state=tmp_path/'sound.state';path.touch();state.write_bytes(b'state')
    return Profile.model_validate({'id':'guitar','name':'Guitar','instruments':['clean_electric_guitar'],
        'chain':[{'plugin':str(path),'state':str(state),'search':[{'name':'Tone','values':[0,1]}]}],**extra})


def events(data):
    mid=mido.MidiFile(file=io.BytesIO(data));time=0;result=[]
    for m in mid:
        time+=m.time
        result.append((round(time,6),m))
    return result


def modes():
    return {'normal':{'keyswitch':24,'cc':{110:0,111:0}},
            'palm_mute':{'keyswitch':25,'cc':{110:90}},'harmonic':{'cc':{111:127}},
            'hammer_on':{'keyswitch':26,'overlap_seconds':.03},
            'pull_off':{'keyswitch':27,'overlap_seconds':.03},'staccato':{'gate':.4,'velocity_scale':.8}}


def test_legacy_note_shape_and_compact_annotation_roundtrip():
    assert Note.model_validate(note()).model_dump()==note()
    n=Note.model_validate(note(kind='palm_mute')).model_dump()
    assert n['articulation']=={'kind':'palm_mute'}
    assert Note.model_validate(n).model_dump()==n


@pytest.mark.parametrize('change',[
    {'articulation':{'kind':'unknown'}}, {'instrument':'drums','articulation':{'kind':'bend'}},
    {'instrument':'synth_lead','articulation':{'kind':'vibrato'}},
    {'articulation':{'kind':'slap'}},{'articulation':{'kind':'slide'}},
    {'articulation':{'kind':'slide','target_pitch':60}},
    {'articulation':{'kind':'slide','target_pitch':100}},
    {'articulation':{'kind':'bend','semitones':0}},
    {'articulation':{'kind':'bend','semitones':float('nan')}},
    {'articulation':{'kind':'vibrato','rate_hz':float('inf')}},
    {'articulation':{'kind':'palm_mute','cc':{110:127}}},
])
def test_invalid_or_plugin_specific_note_commands_are_rejected(change):
    with pytest.raises(ValidationError):Note.model_validate({**note(),**change})


@pytest.mark.parametrize('maps',[
    {'palm_mute':{'keyswitch':25}},
    {'normal':{'keyswitch':24},'palm_mute':{'cc':{110:90}}},
    {'normal':{'cc':{110:0}},'palm_mute':{'keyswitch':25,'cc':{110:90}}},
    {'normal':{},'palm_mute':{'cc':{123:0}}},
    {'normal':{},'strange':{}},
])
def test_profile_requires_complete_normal_reset(tmp_path,maps):
    with pytest.raises(ValidationError):profile(tmp_path,articulations=maps)


def test_rpn_does_not_silently_clobber_custom_sample_ccs(tmp_path):
    with pytest.raises(ValidationError):profile(tmp_path,send_bend_range=True,articulations={'normal':{'cc':{100:0}},'palm_mute':{'cc':{100:127}}})


def test_keyswitch_cc_switches_and_normal_reset_without_editing_notes(tmp_path):
    p=profile(tmp_path,articulations=modes(),midi_channel=2)
    seq=[note(start=.1,end=.3,kind='palm_mute'),note(64,.4,.6,'harmonic'),note(67,.7,.9)]
    original=copy.deepcopy(seq);out=events(phrase_midi(seq,p));assert seq==original
    def cc_at(time,cc):return [m.value for t,m in out if abs(t-time)<.002 and m.type=='control_change' and m.control==cc]
    assert cc_at(.1+LEAD,110)==[90]
    assert cc_at(.4+LEAD,110)==[0] and cc_at(.4+LEAD,111)==[127]
    assert cc_at(.7+LEAD,110)==[0] and cc_at(.7+LEAD,111)==[0]
    hits=[(t,m) for t,m in out if m.type=='note_on']
    assert any(t<.1+LEAD and m.note==25 for t,m in hits)
    assert any(abs(t-(.4+LEAD-.03))<.002 and m.note==24 for t,m in hits)
    assert {m.channel for t,m in out if not m.is_meta}=={1}
    for pitch in {m.note for _,m in hits}:
        assert sum(m.type=='note_on' and m.note==pitch for _,m in out)==sum(m.type=='note_off' and m.note==pitch for _,m in out)


def test_gate_velocity_and_duplicate_pitches_do_not_leave_stuck_notes(tmp_path):
    p=profile(tmp_path,articulations={'staccato':{'gate':.4,'velocity_scale':.8}})
    out=events(phrase_midi([note(start=.1,end=.6,kind='staccato')],p))
    on=next((t,m) for t,m in out if m.type=='note_on');off=next(t for t,m in out if m.type=='note_off')
    assert on[0]==pytest.approx(.3,abs=.002) and off==pytest.approx(.5,abs=.002) and on[1].velocity==64
    p=profile(tmp_path,articulations=modes())
    out=events(phrase_midi([note(start=0,end=1),note(start=.5,end=1.2,kind='palm_mute')],p))
    sounding=[(t,m.type) for t,m in out if m.type in {'note_on','note_off'} and m.note==60]
    assert sounding[:3]==[(.2,'note_on'),(.7,'note_off'),(.7,'note_on')]


def test_hammer_and_pull_create_legato_overlap_and_validate_direction(tmp_path):
    p=profile(tmp_path,articulations=modes())
    seq=[note(60,0,.3),note(64,.3,.6,'hammer_on'),note(60,.6,.9,'pull_off')]
    out=events(phrase_midi(seq,p))
    assert next(t for t,m in out if m.type=='note_off' and m.note==60)==pytest.approx(.53,abs=.002)
    assert next(t for t,m in out if m.type=='note_off' and m.note==64)==pytest.approx(.83,abs=.002)
    out=events(phrase_midi([note(60,0,.8),note(64,.3,.6,'hammer_on')],p))
    assert next(t for t,m in out if m.type=='note_off' and m.note==60)==pytest.approx(.53,abs=.002)
    for seq in [[note(kind='hammer_on')],[note(64,0,.3),note(60,.3,.6,'hammer_on')],
                [note(60,0,.1),note(64,.8,1,'hammer_on')]]:
        with pytest.raises(ValueError):phrase_midi(seq,p)


@pytest.mark.parametrize('kind,extra',[('bend',{'semitones':2}),('slide',{'target_pitch':62}),('vibrato',{'semitones':.25})])
def test_pitch_gestures_and_resets(tmp_path,kind,extra):
    out=events(phrase_midi([note(60,0,.5,kind,**extra),note(64,.5,1)],profile(tmp_path)))
    values=[m.pitch for t,m in out if m.type=='pitchwheel' and LEAD<=t<LEAD+.5]
    assert max(values)>900
    if kind=='vibrato':assert min(values)<-900
    assert [m.pitch for t,m in out if m.type=='pitchwheel' and abs(t-(LEAD+.5))<.001]==[0,0]
    assert [m.pitch for t,m in out if m.type=='pitchwheel'][-1]==0
    assert not any(m.type=='control_change' and m.control in {6,38,100,101} for _,m in out)


def test_explicit_pitch_range_rpn_and_crop_keep_curve_phase(tmp_path):
    p=profile(tmp_path,pitch_bend_range=12,send_bend_range=True)
    out=events(phrase_midi([note(kind='bend',semitones=7)],p))
    assert any(m.type=='control_change' and m.control==6 and m.value==12 for _,m in out)
    original=note(64,0,1,'slide',target_pitch=62)
    cropped=clipped_note(original,.3,.8,.3)
    assert cropped['articulation']['offset_seconds']==pytest.approx(.3) and original['articulation'].get('offset_seconds',0)==0
    out=events(phrase_midi([cropped],profile(tmp_path)))
    assert next(m.pitch for t,m in out if m.type=='pitchwheel' and abs(t-LEAD)<.002)==-8192
    seq,pre=demo_notes([original],'clean_electric_guitar',.3,.8)
    assert pre==.3 and seq[0]['start']==0


def test_conflicting_modes_polyphonic_bend_and_missing_maps_fail_explicitly(tmp_path):
    for seq in [[note(kind='bend'),note(64,0,.5)], [note(kind='palm_mute')],
                [note(60,0,1,'bend',semitones=3)]]:
        with pytest.raises(ValueError):phrase_midi(seq,profile(tmp_path))
    with pytest.raises(ValueError):phrase_midi([note(kind='palm_mute'),note(64,0,.5)],profile(tmp_path,articulations=modes()))
    with pytest.raises(ValueError,match='キースイッチ'):phrase_midi([note(pitch=24,kind='palm_mute')],profile(tmp_path,articulations=modes()))


def test_portable_midi_has_annotations_but_no_plugin_specific_controls():
    out=events(midi_bytes([note(kind='palm_mute')]))
    assert any(m.type=='text' and 'palm_mute' in m.text for _,m in out)
    assert not any(m.type in {'control_change','pitchwheel'} for _,m in out)
    assert next(t for t,m in out if m.type=='note_on')==0


def test_vst_worker_loads_expressive_midi_and_removes_preparation_audio(tmp_path):
    class Synth:
        events=[]
        def load_state(self,_):pass
        def clear_midi(self):pass
        def load_midi(self,path,**kwargs):self.events=events(Path(path).read_bytes())
        def add_midi_note(self,*args):pytest.fail('Articulations must use the MIDI event path')
    class Engine:
        def render(self,seconds):assert seconds==pytest.approx(1+LEAD)
        def get_audio(self):return np.ones((2,round((1+LEAD)*44100)),dtype='float32')
    synth=Synth();chain=VSTChain.__new__(VSTChain);chain.profile=profile(tmp_path);chain.processors=[synth];chain.controls=[];chain.engine=Engine()
    result=chain.render([], [note(end=1,kind='bend')],1)
    assert result.shape==(2,44100) and any(m.type=='pitchwheel' for _,m in synth.events)


def test_notes_project_and_score_exports_preserve_annotations(connected,server):
    job=connected.post('/api/demo').json()['id'];base=f'/api/jobs/{job}'
    notes=connected.get(base).json()['result']['candidates']['direct']['notes'];index=next(i for i,n in enumerate(notes) if n['instrument']=='electric_bass')
    notes[index]['articulation']={'kind':'slap'}
    assert connected.put(base+'/notes',json={'notes':notes,'bpm':120}).status_code==200
    assert connected.get(base).json()['edited']['notes'][index]['articulation']=={'kind':'slap'}
    backup=connected.get(base+'/project');assert backup.status_code==200
    imported=connected.post('/api/projects/import',files={'file':('project.zip',backup.content)});assert imported.status_code==201
    restored=connected.get('/api/jobs/'+imported.json()['id']).json();assert restored['edited']['notes'][index]['articulation']=={'kind':'slap'}
    xml=connected.post(base+'/export',json={'format':'musicxml','part':'electric_bass'});assert xml.status_code==200 and b'slap' in xml.content


def test_unmapped_articulation_rejected_before_native_worker(connected,server,tmp_path,monkeypatch):
    from server import tones
    job=connected.post('/api/demo').json()['id'];base=f'/api/jobs/{job}'
    notes=connected.get(base).json()['result']['candidates']['direct']['notes']
    for n in notes:
        if n['instrument']=='electric_bass':n['articulation']={'kind':'palm_mute'}
    assert connected.put(base+'/notes',json={'notes':notes}).status_code==200
    conf=profile(tmp_path).model_dump();conf.update(instruments=['electric_bass'])
    path=tmp_path/'profiles.json';path.write_text(json.dumps([conf]), encoding="utf-8");monkeypatch.setenv('STEMLINE_TONE_PROFILES',str(path))
    monkeypatch.setattr(server,'command',lambda *a,**kw:pytest.fail('Must validate before native startup'))
    response=connected.post(base+'/tones',json={'instrument':'electric_bass','source':'bass','profile_id':'guitar','start':0,'end':4,'trials':3})
    assert response.status_code==422 and '奏法マップ' in response.text
