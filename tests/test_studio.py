import io
import json
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest

from server.cache import Cache
from server.music import midi_bytes
from server.scores import xml_bytes
from server.tablature import fingerings
from server.timeline import BeatMap, Timeline, quantize
from evaluation.compare import read_midi


def notes():
    return [dict(instrument="acoustic_guitar",pitch=p,start=i*.5,end=i*.5+.45,velocity=80) for i,p in enumerate([40,45,50,55,59,64])]


def test_tempo_map_round_trip_and_non_destructive_quantization(tmp_path):
    timeline = Timeline(bpm=120, changes=[{"time":2,"bpm":90}], first_downbeat=.1)
    mapping = BeatMap(timeline)
    for time in [0,.1,1,2,3,12]:
        assert mapping.to_seconds(mapping.to_beats(time)) == pytest.approx(time)
    source = notes()
    result = quantize(source,timeline,4,0)
    assert result == source and result is not source
    path = tmp_path/"tempo.mid";path.write_bytes(midi_bytes(source,timeline=timeline))
    result = read_midi(path)
    assert len(result) == len(source)
    for expected, actual in zip(source, sorted(result,key=lambda n:n["start"])):
        assert actual["start"] == pytest.approx(expected["start"],abs=.003)
        assert actual["end"] == pytest.approx(expected["end"],abs=.003)


def test_musicxml_and_tab_encode_notes_strings_and_capo():
    root = ET.fromstring(xml_bytes(notes()))
    assert root.tag == "score-partwise" and len(root.findall(".//note/pitch")) >= 6
    tab = ET.fromstring(xml_bytes(notes(), settings={"tab":{"capo":0}},tab=True))
    assert tab.findtext(".//clef/sign") == "TAB"
    assert len(tab.findall(".//staff-tuning")) == 6
    assert len(tab.findall(".//technical/fret")) >= 6
    assert tab.findtext(".//capo") == "0"


def test_fingering_has_no_simultaneous_string_collisions():
    chord = [{**n,"start":0,"end":1} for n in notes()]
    result = fingerings(chord)
    strings = [n["string"] for n in result["notes"] if n["string"]]
    assert len(strings)==len(set(strings))==6
    assert all(n["fret"]==0 for n in result["notes"])
    unplayable = fingerings([{**notes()[0],"pitch":10}])
    assert unplayable["warnings"] and unplayable["notes"][0]["string"] is None


def test_cache_invalidates_changed_settings_and_audio(tmp_path, monkeypatch):
    monkeypatch.setenv("STEMLINE_CACHE_ROOT",str(tmp_path/"shared"))
    job = tmp_path/"job";job.mkdir();(job/"audio.wav").write_bytes(b"example-audio")
    cache = Cache(job)
    cache.put("direct",{"model":"small"},notes())
    assert cache.get("direct",{"model":"small"}) == notes()
    assert cache.get("direct",{"model":"medium"}) is None
    (job/"audio.wav").write_bytes(b"different-audio")
    assert Cache(job).get("direct",{"model":"small"}) is None


def test_export_endpoints_include_band_parts_xml_and_lyrics(connected):
    job_id = connected.post("/api/demo").json()["id"]
    response = connected.post(f"/api/jobs/{job_id}/export",json={"format":"bundle"})
    assert response.status_code == 200
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert {"band.mid","full_score.musicxml","acoustic_piano.mid","electric_bass.mid","electric_bass_tab.musicxml","lyrics.lrc","manifest.json"} <= set(archive.namelist())
    response = connected.post(f"/api/jobs/{job_id}/export",json={"format":"part-midi","part":"acoustic_piano"})
    assert response.status_code==200 and response.content.startswith(b"MThd")


def test_manual_word_timing_is_saved_and_remains_within_line(connected):
    identifier=connected.post("/api/demo").json()["id"]
    lyrics=connected.get(f"/api/jobs/{identifier}").json()["result"]["lyrics"]
    lyrics["segments"][0]["word_timing"]="manual"
    lyrics["segments"][0]["words"][0]["end"]=1.4
    assert connected.put(f"/api/jobs/{identifier}/lyrics",json=lyrics).status_code==200
    saved=connected.get(f"/api/jobs/{identifier}").json()["lyrics_edited"]
    assert saved["segments"][0]["words"][0]["end"]==1.4


def test_quote_has_no_side_effect_and_unknown_cost_is_not_zero(connected):
    result=connected.post("/api/providers/quote",json={"remote_hourly_usd":2,"remote_estimated_seconds":300}).json()
    assert result["estimated_usd"]==pytest.approx(1/6)
    assert connected.post("/api/providers/quote",json={}).json()["estimated_usd"] is None


def test_xml_extension_and_bad_part_are_handled(connected):
    identifier=connected.post("/api/demo").json()["id"]
    response=connected.post(f"/api/jobs/{identifier}/export",json={"format":"xml"})
    assert response.status_code==200 and 'full_score.xml' in response.headers['content-disposition']
    assert ET.fromstring(response.content).tag=='score-partwise'
    assert connected.post(f"/api/jobs/{identifier}/export",json={"format":"part-midi","part":"../private"}).status_code==422


def test_realigned_child_merges_into_parent_only_in_selected_range(connected,server,monkeypatch):
    monkeypatch.setattr(server,'probe',lambda: {'lyrics':True})
    identifier=connected.post('/api/demo').json()['id']
    response=connected.post(f'/api/jobs/{identifier}/lyrics/realign',json={'start':.5,'end':3,'text':'revised','language':'en'})
    assert response.status_code==201
    child=response.json()['id']
    # Test-only inference result; no model or external API is invoked.
    server.atomic_json(server.DATA/'jobs'/child/'result.json',{'candidates':{'direct':{'notes':[]}},'lyrics':{
        'mode':'align','language':'en','source':'original','model':'test-only','warnings':[],
        'segments':[{'start':.1,'end':1.5,'text':'revised','words':[]}]}})
    server.update(child,status='done',progress=1)
    assert connected.post(f'/api/jobs/{identifier}/lyrics/merge',json={'child_id':child}).status_code==200
    lyrics=connected.get(f'/api/jobs/{identifier}').json()['lyrics_edited']['segments']
    assert lyrics[0]['start']==pytest.approx(.6) and lyrics[0]['text']=='revised'
    assert lyrics[1]['start']==4


def test_experimental_selection_runs_on_audio_and_keeps_supported_candidate(tmp_path):
    import soundfile as sf
    from server.selection import select
    path=tmp_path/'tone.wav'
    t=np.arange(32000)/16000
    sf.write(path,.2*np.sin(2*np.pi*440*t),16000)
    event=dict(instrument='voice',pitch=69,start=.1,end=1.8,velocity=80)
    result=select({'direct':{'notes':[event]},'separated':{'notes':[event]}},path)
    assert result['notes']==[event] and result['decisions']['voice']['source']=='direct'
    assert result['accuracy_verified'] is False
