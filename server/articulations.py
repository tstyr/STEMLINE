"""Explicit guitar/bass articulation metadata and bounded VST MIDI playback.

No articulation detector is implied. Keys and CCs belong to a trusted local
instrument profile; project notes never contain plugin-specific MIDI commands.
"""
import copy
import io
import math
from typing import Literal

import mido
from pydantic import BaseModel, ConfigDict, Field, model_validator

STRINGS = {'acoustic_guitar', 'clean_electric_guitar', 'distorted_electric_guitar', 'acoustic_bass', 'electric_bass'}
BASSES = {'acoustic_bass', 'electric_bass'}
PITCH_KINDS = {'slide', 'bend', 'vibrato'}
KINDS = {'palm_mute', 'staccato', 'harmonic', 'hammer_on', 'pull_off', 'slide', 'bend', 'vibrato', 'slap', 'pop', 'dead_note'}
LABELS = {'palm_mute':'P.M.', 'staccato':'stacc.', 'harmonic':'harm.', 'hammer_on':'H', 'pull_off':'P',
          'slide':'slide', 'bend':'bend', 'vibrato':'vib.', 'slap':'slap', 'pop':'pop', 'dead_note':'dead'}
LEAD = .2
CURVE_STEP = .01


class Articulation(BaseModel):
    model_config = ConfigDict(extra='forbid')
    kind: Literal['palm_mute','staccato','harmonic','hammer_on','pull_off','slide','bend','vibrato','slap','pop','dead_note']
    semitones: float | None = Field(default=None, ge=-12, le=12, allow_inf_nan=False)
    target_pitch: int | None = Field(default=None, ge=0, le=127)
    transition_seconds: float = Field(default=.12, ge=.01, le=2, allow_inf_nan=False)
    rate_hz: float = Field(default=5, ge=.1, le=12, allow_inf_nan=False)
    # Retain curve phase when a held note is cropped into a new project/preview.
    offset_seconds: float = Field(default=0, ge=0, le=1201, allow_inf_nan=False)

    @model_validator(mode='after')
    def valid(self):
        if self.kind == 'slide' and self.target_pitch is None:
            raise ValueError('スライドの到達音高を指定してください')
        if self.kind != 'slide' and self.target_pitch is not None:
            raise ValueError('到達音高はスライド専用です')
        if self.semitones is not None and (self.kind not in {'bend','vibrato'} or self.semitones == 0):
            raise ValueError('半音幅はベンド・ビブラートに0以外で指定してください')
        return self


class ArticulationMap(BaseModel):
    model_config = ConfigDict(extra='forbid')
    keyswitch: int | None = Field(default=None, ge=0, le=127)
    keyswitch_velocity: int = Field(default=1, ge=1, le=127)
    keyswitch_seconds: float = Field(default=.01, ge=.002, le=.1, allow_inf_nan=False)
    cc: dict[int, int] = Field(default_factory=dict, max_length=8)
    lead_seconds: float = Field(default=.03, ge=0, le=.15, allow_inf_nan=False)
    gate: float = Field(default=1, ge=.05, le=1, allow_inf_nan=False)
    velocity_scale: float = Field(default=1, ge=.1, le=1.5, allow_inf_nan=False)
    overlap_seconds: float = Field(default=0, ge=0, le=.1, allow_inf_nan=False)

    @model_validator(mode='after')
    def valid(self):
        if any(not 0 <= cc <= 119 or not 0 <= value <= 127 for cc,value in self.cc.items()):
            raise ValueError('奏法CCは0〜119、値は0〜127で指定してください')
        return self


def clipped_note(note, start, end, origin=0):
    n = copy.deepcopy(note)
    left = max(note['start'], start)
    n['start'], n['end'] = left-origin, min(note['end'], end)-origin
    if n.get('articulation') and left > note['start']:
        n['articulation']['offset_seconds'] = n['articulation'].get('offset_seconds',0)+left-note['start']
    return n


def uses_articulations(notes, profile):
    return bool(profile.articulations or any(n.get('articulation') for n in notes))


def articulated_midi(notes, profile):
    """Single-channel expressive MIDI; reject incompatible overlapping voices."""
    if len(notes) > 4096:
        raise ValueError('奏法再生は4096音以内で指定してください')
    seq = sorted(copy.deepcopy(notes), key=lambda n:(n['start'],n['pitch'],n['end']))
    previous_pitch = {}
    for n in seq:
        key = (n['instrument'], n['pitch'])
        if key in previous_pitch:
            previous_pitch[key]['end'] = min(previous_pitch[key]['end'], n['start'])
        previous_pitch[key] = n
    seq = [n for n in seq if n['end'] > n['start']]
    channel = (profile.midi_channel or 1)-1
    maps = profile.articulations
    # A normal mode is required whenever a persistent switch/CC can latch.
    normal = maps.get('normal', ArticulationMap())
    selected, arts = [], []
    for n in seq:
        art = Articulation.model_validate(n['articulation']) if n.get('articulation') else None
        kind = art.kind if art else 'normal'
        if art and n['instrument'] not in STRINGS:
            raise ValueError('奏法再生はギター・ベースのノート専用です')
        if kind != 'normal' and kind not in PITCH_KINDS and kind not in maps:
            raise ValueError(f'音源プロファイルに奏法マップがありません: {kind}')
        rule = maps.get(kind, normal if kind == 'normal' else ArticulationMap())
        selected.append(rule); arts.append(art)
    collisions = {m.keyswitch for m in maps.values() if m.keyswitch is not None} & {n['pitch'] for n in seq}
    if collisions:
        raise ValueError('キースイッチと演奏ノートの音高が重複しています')
    transitions = set()
    source_ends = [n['end'] for n in seq]
    for n,rule in zip(seq,selected):
        n['end'] = max(n['start']+.001,n['start']+(n['end']-n['start'])*rule.gate)
    for i,(n,art,rule) in enumerate(zip(seq,arts,selected)):
        if art and art.kind in {'hammer_on','pull_off'} and art.offset_seconds == 0:
            previous = [j for j in range(i) if seq[j]['start'] < n['start']]
            if not previous:
                raise ValueError('ハンマリング／プリングの直前のノートがありません')
            j = previous[-1];prev = seq[j]
            same_start = [p for p in previous if abs(seq[p]['start']-prev['start'])<1e-6]
            direction = n['pitch']-prev['pitch']
            if (len(same_start)!=1 or n['start']-source_ends[j]>.08 or abs(direction)>12 or
                    direction*(1 if art.kind=='hammer_on' else -1)<=0):
                raise ValueError('ハンマリング／プリングは近接する単音を上行／下行に指定してください')
            if rule.overlap_seconds:
                prev['end'] = min(n['end'],n['start']+rule.overlap_seconds)
                transitions.add((j,i))
    # Global pitch and CC state cannot represent conflicting voices on one
    # channel. Never bend the rest of a chord or silently discard an annotation.
    for i,n in enumerate(seq):
        kind = arts[i].kind if arts[i] else 'normal'
        for j in range(i+1,len(seq)):
            other = seq[j]
            if other['start'] >= n['end']-1e-6:break
            other_kind = arts[j].kind if arts[j] else 'normal'
            if kind in PITCH_KINDS or other_kind in PITCH_KINDS:
                raise ValueError('ベンド・スライド・ビブラートは単音で指定してください。和音内の個別ベンドは未対応です')
            if kind != other_kind and (i,j) not in transitions:
                raise ValueError('重なるノートの奏法が異なります。パートを分けるか同じ奏法にしてください')

    events=[]
    def add(time,priority,message):events.append((max(0,round(time*960)),priority,message))
    def control(time,rule):
        for cc,value in {**normal.cc,**rule.cc}.items():add(time,2,mido.Message('control_change',channel=channel,control=cc,value=value))
    def switch(time,rule):
        pitch = rule.keyswitch if rule.keyswitch is not None else normal.keyswitch
        if pitch is not None:
            add(time,2,mido.Message('note_on',channel=channel,note=pitch,velocity=rule.keyswitch_velocity))
            add(time+rule.keyswitch_seconds,0,mido.Message('note_off',channel=channel,note=pitch,velocity=0))
    if profile.send_bend_range and any(art and art.kind in PITCH_KINDS for art in arts):
        for cc,value in [(101,0),(100,0),(6,profile.pitch_bend_range),(38,0),(101,127),(100,127)]:
            add(0,1,mido.Message('control_change',channel=channel,control=cc,value=value))
    control(.01,normal);switch(.01,normal)
    add(0,1,mido.Message('pitchwheel',channel=channel,pitch=0))
    point_count=0
    for i,(n,art,rule) in enumerate(zip(seq,arts,selected)):
        on,off=n['start']+LEAD,n['end']+LEAD
        end=off
        kind=art.kind if art else 'normal'
        control(on,rule);switch(on-rule.lead_seconds,rule)
        if art and kind in PITCH_KINDS:
            amount = art.target_pitch-n['pitch'] if kind=='slide' else art.semitones if art.semitones is not None else .25 if kind=='vibrato' else 2
            if abs(amount)>profile.pitch_bend_range:
                raise ValueError('音高変化がプロファイルのpitch_bend_rangeを超えています')
            points=max(1,math.ceil((end-on)/CURVE_STEP));point_count+=points+1
            if point_count>50000:raise ValueError('奏法の制御点が多すぎます。区間を短くしてください')
            last=max(0,(round(end*960)-1)/960-on)
            times=sorted({min(last,step*CURVE_STEP) for step in range(points)}|{last})
            for time in times:
                age=time+art.offset_seconds
                value=amount*math.sin(2*math.pi*art.rate_hz*age) if kind=='vibrato' else amount*min(1,age/art.transition_seconds)
                add(on+time,3,mido.Message('pitchwheel',channel=channel,pitch=int(max(-8192,min(8191,round(value/profile.pitch_bend_range*8192))))))
        else:add(on,3,mido.Message('pitchwheel',channel=channel,pitch=0))
        velocity=max(1,min(127,round(n['velocity']*rule.velocity_scale)))
        add(on,4,mido.Message('note_on',channel=channel,note=n['pitch'],velocity=velocity))
        add(end,0,mido.Message('note_off',channel=channel,note=n['pitch'],velocity=0))
        if art and kind in PITCH_KINDS:add(end,1,mido.Message('pitchwheel',channel=channel,pitch=0))
    final=max((n['end'] for n in seq),default=0)+LEAD+.01
    control(final,normal);switch(final,normal)
    add(final,1,mido.Message('pitchwheel',channel=channel,pitch=0))
    mid=mido.MidiFile(ticks_per_beat=480);track=mido.MidiTrack([mido.MetaMessage('set_tempo',tempo=500000)])
    mid.tracks.append(track);previous=0
    for tick,priority,message in sorted(events,key=lambda x:(x[0],x[1])):
        track.append(message.copy(time=tick-previous));previous=tick
    output=io.BytesIO();mid.save(file=output);return output.getvalue()
