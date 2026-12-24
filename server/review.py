"""Bounded, non-destructive note review. Scores prioritize checks, not error probabilities."""
from bisect import bisect_left
from collections import OrderedDict, defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import soundfile as sf

STEM_INSTRUMENTS = {
    'vocals': {'voice'}, 'bass': {'acoustic_bass','electric_bass'}, 'drums': {'drums'},
    'piano': {'acoustic_piano','electric_piano'},
    'guitar': {'acoustic_guitar','clean_electric_guitar','distorted_electric_guitar'},
}


def stem_for(instrument, directory, available=None):
    def present(stem):
        return (available is None or stem in available) and (directory/f"stem_{stem}.wav").is_file()
    for stem,instruments in STEM_INSTRUMENTS.items():
        if instrument in instruments:
            path = directory/f'stem_{stem}.wav'
            if present(stem):
                return path
    stem = 'accompaniment' if instrument not in STEM_INSTRUMENTS['piano']|STEM_INSTRUMENTS['guitar'] and present('accompaniment') else 'other'
    path = directory/f'stem_{stem}.wav'
    if instrument not in {'voice','drums','acoustic_bass','electric_bass'} and present(stem):
        return path
    return None


class Evidence:
    """Small FFT windows on demand. Never load a complete song or spectrogram."""
    def __init__(self):
        self.stack = ExitStack()
        self.files = {}
        self.windows = OrderedDict()

    def __enter__(self): return self
    def __exit__(self,*args): return self.stack.__exit__(*args)

    def measure(self,path,note):
        if path not in self.files:
            self.files[path] = self.stack.enter_context(sf.SoundFile(path))
        source = self.files[path]
        best = {'support':0., 'harmonic_power':0., 'rms':0., 'stem':path.stem.removeprefix('stem_')}
        for fraction in (.25,.75):
            center = note['start']+(note['end']-note['start'])*fraction
            frame = round(center*25)
            key = (path,frame)
            if key not in self.windows:
                start = max(0,round(frame/25*source.samplerate)-4096)
                source.seek(min(source.frames,start))
                y = source.read(8192,dtype='float32',always_2d=True)
                if not len(y) or not np.isfinite(y).all():
                    continue
                rms = float(np.sqrt(np.mean(y.astype('float64')**2)))
                y = y-y.mean(axis=0)
                power = np.mean(np.abs(np.fft.rfft(y*np.hanning(len(y))[:,None],n=8192,axis=0))**2,axis=1)
                frequency = np.fft.rfftfreq(8192,1/source.samplerate)
                self.windows[key] = (power,frequency,rms)
                if len(self.windows)>256:
                    self.windows.popitem(last=False)
            else:
                self.windows.move_to_end(key)
            power,frequency,rms = self.windows[key]
            total = max(float(power[frequency>=20].sum()),1e-15)
            hz = 440*2**((note['pitch']-69)/12)
            harmonic = 0.
            for multiple,weight in ((1,1.),(2,.5),(3,.25)):
                target = hz*multiple
                width = max(source.samplerate/8192,target*(2**(1/24)-1))
                harmonic += weight*float(power[np.abs(frequency-target)<=width].sum())
            value = {'support':min(1.,harmonic/total),'harmonic_power':harmonic,'rms':rms,'stem':best['stem']}
            if value['support']>best['support']:
                best = value
        return best


def review(notes,candidates,directory,limit=100,audio_budget=1000,available_stems=None):
    directory = Path(directory)
    reasons = defaultdict(dict)
    pairs,groups = [],defaultdict(list)
    def flag(index,code,label,weight,related=None):
        entry = {'code':code,'label':label,'weight':weight}
        if related is not None:
            entry['related_index'] = related
        reasons[index][code] = entry
    for index,n in enumerate(notes):
        groups[n['pitch']].append(index)
        if n['instrument']!='drums' and n['end']-n['start']<.05:
            flag(index,'short','短すぎる音の候補',10)
        bounds = (23,67) if 'bass' in n['instrument'] else (40,88) if n['instrument']=='voice' else None
        if bounds and not bounds[0]<=n['pitch']<=bounds[1]:
            flag(index,'range','楽器の一般的な音域から離れた音',10)
    for indexes in groups.values():
        indexes.sort(key=lambda i:notes[i]['start'])
        for position,index in enumerate(indexes):
            n = notes[index]
            # Cap dense unisons to eight neighbours per note; no quadratic scan.
            for other in indexes[max(0,position-8):position]:
                p = notes[other]
                if n['start']-p['start']>.08:
                    continue
                overlap = min(n['end'],p['end'])-max(n['start'],p['start'])
                if overlap <= 0:
                    continue
                if n['instrument']==p['instrument'] and n['start']-p['start']<.03:
                    flag(index,'duplicate','同じ楽器の重複候補',25,other)
                elif n['instrument']!='drums' and p['instrument']!='drums' and n['instrument']!=p['instrument']:
                    if overlap/min(n['end']-n['start'],p['end']-p['start']) >= .6:
                        flag(index,'unison','別パートと同時・同音高（ユニゾンの可能性あり）',15,other)
                        flag(other,'unison','別パートと同時・同音高（ユニゾンの可能性あり）',15,index)
                        if len(pairs)<20000:
                            pairs.append((index,other))
    indexed = []
    indexed_count = 0
    def identity(n):
        return n['instrument'],n['pitch'],n['start'],n['end']
    sources = {identity(n) for key,candidate in candidates.items() if key not in {'band','auto'} for n in candidate.get('notes',[])}
    for key,candidate in candidates.items():
        lookup = defaultdict(list)
        for n in candidate.get('notes',[]):
            # Combined candidates repeat notes of their sources; a copy is not a second vote.
            if key == 'band' and identity(n) in sources:
                continue
            if indexed_count>=200000:
                break
            lookup[(n['instrument'],n['pitch'])].append(n['start'])
            indexed_count += 1
        for values in lookup.values():
            values.sort()
        if lookup:
            indexed.append(lookup)
    by_instrument = defaultdict(list)
    for index,n in enumerate(notes):
        by_instrument[n['instrument']].append(index)
    for instrument,indexes in by_instrument.items():
        if instrument == 'drums':
            continue
        indexes.sort(key=lambda i:notes[i]['start'])
        for position,index in enumerate(indexes):
            for other in indexes[max(0,position-8):position]:
                if notes[index]['start']-notes[other]['start']<=.08 and abs(notes[index]['pitch']-notes[other]['pitch'])==12:
                    flag(index,'octave','同時に並ぶオクターブ音の候補',15,other)
    for index,n in enumerate(notes):
        if len(indexed)<2:
            break
        votes = 0
        for lookup in indexed:
            values = lookup.get((n['instrument'],n['pitch']),[])
            position = bisect_left(values,n['start'])
            if any(abs(start-n['start'])<=.08 for start in values[max(0,position-1):position+1]):
                votes += 1
        if votes < 2:
            flag(index,'disagreement','採譜候補間で一致が少ない音',15)
    evidence = {}
    # Structural suspects first, then ordinary notes to find weak audio support.
    ordered = sorted(range(len(notes)),key=lambda i:(-sum(r['weight'] for r in reasons[i].values()),notes[i]['start'],i))
    with Evidence() as reader:
        for index in ordered[:audio_budget]:
            n = notes[index]
            path = stem_for(n['instrument'],directory,available_stems)
            if path is None or n['instrument']=='drums':
                continue
            try:
                value = reader.measure(path,n)
            except (OSError,RuntimeError,ValueError):
                continue
            evidence[index] = value
            if value['support']<.025:
                flag(index,'weak_support','対応stemの音高支持が弱い音',20)
    for index,other in pairs:
        a,b = evidence.get(index),evidence.get(other)
        if not a or not b or a['stem']==b['stem']:
            continue
        difference = 10*np.log10((a['harmonic_power']+1e-15)/(b['harmonic_power']+1e-15))
        weak,related,value = (other,index,b) if difference>=10 else (index,other,a)
        if abs(difference)>=10 and value['support']<.12:
            flag(weak,'leakage','別stemからの音漏れ疑い（音高成分に10dB以上の差）',35,related)
    ranked = sorted((i for i in reasons if reasons[i]),key=lambda i:(-sum(r['weight'] for r in reasons[i].values()),notes[i]['start'],i))
    return {'items':[{'index':i,'note':notes[i],'priority':sum(r['weight'] for r in reasons[i].values()),
                'reasons':list(reasons[i].values()),'audio_evidence':evidence.get(i)} for i in ranked[:limit]],
            'note_count':len(notes),'flagged_count':len(ranked),'audio_checked_count':len(evidence),
            'audio_budget':audio_budget,'audio_truncated':len(notes)>audio_budget,
            'candidate_index_truncated':indexed_count>=200000,'modified_notes':False,
            'method':'review-priority-v1','score_is_probability':False,
            'notice':'確認順を示す候補です。ユニゾンや弱い音も含むため、自動削除は行いません。'}
