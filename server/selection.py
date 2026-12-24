"""Auditable experimental candidate selection. Scores are heuristics, not probabilities."""
from bisect import bisect_left

import numpy as np


def select(candidates, audio_path, baseline="direct", stem_paths=None, cache=None):
    if len(candidates) == 1 and baseline in candidates:
        return {"label": "自動選択（候補1件）", "notes": candidates[baseline]["notes"],
                "method": "single-candidate", "accuracy_verified": False}
    import librosa
    from pathlib import Path
    from server.cache import digest_file
    features = {}
    def support_features(path, drums=False):
        key = (str(path), drums)
        if key not in features:
            parameters = {"source_sha256": digest_file(path), "drums": drums, "sr": 16000, "hop": 256}
            saved = cache.get_array("selection-features", parameters) if cache else None
            if saved is None:
                y, sr = librosa.load(str(path), sr=16000, mono=True)
                if drums:
                    power = np.abs(librosa.stft(y, n_fft=1024, hop_length=256))**2
                    frequency = librosa.fft_frequencies(sr=sr, n_fft=1024)
                    bands = np.array([power[frequency < 180].sum(axis=0),
                        power[(frequency >= 180) & (frequency < 5000)].sum(axis=0),
                        power[frequency >= 5000].sum(axis=0)])
                    values = np.maximum(0, np.diff(bands, axis=1, prepend=0))
                else:
                    values = np.abs(librosa.cqt(y, sr=sr, hop_length=256,
                        fmin=float(librosa.midi_to_hz(24)), n_bins=92))
                saved = values.astype("float32", copy=False)
                if cache:
                    cache.put_array("selection-features", parameters, saved)
            values = np.asarray(saved)
            energy = np.maximum(np.max(values, axis=0), 1e-8)
            features[key] = (values, energy)
        return features[key]
    instruments = {n["instrument"] for candidate in candidates.values() for n in candidate["notes"]}
    selected, decisions = [], {}
    for instrument in sorted(instruments):
        support_path = (stem_paths or {}).get(instrument, audio_path)
        # Missing stems (e.g. compact remote results) use the original explicitly.
        if not Path(support_path).is_file():
            support_path = audio_path
        is_drums = instrument == "drums"
        cqt, energy = support_features(support_path, is_drums)
        variants = {key: [n for n in candidate["notes"] if n["instrument"] == instrument]
                    for key, candidate in candidates.items()}
        base_count = max(len(variants.get(baseline, [])), 1)
        scores = {}
        for key, notes in variants.items():
            if not notes:
                continue
            agreement, support = [], []
            others = [n for other, seq in variants.items() if other != key for n in seq]
            # Index by pitch to avoid quadratic comparisons on dense full songs.
            indexed = {}
            for n in others:
                indexed.setdefault(n["pitch"], []).append((n["start"], id(n)))
            for pitch in indexed:
                indexed[pitch].sort()
            for n in notes:
                near = indexed.get(n["pitch"], [])
                near = near[bisect_left(near, (n["start"]-.08, 0)):bisect_left(near, (n["start"]+.08, 0))]
                # The combined candidate reuses note objects of its sources: a copy is not a second opinion.
                agreement.append(any(source != id(n) for _, source in near))
                frame = min(cqt.shape[1]-1, max(0, round((n["start"] if is_drums else (n["start"]+n["end"])/2)*16000/256)))
                pitch = ({35: 0, 36: 0, 38: 1, 40: 1, 42: 2, 44: 2, 46: 2}.get(n["pitch"], -1)
                         if is_drums else n["pitch"]-24)
                support.append(float(np.max(cqt[pitch, max(0,frame-1):frame+2]/energy[max(0,frame-1):frame+2]))
                               if 0 <= pitch < cqt.shape[0] else 0)
            coverage = min(len(notes)/base_count, base_count/len(notes))
            scores[key] = .45*float(np.mean(agreement)) + .35*float(np.mean(support)) + .2*coverage
        if not scores:
            continue
        if not variants.get(baseline) and sum(bool(seq) for seq in variants.values()) < 2:
            # A specialist alone must not create an unsupported new instrument track.
            continue
        best = max(scores, key=scores.get)
        if baseline in scores and scores[best] < scores[baseline]+.10:
            best = baseline
        selected.extend(variants[best])
        decisions[instrument] = {"source": best, "scores": scores,
                                 "support_audio": Path(support_path).name,
                                 "reason": "対応stemの音高・打点支持、他候補との一致、音数の均衡。小差は基準候補を維持。"}
    return {"label": "自動選択（実験的）", "notes": selected, "decisions": decisions,
            "method": "stem-agreement-support-coverage-v3", "baseline": baseline, "accuracy_verified": False}
