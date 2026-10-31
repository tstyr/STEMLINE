"""Auditable experimental candidate selection. Scores are heuristics, not probabilities."""
import numpy as np


def select(candidates, audio_path):
    import librosa
    y, sr = librosa.load(str(audio_path), sr=16000, mono=True)
    cqt = np.abs(librosa.cqt(y, sr=sr, hop_length=512, fmin=float(librosa.midi_to_hz(24)), n_bins=92))
    energy = np.maximum(np.max(cqt, axis=0), 1e-8)
    instruments = {n["instrument"] for candidate in candidates.values() for n in candidate["notes"]}
    selected, decisions = [], {}
    for instrument in sorted(instruments):
        variants = {key: [n for n in candidate["notes"] if n["instrument"] == instrument]
                    for key, candidate in candidates.items()}
        base_count = max(len(variants.get("direct", [])), 1)
        scores = {}
        for key, notes in variants.items():
            if not notes:
                continue
            agreement, support = [], []
            others = [n for other, seq in variants.items() if other != key for n in seq]
            # Index by pitch to avoid quadratic comparisons on dense full songs.
            indexed = {}
            for n in others:
                indexed.setdefault(n["pitch"], []).append(n["start"])
            for pitch in indexed:
                indexed[pitch] = np.asarray(sorted(indexed[pitch]))
            for n in notes:
                times = indexed.get(n["pitch"], np.array([]))
                i = int(np.searchsorted(times, n["start"]))
                agreement.append(any(abs(float(t)-n["start"]) < .08 for t in times[max(0,i-1):i+1]))
                frame = min(cqt.shape[1]-1, max(0, round((n["start"]+n["end"])/2*sr/512)))
                pitch = n["pitch"]-24
                support.append(float(cqt[pitch, frame]/energy[frame]) if 0 <= pitch < cqt.shape[0] else 0)
            coverage = min(len(notes)/base_count, base_count/len(notes))
            scores[key] = .45*float(np.mean(agreement)) + .35*float(np.mean(support)) + .2*coverage
            # Drum band classification is not scored by pitched harmonic support.
            if instrument == "drums" and key == "specialist":
                scores[key] -= .2
        if not scores:
            continue
        if not variants.get("direct") and sum(bool(seq) for seq in variants.values()) < 2:
            # A specialist alone must not create an unsupported new instrument track.
            continue
        best = max(scores, key=scores.get)
        if "direct" in scores and scores[best] < scores["direct"]+.10:
            best = "direct"
        selected.extend(variants[best])
        decisions[instrument] = {"source": best, "scores": scores,
                                 "reason": "音源の音高支持・他候補との一致・音数の均衡。小差は原曲候補を維持。"}
    return {"label": "自動選択（実験的）", "notes": selected, "decisions": decisions,
            "method": "agreement-harmonic-coverage-v1", "accuracy_verified": False}
