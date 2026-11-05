"""Dataset integrity checks, without network access or copyrighted fixtures."""
import hashlib

import mido
import numpy as np
import pytest
import soundfile as sf

from evaluation.multtipop import prepare, preserve, validate_pair
from server.music import midi_bytes


def pair(folder):
    reference = folder / "aligned.mid"
    reference.write_bytes(midi_bytes([dict(instrument="electric_bass", pitch=45,
        start=.1, end=.8, velocity=80)]))
    sf.write(folder / "audio.wav", np.zeros((44100, 2)), 44100, subtype="PCM_16")
    return {"aligned_midi_checksum": hashlib.sha256(reference.read_bytes()).hexdigest(),
        "youtube": {"start": 15, "end": 16}}


def test_pair_requires_official_reference_hash_and_aligned_audio(tmp_path):
    metadata = pair(tmp_path)
    assert validate_pair(tmp_path, metadata) == (1, 1)
    with pytest.raises(ValueError, match="SHA-256"):
        validate_pair(tmp_path, {**metadata, "aligned_midi_checksum": "0" * 64})
    sf.write(tmp_path / "audio.wav", np.zeros((22050, 2)), 44100, subtype="PCM_16")
    with pytest.raises(ValueError, match="長さ"):
        validate_pair(tmp_path, metadata)


def test_pair_rejects_dangling_notes_instead_of_repairing_reference(tmp_path):
    metadata = pair(tmp_path)
    reference = tmp_path / "aligned.mid"
    mid = mido.MidiFile(reference)
    for track in mid.tracks:
        track[:] = [e for e in track if e.type != "note_off"]
    mid.save(reference)
    metadata["aligned_midi_checksum"] = hashlib.sha256(reference.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="note_off"):
        validate_pair(tmp_path, metadata)


def test_resumed_download_never_overwrites_different_local_content(tmp_path):
    path = tmp_path / "reference.mid"
    preserve(path, b"original")
    preserve(path, b"original")
    with pytest.raises(ValueError, match="既存ファイル"):
        preserve(path, b"different")
    assert path.read_bytes() == b"original"


@pytest.mark.parametrize('identifiers,split', [(['../escape'],'test'), (['same','same'],'test'), (['valid'],'train'), ([], 'dev')])
def test_dataset_selection_validated_before_network_or_files(tmp_path, identifiers, split):
    output = tmp_path/'data'
    with pytest.raises(ValueError):
        prepare(output, song_ids=identifiers, split=split)
    assert not output.exists()
