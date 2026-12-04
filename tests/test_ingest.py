import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ingest import _audio_creation_time, load_from_audio_dir, load_messages


def test_audio_creation_time_falls_back_to_mtime_without_ffprobe(tmp_path, monkeypatch):
    import subprocess

    def _raise(*a, **kw):
        raise FileNotFoundError("ffprobe not installed")

    monkeypatch.setattr(subprocess, "run", _raise)

    f = tmp_path / "clip.mp3"
    f.write_bytes(b"not real audio")
    result = _audio_creation_time(f)
    assert result is not None  # falls back to filesystem mtime rather than crashing


def test_load_from_audio_dir_raises_on_empty_folder(tmp_path):
    with pytest.raises(ValueError):
        load_from_audio_dir(tmp_path)


def test_load_messages_dispatches_on_xlsx_vs_txt(tmp_path):
    # .txt should route to the chat-export loader, not the xlsx loader --
    # this will fail on load_from_chat_export's own validation (a .txt
    # with no parseable lines), not on dispatch, which is what we're
    # actually checking here.
    empty_txt = tmp_path / "chat.txt"
    empty_txt.write_text("")
    messages, media_only = load_messages(empty_txt)
    assert messages == []
    assert media_only == []


def test_real_audio_folder_end_to_end():
    """Full integration: transcribes real audio, in recording-time order."""
    pytest.importorskip("transformers")
    pytest.importorskip("torch")
    audio_dir = ROOT / "drive-download-20261113T223756Z-1-001"
    if not audio_dir.is_dir():
        pytest.skip("real hidden-set audio not present on this machine")

    messages, media_only = load_from_audio_dir(audio_dir, asr_model="openai/whisper-small")

    assert len(messages) == 10
    assert media_only == []
    # Ordered by real recording-time metadata, not filename sort.
    timestamps = [m["timestamp"] for m in messages]
    assert timestamps == sorted(timestamps)


def test_load_from_json_accepts_text_aliases_and_defaults_missing_ids(tmp_path):
    path = tmp_path / "msgs.json"
    path.write_text(json.dumps([
        {"id": 5, "sender": "Amina", "message": "Gave out 2 goats today."},
        {"text": "lol anyone see the match", "timestamp": "2026-02-03"},
    ]))
    messages, media_only = load_messages(path)
    assert media_only == []
    assert messages[0] == {"id": 5, "timestamp": None, "sender": "Amina", "text": "Gave out 2 goats today."}
    assert messages[1]["id"] == 1  # defaulted to its position, since 5 is already taken


def test_load_from_json_rejects_colliding_ids(tmp_path):
    path = tmp_path / "msgs.json"
    path.write_text(json.dumps([
        {"id": 1, "text": "first"},
        {"text": "second"},  # defaults to id 1 -- collides with the explicit id above
    ]))
    with pytest.raises(ValueError):
        load_messages(path)


def test_load_from_csv_reads_text_column(tmp_path):
    path = tmp_path / "msgs.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "sender", "text"])
        writer.writerow([1, "Brenda", "Conducted a training session for 14 mothers."])
        writer.writerow([2, "Grace", "haha good one"])
    messages, media_only = load_messages(path)
    assert media_only == []
    assert [m["text"] for m in messages] == [
        "Conducted a training session for 14 mothers.",
        "haha good one",
    ]
    assert all(m["text"] for m in messages)
