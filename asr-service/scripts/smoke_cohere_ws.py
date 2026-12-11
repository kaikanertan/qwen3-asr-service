"""Real Cohere tier native WebSocket smoke with real speech (no model mocks).

Run from asr-service/ with PYTHONPATH=. in the Cohere environment. Model and
report paths are caller-provided so all generated artifacts stay outside the repo.
"""
import argparse
import importlib.metadata
import json
import resource
import time

import numpy as np
import soundfile as sf
import torch
from fastapi.testclient import TestClient

parser = argparse.ArgumentParser()
parser.add_argument("--model-size", choices=("nano", "2b"), default="nano")
parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
parser.add_argument("--model-dir", required=True)
parser.add_argument("--vad-dir", required=True)
parser.add_argument("--audio", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()

import app.main as main
import app.engines.cohere_asr_engine as cohere_module
import app.engines.vad_engine as vad_module

FRAME_MS = 200


def _created(websocket):
    message = websocket.receive_json()
    assert message["type"] == "session.created", message
    assert message["mode"] == "standard", message
    assert message["backend"] == "vad-offline", message
    capabilities = message["capabilities"]
    assert capabilities["partial_results"] is False, message
    assert capabilities["languages_auto"] is True, message
    assert capabilities["word_timestamps"] is True, message
    return message


def _send_audio(websocket, pcm):
    frame_bytes = 16000 * 2 * FRAME_MS // 1000
    frames = 0
    for offset in range(0, len(pcm), frame_bytes):
        websocket.send_bytes(pcm[offset:offset + frame_bytes])
        frames += 1
    return frames


def _stop_and_close(websocket, messages):
    websocket.send_json({"type": "stop"})
    while True:
        message = websocket.receive_json()
        messages.append(message)
        if message["type"] == "session.closed":
            return message
        assert message["type"] != "error" or not message["fatal"], message


def _validate_finals(messages):
    assert all(message["type"] != "partial" for message in messages), messages
    finals = [message for message in messages if message["type"] == "final"]
    assert finals, messages
    assert [message["seg_id"] for message in finals] == list(range(len(finals))), finals
    previous_word_start = -1.0
    for final in finals:
        assert final["text"].strip(), final
        assert 0 <= final["start"] < final["end"], final
        words = final.get("words")
        assert words, final
        for word in words:
            assert word["text"], word
            assert 0 <= word["start"] <= word["end"], word
            assert word["start"] >= previous_word_start, word
            assert word["start"] >= final["start"] / 1000 - 0.2, (final, word)
            assert word["end"] <= final["end"] / 1000 + 0.2, (final, word)
            previous_word_start = word["start"]
    return finals


def _full_session(client, pcm):
    messages = []
    with client.websocket_connect("/v2/asr/stream") as websocket:
        created = _created(websocket)
        websocket.send_json({
            "type": "start", "audio_fs": 16000, "language": "ru",
            "with_words": True, "max_end_silence_ms": 200,
        })
        warning = websocket.receive_json()
        messages.append(warning)
        assert warning["type"] == "error", warning
        assert warning["code"] == "params_ignored", warning
        assert warning["fatal"] is False, warning
        assert "language" in warning["message"], warning

        frames = _send_audio(websocket, pcm)
        first_final = websocket.receive_json()
        messages.append(first_final)
        assert first_final["type"] == "final", first_final
        close = _stop_and_close(websocket, messages)
    finals = _validate_finals(messages)
    return {
        "created": created,
        "warning": warning,
        "frames": frames,
        "first_final_before_stop": True,
        "finals": finals,
        "close": close,
        "messages": messages,
    }


def _short_session(client, audio):
    # FLEURS speech starts near 0.99s. This excerpt contains about 2.3s of
    # speech, followed by 1s of silence solely to let VAD observe the endpoint.
    excerpt = audio[int(0.8 * 16000):int(4.2 * 16000)]
    excerpt = np.concatenate((excerpt, np.zeros(16000, dtype=np.float32)))
    pcm = (np.clip(excerpt, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    messages = []
    with client.websocket_connect("/v2/asr/stream") as websocket:
        created = _created(websocket)
        websocket.send_json({
            "type": "start", "audio_fs": 16000, "language": "en-US",
            "with_words": True, "max_end_silence_ms": 200,
        })
        frames = _send_audio(websocket, pcm)
        first_final = websocket.receive_json()
        messages.append(first_final)
        assert first_final["type"] == "final", first_final
        close = _stop_and_close(websocket, messages)
    finals = _validate_finals(messages)
    utterance_durations_ms = [final["end"] - final["start"] for final in finals]
    assert all(duration < 4000 for duration in utterance_durations_ms), finals
    return {
        "created": created,
        "frames": frames,
        "final_before_stop": True,
        "utterance_durations_ms": utterance_durations_ms,
        "finals": finals,
        "close": close,
        "messages": messages,
    }


cohere_module.COHERE_MODEL_LOCAL_MAP = dict(
    cohere_module.COHERE_MODEL_LOCAL_MAP, **{args.model_size: args.model_dir})
vad_module.MODEL_LOCAL_MAP = dict(vad_module.MODEL_LOCAL_MAP, vad=args.vad_dir)
audio, sample_rate = sf.read(args.audio, dtype="float32")
if audio.ndim > 1:
    audio = audio.mean(axis=1)
assert sample_rate == 16000, sample_rate
assert audio.size > 16000 * 5, "real speech fixture is unexpectedly short"
pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()

cli_args = main.parse_args([
    "--no-config", "--asr-provider", "cohere", "--model-size", args.model_size,
    "--device", args.device, "--enable-align", "--no-punc", "--enable-stream",
])
started = time.perf_counter()
app = main.create_app(cli_args)
with TestClient(app) as client:
    health_response = client.get("/v2/health")
    health_response.raise_for_status()
    health = health_response.json()
    assert health["asr_provider"] == "cohere", health
    assert health["model_size"] == args.model_size, health
    assert health["align_enabled"] is True, health
    full = _full_session(client, pcm)
    short = _short_session(client, audio)

report = {
    "transport": "FastAPI TestClient ASGI WebSocket (native /v2/asr/stream route)",
    "asr_provider": "cohere",
    "model_size": args.model_size,
    "model_id": cohere_module.COHERE_MODEL_REPO_MAP[args.model_size],
    "model_dir": args.model_dir,
    "vad_dir": args.vad_dir,
    "transformers_version": __import__("transformers").__version__,
    "transformers_direct_url": importlib.metadata.distribution(
        "transformers").read_text("direct_url.json"),
    "torch_version": torch.__version__,
    "device": args.device,
    "device_name": torch.cuda.get_device_name(0) if args.device == "cuda" else "CPU",
    "audio": args.audio,
    "audio_duration_seconds": audio.size / sample_rate,
    "frame_ms": FRAME_MS,
    "elapsed_seconds_including_startup": time.perf_counter() - started,
    "rss_mib_peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    "health": {
        key: health[key]
        for key in ("asr_provider", "model_size", "asr_backend", "align_enabled")
    },
    "full_session": full,
    "short_session": short,
}
with open(args.output, "w", encoding="utf-8") as handle:
    json.dump(report, handle, ensure_ascii=False, indent=2)
print(json.dumps(report, ensure_ascii=False, indent=2))
