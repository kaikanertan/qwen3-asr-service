"""Real Cohere tier load/transcribe/timestamp/unload smoke (no mock).

Run from asr-service/ with PYTHONPATH=. after installing requirements-cohere.txt.
The model and output paths are caller-provided so downloaded artifacts can stay
outside the repository. Both single and two-item batched verbatim transcription
are exercised with native word timestamps.
"""
import argparse
import importlib.metadata
import json
import resource
import time

import soundfile as sf
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--model-size", choices=("nano", "2b"), default="nano")
parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
parser.add_argument("--model-dir", required=True)
parser.add_argument("--audio", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()

import app.engines.cohere_asr_engine as engine_module
from app.engines.cohere_asr_engine import CohereASREngine
from app.utils.result_parser import extract_text, extract_words


def _validated_text_and_words(results, duration):
    text = extract_text(results)
    words = extract_words(results, 0.0) or []
    assert text.strip(), "empty transcript"
    assert words, "no native word timestamps"
    assert all(word["start"] >= 0 for word in words), words
    assert all(word["end"] >= word["start"] for word in words), words
    assert all(
        words[index]["start"] >= words[index - 1]["start"]
        for index in range(1, len(words))
    ), words
    assert max(word["end"] for word in words) <= duration + 0.2, (duration, words[-1])
    return text, words


engine_module.COHERE_MODEL_LOCAL_MAP = dict(
    engine_module.COHERE_MODEL_LOCAL_MAP, **{args.model_size: args.model_dir})
device = "cuda:0" if args.device == "cuda" else "cpu"
engine = CohereASREngine(
    model_size=args.model_size, device=device, enable_align=True, asr_batch_size=2)
duration = sf.info(args.audio).duration
rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
if device.startswith("cuda"):
    torch.cuda.reset_peak_memory_stats()
load_started = time.perf_counter()
engine.load()
load_seconds = time.perf_counter() - load_started
dtype = str(engine._dtype)
load_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
if device.startswith("cuda"):
    torch.cuda.synchronize()
    load_allocated = torch.cuda.memory_allocated()
    load_reserved = torch.cuda.memory_reserved()
else:
    load_allocated = load_reserved = 0

inference_started = time.perf_counter()
results = engine.transcribe(args.audio, language="en-US")
if device.startswith("cuda"):
    torch.cuda.synchronize()
inference_seconds = time.perf_counter() - inference_started
text, words = _validated_text_and_words(results, duration)

batch_started = time.perf_counter()
batch_results = engine.batch_transcribe([args.audio, args.audio], language="en-US")
if device.startswith("cuda"):
    torch.cuda.synchronize()
batch_seconds = time.perf_counter() - batch_started
assert len(batch_results) == 2, batch_results
batch = [_validated_text_and_words([item], duration) for item in batch_results]
batch_texts = [item[0] for item in batch]
batch_word_counts = [len(item[1]) for item in batch]
batch_last_words = [item[1][-1] for item in batch]
if device.startswith("cuda"):
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
else:
    peak_allocated = peak_reserved = 0
rss_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

engine.unload()
assert not engine.is_loaded
if device.startswith("cuda"):
    allocated_after_unload = torch.cuda.memory_allocated()
else:
    allocated_after_unload = 0

report = {
    "asr_provider": "cohere",
    "model_size": args.model_size,
    "model_id": engine_module.COHERE_MODEL_REPO_MAP[args.model_size],
    "model_dir": args.model_dir,
    "transformers_version": __import__("transformers").__version__,
    "transformers_direct_url": importlib.metadata.distribution(
        "transformers").read_text("direct_url.json"),
    "torch_version": torch.__version__,
    "device": device,
    "device_name": torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU",
    "dtype": dtype,
    "audio": args.audio,
    "audio_duration_seconds": duration,
    "load_seconds": load_seconds,
    "inference_seconds": inference_seconds,
    "batch_seconds": batch_seconds,
    "text": text,
    "word_count": len(words),
    "first_words": words[:8],
    "last_word": words[-1],
    "batch_texts": batch_texts,
    "batch_word_counts": batch_word_counts,
    "batch_last_words": batch_last_words,
    "rss_mib_before": rss_before / 1024,
    "rss_mib_after_load": load_rss / 1024,
    "rss_mib_peak": rss_peak / 1024,
    "cuda_mib_allocated_after_load": load_allocated / 1024**2,
    "cuda_mib_reserved_after_load": load_reserved / 1024**2,
    "cuda_mib_peak_allocated": peak_allocated / 1024**2,
    "cuda_mib_peak_reserved": peak_reserved / 1024**2,
    "cuda_mib_allocated_after_unload": allocated_after_unload / 1024**2,
    "unloaded": not engine.is_loaded,
}
with open(args.output, "w", encoding="utf-8") as handle:
    json.dump(report, handle, ensure_ascii=False, indent=2)
print(json.dumps(report, ensure_ascii=False, indent=2))
