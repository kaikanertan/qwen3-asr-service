"""Cohere Transcribe 2 本地 Transformers 引擎适配。"""
import logging
import threading
from dataclasses import dataclass

import numpy as np

from app.config import COHERE_MODEL_LOCAL_MAP, COHERE_MODEL_REPO_MAP
from app.utils.language import normalize_language_hint
from app.utils.model_manager import ensure_model_hf

logger = logging.getLogger(__name__)


@dataclass
class CohereWord:
    text: str
    start_time: float
    end_time: float


@dataclass
class CohereTimeStamps:
    items: list[CohereWord]


@dataclass
class CohereTranscription:
    text: str
    time_stamps: CohereTimeStamps | None = None


def _load_transformers():
    """惰性加载可选依赖，Qwen-only 安装无需 Cohere ASR v2 支持。"""
    try:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    except (ImportError, ModuleNotFoundError) as exc:
        raise ImportError(
            "Cohere ASR 需要支持 Cohere ASR v2 的 Transformers；"
            "请执行 pip install -r requirements-cohere.txt"
        ) from exc
    return AutoProcessor, AutoModelForSpeechSeq2Seq


class CohereASREngine:
    """Cohere Transcribe 2 引擎；固定 verbatim，词级时间戳由模型原生生成。"""

    def __init__(
        self,
        model_size: str = "nano",
        device: str = "cuda:0",
        enable_align: bool = True,
        asr_batch_size: int = 32,
    ):
        if model_size not in COHERE_MODEL_REPO_MAP:
            raise ValueError(f"不支持的 Cohere 模型档位: {model_size}")
        if asr_batch_size <= 0:
            raise ValueError(f"asr_batch_size 必须为正整数，收到 {asr_batch_size}")
        self._model_size = model_size
        self._device = device
        self._enable_align = enable_align
        self._batch_size = asr_batch_size
        self._model = None
        self._processor = None
        self._dtype = None
        self._infer_lock = threading.Lock()

    def load(self) -> None:
        processor_cls, model_cls = _load_transformers()
        import torch

        local_dir = COHERE_MODEL_LOCAL_MAP[self._model_size]
        model_id = COHERE_MODEL_REPO_MAP[self._model_size]
        dtype = torch.float16 if self._device.startswith("cuda") else torch.float32
        try:
            ensure_model_hf(model_id, local_dir)
            processor = processor_cls.from_pretrained(local_dir)
            model = model_cls.from_pretrained(local_dir, dtype=dtype)
            model.to(self._device)
            model.eval()
        except Exception as exc:
            self._processor = None
            self._model = None
            self._dtype = None
            raise RuntimeError(
                "Cohere ASR 模型加载失败: "
                f"provider=cohere, model_size={self._model_size}, "
                f"model_id={model_id}, device={self._device}, dtype={dtype}: {exc}"
            ) from exc
        self._processor = processor
        self._model = model
        self._dtype = dtype
        logger.info(
            "Cohere ASR 模型已加载: size=%s, device=%s, dtype=%s, align=%s",
            self._model_size, self._device, dtype, self._enable_align,
        )

    def _require_loaded(self):
        if self._model is None or self._processor is None:
            raise RuntimeError("ASR 模型未加载，请先调用 load()")

    def _transcribe(self, audio, language: str | None):
        self._require_loaded()
        import torch

        language_result = normalize_language_hint(language, provider="cohere")
        normalized_language = language_result.effective_hint
        if language_result.fallback:
            logger.warning("Cohere 不支持语言提示 %r，已降级为自动语言检测", language)
        with self._infer_lock:
            inputs = self._processor.apply_transcription_request(
                audio, language=normalized_language, transcript_mode="verbatim")
            inputs = inputs.to(self._device, dtype=self._dtype)
            with torch.inference_mode():
                if self._enable_align:
                    outputs = self._model.generate(
                        **inputs, return_alignment_logits=True)
                    sequences = outputs.sequences
                else:
                    outputs = self._model.generate(**inputs)
                    sequences = outputs
            decode_kwargs = {
                "skip_special_tokens": True,
                "audio_chunk_index": inputs["audio_chunk_index"],
            }
            texts = self._processor.decode(sequences, **decode_kwargs)
            if isinstance(texts, str):
                texts = [texts]
            aligned = [None] * len(texts)
            if self._enable_align:
                aligned = self._processor.align_word_timestamps(
                    texts,
                    outputs.alignment_logits,
                    inputs["attention_mask"],
                    language=normalized_language,
                    audio_chunk_index=inputs["audio_chunk_index"],
                )
                if isinstance(aligned, dict):
                    aligned = [aligned]

        results = []
        for text, alignment in zip(texts, aligned):
            words = []
            for chunk in (alignment or {}).get("chunks", []):
                timestamp = chunk.get("timestamp")
                if not timestamp or timestamp[0] is None or timestamp[1] is None:
                    continue
                words.append(CohereWord(
                    text=chunk.get("text", ""),
                    start_time=float(timestamp[0]),
                    end_time=float(timestamp[1]),
                ))
            results.append(CohereTranscription(
                text=text,
                time_stamps=CohereTimeStamps(words) if self._enable_align else None,
            ))
        return results

    def transcribe(self, audio_path: str, language: str | None = None) -> list:
        return self._transcribe(audio_path, language)

    def batch_transcribe(
            self, audio_paths: list[str], language: str | None = None) -> list:
        self._require_loaded()
        if not audio_paths:
            return []
        return self._transcribe(audio_paths, language)

    def transcribe_array(
            self, audio: np.ndarray, sr: int = 16000, language: str | None = None) -> list:
        audio = np.asarray(audio)
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        if sr != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        return self._transcribe(audio, language)

    def unload(self) -> None:
        import torch

        self._model = None
        self._processor = None
        self._dtype = None
        if self._device.startswith("cuda"):
            torch.cuda.empty_cache()
        logger.info("Cohere ASR 模型已卸载")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def align_enabled(self) -> bool:
        return self._enable_align

    @property
    def batch_size(self) -> int:
        return self._batch_size
