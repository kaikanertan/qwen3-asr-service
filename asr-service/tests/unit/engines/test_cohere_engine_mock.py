from unittest.mock import MagicMock

import pytest
import torch

from app.config import COHERE_MODEL_LOCAL_MAP, COHERE_MODEL_REPO_MAP
from app.engines.cohere_asr_engine import CohereASREngine


@pytest.mark.parametrize("model_size", ["nano", "2b"])
def test_load_uses_official_hf_weights_and_float32_on_cpu(mocker, model_size):
    download = mocker.patch("app.engines.cohere_asr_engine.ensure_model_hf")
    processor = MagicMock()
    model = MagicMock()
    processor_cls = MagicMock()
    model_cls = MagicMock()
    processor_cls.from_pretrained.return_value = processor
    model_cls.from_pretrained.return_value = model
    mocker.patch(
        "app.engines.cohere_asr_engine._load_transformers",
        return_value=(processor_cls, model_cls),
    )

    engine = CohereASREngine(model_size=model_size, device="cpu")
    engine.load()

    local_dir = COHERE_MODEL_LOCAL_MAP[model_size]
    download.assert_called_once_with(COHERE_MODEL_REPO_MAP[model_size], local_dir)
    processor_cls.from_pretrained.assert_called_once_with(local_dir)
    model_cls.from_pretrained.assert_called_once_with(local_dir, dtype=torch.float32)
    model.to.assert_called_once_with("cpu")
    model.eval.assert_called_once_with()
    assert engine.is_loaded is True
    assert engine.align_enabled is True


def test_load_cuda_uses_float16_for_turing_class_gpus(mocker):
    mocker.patch("app.engines.cohere_asr_engine.ensure_model_hf")
    processor_cls = MagicMock()
    model_cls = MagicMock()
    mocker.patch(
        "app.engines.cohere_asr_engine._load_transformers",
        return_value=(processor_cls, model_cls),
    )

    CohereASREngine(model_size="nano", device="cuda:0").load()

    assert model_cls.from_pretrained.call_args.kwargs["dtype"] == torch.float16


def test_load_2b_device_failure_reports_selected_model_without_fallback(mocker):
    download = mocker.patch("app.engines.cohere_asr_engine.ensure_model_hf")
    processor_cls = MagicMock()
    model_cls = MagicMock()
    model = MagicMock()
    model.to.side_effect = RuntimeError("CUDA unavailable")
    model_cls.from_pretrained.return_value = model
    mocker.patch(
        "app.engines.cohere_asr_engine._load_transformers",
        return_value=(processor_cls, model_cls),
    )
    engine = CohereASREngine(model_size="2b", device="cuda:0")

    with pytest.raises(RuntimeError) as exc_info:
        engine.load()

    message = str(exc_info.value)
    assert "provider=cohere" in message
    assert "model_size=2b" in message
    assert "model_id=CohereLabs/cohere-transcribe-2.0" in message
    assert "device=cuda:0" in message
    assert "dtype=torch.float16" in message
    assert "CUDA unavailable" in message
    assert engine.is_loaded is False
    download.assert_called_once_with(
        COHERE_MODEL_REPO_MAP["2b"], COHERE_MODEL_LOCAL_MAP["2b"])


def test_missing_optional_transformers_explains_install_without_downloading(mocker):
    download = mocker.patch("app.engines.cohere_asr_engine.ensure_model_hf")
    mocker.patch.dict("sys.modules", {"transformers": None})

    import pytest
    with pytest.raises(ImportError, match="requirements-cohere.txt"):
        CohereASREngine(model_size="nano", device="cpu").load()
    download.assert_not_called()


def test_unsupported_tier_fails_before_download(mocker):
    download = mocker.patch("app.engines.cohere_asr_engine.ensure_model_hf")

    with pytest.raises(ValueError, match="不支持的 Cohere 模型档位: 4b"):
        CohereASREngine(model_size="4b", device="cpu")
    download.assert_not_called()


def test_transcribe_requires_loaded_engine():
    import pytest
    with pytest.raises(RuntimeError, match="模型未加载"):
        CohereASREngine().transcribe("speech.wav")


class FakeInputs(dict):
    def __init__(self):
        super().__init__(
            input_features=MagicMock(name="input_features"),
            attention_mask=MagicMock(name="attention_mask"),
            audio_chunk_index=MagicMock(name="audio_chunk_index"),
        )
        self.to_calls = []

    def to(self, device, dtype):
        self.to_calls.append((device, dtype))
        return self


def _loaded_engine(mocker, *, device="cpu", enable_align=True):
    mocker.patch("app.engines.cohere_asr_engine.ensure_model_hf")
    processor = MagicMock()
    model = MagicMock()
    processor_cls = MagicMock()
    model_cls = MagicMock()
    processor_cls.from_pretrained.return_value = processor
    model_cls.from_pretrained.return_value = model
    mocker.patch(
        "app.engines.cohere_asr_engine._load_transformers",
        return_value=(processor_cls, model_cls),
    )
    engine = CohereASREngine(
        model_size="nano", device=device, enable_align=enable_align)
    engine.load()
    return engine, processor, model


def test_transcribe_normalizes_verbatim_text_and_native_words(mocker):
    from types import SimpleNamespace
    from app.utils.result_parser import extract_text, extract_words

    engine, processor, model = _loaded_engine(mocker)
    inputs = FakeInputs()
    processor.apply_transcription_request.return_value = inputs
    outputs = SimpleNamespace(
        sequences=MagicMock(name="sequences"),
        alignment_logits=MagicMock(name="alignment_logits"),
    )
    model.generate.return_value = outputs
    processor.decode.return_value = ["hello world"]
    processor.align_word_timestamps.return_value = [{"chunks": [
        {"text": "hello", "timestamp": (0.10, 0.40)},
        {"text": "world", "timestamp": (0.45, 0.90)},
    ]}]

    result = engine.transcribe("speech.wav", language="en-US")

    processor.apply_transcription_request.assert_called_once_with(
        "speech.wav", language="en", transcript_mode="verbatim")
    assert inputs.to_calls == [("cpu", torch.float32)]
    model.generate.assert_called_once_with(
        **inputs, return_alignment_logits=True)
    processor.decode.assert_called_once_with(
        outputs.sequences, skip_special_tokens=True,
        audio_chunk_index=inputs["audio_chunk_index"])
    processor.align_word_timestamps.assert_called_once_with(
        ["hello world"], outputs.alignment_logits, inputs["attention_mask"],
        language="en", audio_chunk_index=inputs["audio_chunk_index"])
    assert extract_text(result) == "hello world"
    assert extract_words(result, 2.0) == [
        {"text": "hello", "start": 2.1, "end": 2.4},
        {"text": "world", "start": 2.45, "end": 2.9},
    ]


def test_batch_transcribe_preserves_input_order(mocker):
    from types import SimpleNamespace

    engine, processor, model = _loaded_engine(mocker)
    processor.apply_transcription_request.return_value = FakeInputs()
    model.generate.return_value = SimpleNamespace(
        sequences=MagicMock(), alignment_logits=MagicMock())
    processor.decode.return_value = ["first", "second"]
    processor.align_word_timestamps.return_value = [
        {"chunks": [{"text": "first", "timestamp": (0.0, 0.4)}]},
        {"chunks": [{"text": "second", "timestamp": (0.1, 0.6)}]},
    ]

    results = engine.batch_transcribe(["a.wav", "b.wav"], language=None)

    processor.apply_transcription_request.assert_called_once_with(
        ["a.wav", "b.wav"], language=None, transcript_mode="verbatim")
    assert [item.text for item in results] == ["first", "second"]
    assert results[1].time_stamps.items[0].text == "second"


def test_empty_batch_does_not_run_inference(mocker):
    engine, processor, model = _loaded_engine(mocker)
    assert engine.batch_transcribe([]) == []
    processor.apply_transcription_request.assert_not_called()
    model.generate.assert_not_called()


def test_transcribe_array_uses_16khz_memory_audio(mocker):
    import numpy as np
    from types import SimpleNamespace

    engine, processor, model = _loaded_engine(mocker)
    processor.apply_transcription_request.return_value = FakeInputs()
    model.generate.return_value = SimpleNamespace(
        sequences=MagicMock(), alignment_logits=MagicMock())
    processor.decode.return_value = ["你好"]
    processor.align_word_timestamps.return_value = [
        {"chunks": [{"text": "你好", "timestamp": (0.0, 0.5)}]}]
    audio = np.zeros(16000, dtype=np.float32)

    result = engine.transcribe_array(audio, sr=16000, language="zh-CN")

    passed_audio = processor.apply_transcription_request.call_args.args[0]
    assert passed_audio is audio
    assert processor.apply_transcription_request.call_args.kwargs == {
        "language": "zh", "transcript_mode": "verbatim"}
    assert result[0].text == "你好"


def test_transcribe_array_converts_int16_samples_to_float32(mocker):
    import numpy as np

    engine, processor, model = _loaded_engine(mocker, enable_align=False)
    processor.apply_transcription_request.return_value = FakeInputs()
    model.generate.return_value = MagicMock(name="sequences")
    processor.decode.return_value = ["pcm"]
    audio = np.array([0, 16384, -32768], dtype=np.int16)

    engine.transcribe_array(audio, sr=16000, language="en")

    converted = processor.apply_transcription_request.call_args.args[0]
    assert converted.dtype == np.float32
    assert converted.tolist() == [0.0, 0.5, -1.0]


def test_transcribe_array_resamples_non_16khz_audio(mocker):
    import numpy as np
    from types import SimpleNamespace

    engine, processor, model = _loaded_engine(mocker, enable_align=False)
    processor.apply_transcription_request.return_value = FakeInputs()
    model.generate.return_value = MagicMock(name="sequences")
    processor.decode.return_value = ["resampled"]
    expected = np.zeros(160, dtype=np.float32)
    resample = mocker.patch("librosa.resample", return_value=expected)
    audio = np.zeros(80, dtype=np.float32)

    result = engine.transcribe_array(audio, sr=8000, language="en")

    resample.assert_called_once()
    assert resample.call_args.kwargs == {"orig_sr": 8000, "target_sr": 16000}
    assert processor.apply_transcription_request.call_args.args[0] is expected
    assert result[0].text == "resampled"
    assert result[0].time_stamps is None
    processor.align_word_timestamps.assert_not_called()


def test_transcribe_inference_failure_propagates_without_unloading_engine(mocker):
    engine, processor, model = _loaded_engine(mocker)
    processor.apply_transcription_request.return_value = FakeInputs()
    model.generate.side_effect = RuntimeError("inference boom")

    with pytest.raises(RuntimeError, match="inference boom"):
        engine.transcribe("speech.wav", language="en")

    processor.apply_transcription_request.assert_called_once_with(
        "speech.wav", language="en", transcript_mode="verbatim")
    model.generate.assert_called_once()
    assert engine.is_loaded is True


def test_unload_releases_loaded_engine(mocker):
    engine, _, _ = _loaded_engine(mocker)
    engine.unload()
    assert engine.is_loaded is False
    import pytest
    with pytest.raises(RuntimeError, match="模型未加载"):
        engine.transcribe("speech.wav")