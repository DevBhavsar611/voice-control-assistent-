import os
from pathlib import Path
from typing import Optional

import sounddevice as sd
import soundfile as sf
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from groq import Groq

load_dotenv()

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def list_input_devices() -> list[dict]:
    devices = sd.query_devices()
    inputs = []
    for idx, dev in enumerate(devices):
        if dev.get("max_input_channels", 0) > 0:
            inputs.append(
                {
                    "index": idx,
                    "name": dev.get("name", f"Input {idx}"),
                    "default_samplerate": int(dev.get("default_samplerate", 16000) or 16000),
                }
            )
    return inputs


def _pick_input_device(input_device: Optional[int] = None) -> Optional[int]:
    if input_device is not None:
        return input_device

    configured = os.getenv("STT_INPUT_DEVICE", "").strip()
    devices = sd.query_devices()

    if configured:
        if configured.isdigit():
            return int(configured)
        for idx, dev in enumerate(devices):
            if dev.get("max_input_channels", 0) > 0 and configured.lower() in dev.get("name", "").lower():
                return idx

    default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
    if isinstance(default_in, int) and default_in >= 0:
        if devices[default_in].get("max_input_channels", 0) > 0:
            return default_in

    preferred = [
        idx
        for idx, dev in enumerate(devices)
        if dev.get("max_input_channels", 0) > 0
        and any(token in dev.get("name", "").lower() for token in ["mic", "microphone", "array"])
    ]
    if preferred:
        return preferred[0]

    for idx, dev in enumerate(devices):
        if dev.get("max_input_channels", 0) > 0:
            return idx
    return None


def _transcribe_local(audio_path: Path, model_size: str = "base") -> str:
    model = WhisperModel(model_size, device="auto", compute_type="int8")
    segments, _ = model.transcribe(str(audio_path), vad_filter=True)
    text = " ".join(segment.text.strip() for segment in segments).strip()
    if not text:
        raise ValueError("Unable to transcribe audio locally.")
    return text


def _transcribe_groq(audio_path: Path) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set for fallback transcription.")

    client = Groq(api_key=api_key)
    with open(audio_path, "rb") as audio_file:
        response = client.audio.transcriptions.create(
            model="whisper-large-v3",
            file=(audio_path.name, audio_file.read()),
            response_format="json",
        )

    text = getattr(response, "text", "")
    if not text and isinstance(response, dict):
        text = response.get("text", "")
    if not text:
        raise ValueError("Fallback API transcription returned empty text.")
    return text.strip()


def _pick_sample_rate(device: int, requested: Optional[int]) -> int:
    if requested:
        return requested

    try:
        default_rate = int(sd.query_devices(device).get("default_samplerate", 16000) or 16000)
    except Exception:
        default_rate = 16000
    return default_rate


def record_microphone(
    duration: int = 6,
    sample_rate: Optional[int] = None,
    input_device: Optional[int] = None,
) -> Path:
    device = _pick_input_device(input_device=input_device)
    if device is None:
        raise RuntimeError("No input microphone device was detected.")

    chosen_rate = _pick_sample_rate(device=device, requested=sample_rate)
    frames = int(duration * chosen_rate)
    try:
        sd.check_input_settings(device=device, channels=1, samplerate=chosen_rate)
        recording = sd.rec(frames, samplerate=chosen_rate, channels=1, dtype="float32", device=device)
        sd.wait()
    except Exception as error:
        raise RuntimeError(
            "Microphone recording failed. Set STT_INPUT_DEVICE in .env to a valid device index/name. "
            f"Details: {error}"
        ) from error

    audio_path = OUTPUT_DIR / "_microphone_input.wav"
    sf.write(str(audio_path), recording, chosen_rate)
    return audio_path


def transcribe_audio_file(
    audio_path: Path,
    model_size: str = "base",
    allow_fallback: bool = True,
) -> str:
    try:
        return _transcribe_local(audio_path=audio_path, model_size=model_size)
    except Exception as local_error:
        if not allow_fallback:
            raise RuntimeError(f"Local transcription failed: {local_error}") from local_error

    try:
        return _transcribe_groq(audio_path=audio_path)
    except Exception as fallback_error:
        raise RuntimeError(
            "Transcription failed on both local and fallback backends. "
            f"Fallback error: {fallback_error}"
        ) from fallback_error


def transcribe_microphone(
    duration: int = 6,
    sample_rate: Optional[int] = None,
    model_size: str = "base",
    allow_fallback: bool = True,
    input_device: Optional[int] = None,
) -> str:
    audio_path = record_microphone(duration=duration, sample_rate=sample_rate, input_device=input_device)
    return transcribe_audio_file(
        audio_path=audio_path,
        model_size=model_size,
        allow_fallback=allow_fallback,
    )
