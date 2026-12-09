"""Speech-to-text transcription using local Whisper (faster-whisper) or Gemini audio."""

import logging
import mimetypes
from pathlib import Path
import tempfile
import threading

from core.exceptions import InvoiceGuardError

logger = logging.getLogger(__name__)

_WHISPER_LOCK = threading.Lock()
_WHISPER_CACHE: dict[str, object] = {}


def _get_whisper_model(model_name: str):
    with _WHISPER_LOCK:
        cached = _WHISPER_CACHE.get(model_name)
        if cached is not None:
            return cached
        try:
            from faster_whisper import WhisperModel

            logger.info("Loading local Whisper model '%s' (CPU int8)...", model_name)
            model = WhisperModel(model_name, device="cpu", compute_type="int8")
            _WHISPER_CACHE[model_name] = model
            return model
        except Exception as exc:
            raise InvoiceGuardError(
                f"Could not initialize Whisper voice model '{model_name}': {exc}"
            ) from exc


def _transcribe_with_gemini(audio_bytes: bytes, file_name: str, gemini_client) -> str:
    from google.genai import types

    sdk_client = gemini_client._get_sdk_client()
    mime_type, _ = mimetypes.guess_type(file_name)
    if not mime_type or not mime_type.startswith("audio/"):
        mime_type = "audio/webm"

    response = sdk_client.models.generate_content(
        model=gemini_client.model_name,
        contents=[
            types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
            "Transcribe this spoken audio accurately into plain text. Return only the transcribed text with no extra words.",
        ],
    )
    return (getattr(response, "text", None) or "").strip()


def transcribe_audio_bytes(
    audio_bytes: bytes,
    *,
    file_name: str = "voice.webm",
    model_name: str = "base",
    voice_provider: str = "local",
    gemini_client=None,
) -> str:
    """Transcribe recorded or uploaded audio bytes into plain text."""
    if not audio_bytes:
        raise InvoiceGuardError("No audio was recorded. Please speak into your microphone and try again.")

    if voice_provider.lower() == "gemini" and gemini_client is not None and gemini_client.is_configured():
        try:
            return _transcribe_with_gemini(audio_bytes, file_name, gemini_client)
        except Exception as exc:
            logger.warning("Gemini voice transcription failed: %s", exc)
            raise InvoiceGuardError(
                "Could not transcribe the voice recording. Please try speaking again or type your question."
            ) from exc

    suffix = Path(file_name).suffix.lower() or ".webm"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = Path(tmp.name)

        model = _get_whisper_model(model_name)
        segments, _info = model.transcribe(str(tmp_path), vad_filter=True)
        text = " ".join(seg.text.strip() for seg in segments if seg.text and seg.text.strip()).strip()
        return text
    except InvoiceGuardError as exc:
        if gemini_client is not None and gemini_client.is_configured():
            try:
                return _transcribe_with_gemini(audio_bytes, file_name, gemini_client)
            except Exception:
                pass
        raise exc
    except Exception as exc:
        logger.warning("Whisper transcription failed: %s", exc)
        if gemini_client is not None and gemini_client.is_configured():
            try:
                return _transcribe_with_gemini(audio_bytes, file_name, gemini_client)
            except Exception:
                pass
        raise InvoiceGuardError(
            "Could not transcribe the voice recording. Please try speaking again or type your question."
        ) from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
