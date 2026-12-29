from pathlib import Path

import config
import whisperx

from utils.logger import get_logger

logger = get_logger(__name__)


# Validate audio file
def validate_audio(audio_path):

    audio_path = Path(audio_path)

    if not audio_path.is_file():

        raise FileNotFoundError(
            "Audio file does not exist"
        )

    if audio_path.suffix.lower() not in config.SUPPORTED_AUDIO_FORMATS:

        raise ValueError(
            f"Unsupported audio format: {audio_path.suffix}"
        )

    if audio_path.stat().st_size == 0:

        raise ValueError(
            "Audio file is empty"
        )

    logger.info("Audio file validation successful")

    return audio_path


# Load and preprocess audio
def load_audio(audio_path):

    try:

        audio_path = validate_audio(audio_path)

        logger.info("Loading meeting audio...")

        audio = whisperx.load_audio(
            str(audio_path)
        )

        if audio.size == 0:

            raise ValueError(
                "No audio samples were decoded"
            )

        duration_seconds = len(audio) / config.SAMPLE_RATE

        logger.info(
            "Audio loaded successfully. Duration: %.2f seconds",
            duration_seconds
        )

        return {
            "audio": audio,
            "duration_seconds": duration_seconds,
            "sample_rate": config.SAMPLE_RATE
        }

    except Exception:

        logger.exception("Audio processing failed")

        raise