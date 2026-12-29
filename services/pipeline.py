"""Speech recognition, alignment, speaker assignment and transcript preparation."""

from threading import Lock
from time import perf_counter

import config  
import whisperx

from services.audio_processing import load_audio
from services.model_loader import (
    load_alignment_model,
    load_diarization_model,
    load_transcription_model,
)
from utils.logger import get_logger

logger = get_logger(__name__)
model_lock = Lock()


class NoSpeechError(ValueError):
    """The recording has no usable speech."""


def prepare_transcript(segments, turns):
    """Merge adjacent turns and flag uncertain speaker labels for review."""
    merged = []

    try:
        for segment in segments:
            text = segment["text"].strip()
            if not text:
                continue

            start = segment["start"]
            end = segment["end"]
            speaker = segment.get("speaker") or "UNKNOWN"

            overlapping_turns = turns[
                (turns["start"] < end) & (turns["end"] > start)
            ]
            speakers = set(overlapping_turns["speaker"])

            for word in segment.get("words", []):
                if word.get("speaker"):
                    speakers.add(word["speaker"])

            if len(speakers) > 1 or (speakers and speaker not in speakers):
                speaker = "REVIEW"

            if merged:
                previous = merged[-1]
                gap = start - previous["end"]
                duration = end - previous["start"]

                if (
                    speaker == previous["speaker"]
                    and speaker not in ("UNKNOWN", "REVIEW")
                    and 0 <= gap <= config.MAX_SPEAKER_GAP
                    and duration <= config.MAX_SEGMENT_DURATION
                ):
                    previous["text"] += " " + text
                    previous["end"] = end
                    continue

            merged.append({
                "start": start,
                "end": end,
                "speaker": speaker,
                "text": text,
            })

        lines = []
        for item in merged:
            lines.append(
                f"[{item['start']:.2f} - {item['end']:.2f}] "
                f"{item['speaker']}: {item['text']}"
            )

        return merged, "\n".join(lines)

    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        # Explain malformed model output without including transcript text.
        raise ValueError("Invalid transcript or speaker data.") from exc


def process_meeting(audio_path, report=print):
    """Report progress and re-raise errors so the caller can handle them."""
    timings = {}
    total_start = perf_counter()
    stage = "Audio Loading"

    try:
        logger.info("%s started", stage)
        report("Loading audio")
        start = perf_counter()
        data = load_audio(audio_path)
        audio = data["audio"]
        timings[stage] = round(perf_counter() - start, 2)
        logger.info("%s completed in %.2f seconds", stage, timings[stage])

        stage = "Waiting for the models"
        logger.info("Waiting for models")
        report("Waiting for models")
        with model_lock:
            stage = "Speech Recognition"
            logger.info("%s started", stage)
            report("Performing speech recognition")
            start = perf_counter()
            model = load_transcription_model()
            raw = model.transcribe(audio, batch_size=config.BATCH_SIZE)
            if not raw["segments"]:
                raise NoSpeechError("No speech detected in this recording.")
            timings[stage] = round(perf_counter() - start, 2)
            logger.info("%s completed in %.2f seconds", stage, timings[stage])

            stage = "Word Alignment"
            logger.info("%s started", stage)
            report("Performing word-level alignment")
            start = perf_counter()
            aligner, metadata = load_alignment_model()
            aligned = whisperx.align(
                raw["segments"], aligner, metadata, audio, config.DEVICE,
                return_char_alignments=False,
            )
            timings[stage] = round(perf_counter() - start, 2)
            logger.info("%s completed in %.2f seconds", stage, timings[stage])

            stage = "Speaker Diarization"
            logger.info("%s started", stage)
            report("Performing speaker diarization")
            start = perf_counter()
            diarizer = load_diarization_model()
            turns = diarizer(audio)
            speaker_count = int(turns["speaker"].nunique())
            timings[stage] = round(perf_counter() - start, 2)
            logger.info("%s completed in %.2f seconds", stage, timings[stage])

            stage = "Speaker Assignment"
            logger.info("%s started", stage)
            report("Assigning speakers")
            start = perf_counter()
            full = whisperx.assign_word_speakers(turns, aligned)
            full["language"] = raw.get("language", config.LANGUAGE)
            timings[stage] = round(perf_counter() - start, 2)
            logger.info("%s completed in %.2f seconds", stage, timings[stage])

        stage = "Transcript Processing"
        logger.info("%s started", stage)
        report("Preparing transcript")
        start = perf_counter()
        merged, compact = prepare_transcript(full["segments"], turns)
        if not compact:
            raise NoSpeechError("No usable speech segments were returned.")
        timings[stage] = round(perf_counter() - start, 2)
        logger.info("%s completed in %.2f seconds", stage, timings[stage])

        stage = "Preparing output"
        report(stage)
        result = {
            "full_transcript": full,
            "merged_segments": merged,
            "compact_transcript": compact,
            "speaker_count": speaker_count,
            "duration_seconds": float(data["duration_seconds"]),
            "sample_rate": int(data["sample_rate"]),
            "shape": str(audio.shape),
            "dtype": str(audio.dtype),
            "timings": timings,
        }
        logger.info("Meeting processing completed in %.2f seconds", perf_counter() - total_start)
        return result

    except NoSpeechError:
        logger.warning("%s: no usable speech detected", stage)
        raise

    except FileNotFoundError:
        logger.error("%s: a required file or executable could not be found", stage)
        raise

    except PermissionError:
        logger.error("%s: permission denied", stage)
        raise

    except Exception as exc:
        # Log the failure type, never the raw transcript or access token.
        cause = exc.__cause__ if exc.__cause__ is not None else exc
        logger.error("%s failed (%s)", stage, type(cause).__name__)
        raise
