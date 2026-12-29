import os
import torch

from pathlib import Path
from dotenv import load_dotenv

BASE_DIR=Path(__file__).resolve().parent

load_dotenv(BASE_DIR /".env")

# FFmpeg configuration
FFMPEG_DIR = os.getenv("FFMPEG_DIR")

if FFMPEG_DIR:

    os.environ["PATH"] = (
        FFMPEG_DIR + os.pathsep + os.environ.get("PATH", "")
    )

DATA_DIR= BASE_DIR/"data"
UPLOAD_DIR= DATA_DIR/"uploads"
TRANSCRIPT_DIR= DATA_DIR/"transcripts"
PROCESSED_TRANSCRIPT_DIR= DATA_DIR/"processed_transcripts"
LOG_DIR= BASE_DIR/"logs"

HF_TOKEN=os.getenv("HF_TOKEN")

WHISPER_MODEL=os.getenv("WHISPER_MODEL","base")

DIARIZATION_MODEL=os.getenv(
    "DIARIZATION_MODEL",
    "pyannote/speaker-diarization-community-1"
    )

LANGUAGE = os.getenv("LANGUAGE", "en")

if torch.cuda.is_available():

    DEVICE = "cuda"
    COMPUTE_TYPE = "float16"
    BATCH_SIZE = 8

else:

    DEVICE = "cpu"
    COMPUTE_TYPE = "int8"
    BATCH_SIZE = 1

# Audio processing configuration

SUPPORTED_AUDIO_FORMATS = {".wav", ".mp3"}
SAMPLE_RATE = 16000

# Transcript processing configuration
MAX_SPEAKER_GAP = 2.0
MAX_SEGMENT_DURATION = 30.0

def create_directories():

    directories = [
        UPLOAD_DIR,
        TRANSCRIPT_DIR,
        PROCESSED_TRANSCRIPT_DIR,
        LOG_DIR
    ]

    for directory in directories:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )