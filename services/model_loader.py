from functools import lru_cache
import config
from utils.logger import get_logger
import whisperx
from whisperx.diarize import DiarizationPipeline
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tarfile import open as open_tar
from urllib.request import urlopen

import numpy as np
import pandas as pd
import sherpa_onnx as so


logger = get_logger(__name__)


# Speech Recognition Model
@lru_cache(maxsize=1)
def load_transcription_model():

    try:

        logger.info("Loading transcription model...")

        model = whisperx.load_model(
            config.WHISPER_MODEL,
            device=config.DEVICE,
            compute_type=config.COMPUTE_TYPE,
            language=config.LANGUAGE
        )

        logger.info("Transcription model loaded successfully")

        return model

    except Exception:

        logger.exception("Failed to load transcription model")

        raise


# Word-Level Alignment Model
@lru_cache(maxsize=1)
def load_alignment_model():

    try:

        logger.info("Loading alignment model...")

        align_model, metadata = whisperx.load_align_model(
            language_code=config.LANGUAGE,
            device=config.DEVICE
        )

        logger.info("Alignment model loaded successfully")

        return align_model, metadata

    except Exception:

        logger.exception("Failed to load alignment model")

        raise


def _sherpa_model(filename, release_path, checksum, member=None):
    """Download once per computer user. Only model downloads use the network."""
    folder = Path.home() / ".cache" / "meeting_intelligence" / "sherpa"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    if path.is_file() and sha256(path.read_bytes()).hexdigest() == checksum:
        return str(path)

    logger.info("Downloading %s", filename)
    base = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    with urlopen(base + release_path, timeout=120) as response:
        data = response.read()
    if member:
        with open_tar(fileobj=BytesIO(data), mode="r:bz2") as archive:
            data = archive.extractfile(member).read()
    if sha256(data).hexdigest() != checksum:
        raise RuntimeError(f"Downloaded model failed verification: {filename}")
    path.write_bytes(data)
    return str(path)

# Speaker Diarization Model
@lru_cache(maxsize=1)
def load_diarization_model():

    try:
        logger.info("Loading diarization model...")

        # Download or retrieve cached models
        segmentation = _sherpa_model(
            "model.int8.onnx",
            "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
            "d582f4b4c6b48205de7e0643c57df0df5615a3c176189be3fc461e9d18827b5d",
            "sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx"
        )

        embedding = _sherpa_model(
            "nemo_en_titanet_small.onnx",
            "speaker-recongition-models/nemo_en_titanet_small.onnx",
            "ad4a1802485d8b34c722d2a9d04249662f2ece5d28a7a039063ca22f515a789e"
        )

        # Model configuration
        settings = so.OfflineSpeakerDiarizationConfig(
            segmentation=so.OfflineSpeakerSegmentationModelConfig(
                pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=segmentation
                )
            ),
            embedding=so.SpeakerEmbeddingExtractorConfig(
                model=embedding
            ),
            clustering=so.FastClusteringConfig(
                num_clusters=-1,
                threshold=0.7
            )
        )

        if not settings.validate():
            raise RuntimeError("Invalid diarization configuration")

        model = so.OfflineSpeakerDiarization(settings)

        # Convert output into WhisperX-compatible format
        def diarize(audio):

            segments = model.process(audio).sort_by_start_time()

            return pd.DataFrame(
                [
                    (s.start, s.end, f"SPEAKER_{s.speaker:02d}")
                    for s in segments
                ],
                columns=["start", "end", "speaker"]
            )

        logger.info("Diarization model loaded successfully")

        return diarize

    except Exception:
        logger.exception("Failed to load diarization model")
        raise

# Speaker Diarization Model
"""
@lru_cache(maxsize=1)
def load_diarization_model():

    try:

        logger.info("Loading diarization model...")

        if not config.HF_TOKEN:

            raise ValueError(
                "Hugging Face token is missing"
            )

        diarize_model = DiarizationPipeline(
            model_name=config.DIARIZATION_MODEL,
            token=config.HF_TOKEN,
            device=config.DEVICE
        )

        logger.info("Diarization model loaded successfully")

        return diarize_model

    except Exception:

        logger.error("Failed to load diarization model")

        raise"""