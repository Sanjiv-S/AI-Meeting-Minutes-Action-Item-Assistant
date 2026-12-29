"""Handle temporary WAV and MP3 uploads without using client filenames on disk."""

from pathlib import Path
from uuid import uuid4

import config
from utils.logger import get_logger

logger = get_logger(__name__)


def delete_uploaded_file(file_path):
    """Only delete generated files directly inside the upload directory."""
    path = Path(file_path)
    if (path.parent.resolve() != config.UPLOAD_DIR.resolve()
            or len(path.stem) != 32
            or any(c not in "0123456789abcdef" for c in path.stem)
            or path.suffix not in {".wav", ".mp3"}):
        raise ValueError("Invalid temporary audio path.")

    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.error("Temporary file cleanup failed for meeting %s", path.stem)
        raise


def save_uploaded_file(uploaded_file):
    """Return the meeting ID, temporary path and file size in bytes."""
    if uploaded_file is None:
        raise ValueError("Select a recording first.")

    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in {".wav", ".mp3"} or suffix not in config.SUPPORTED_AUDIO_FORMATS:
        raise ValueError("Choose a WAV or MP3 recording.")
    if uploaded_file.size == 0:
        raise ValueError("The uploaded recording is empty.")

    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    meeting_id = uuid4().hex
    path = config.UPLOAD_DIR / f"{meeting_id}{suffix}"

    # Create exclusively. Never remove an existing file if creation fails.
    output = path.open("xb")
    try:
        with output:
            written = output.write(uploaded_file.getbuffer())
            if written != uploaded_file.size:
                raise OSError("Incomplete audio upload.")
    except Exception:
        delete_uploaded_file(path)
        raise

    logger.info("Saved temporary recording for meeting %s", meeting_id)
    return {"meeting_id": meeting_id, "file_path": path, "file_size": written}
