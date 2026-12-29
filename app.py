"""From the project root, run python -m streamlit run app.py."""

import json
from pathlib import Path
from time import perf_counter

import streamlit as st

from services.mom_email import generate_mom_email
from utils.filehandler import delete_uploaded_file, save_uploaded_file
from utils.logger import get_logger

logger = get_logger(__name__)


def clear_result():
    st.session_state.pop("meeting_result", None)
    st.session_state.pop("mom_email", None)


def process_upload(upload):
    
    from services.pipeline import NoSpeechError, process_meeting

    status = st.empty()
    current_stage = "Saving the upload"
    info = None

    def report(message):
        nonlocal current_stage
        current_stage = message
        status.info(message + "…")

    try:
        start = perf_counter()
        info = save_uploaded_file(upload)
        result = process_meeting(info["file_path"], report=report)
        result["meeting_id"] = info["meeting_id"]
        result["elapsed"] = perf_counter() - start
        st.session_state["meeting_result"] = result
    except NoSpeechError as exc:
        st.warning(str(exc))
    except Exception as exc:
        # Avoid exposing tokens, meeting content or local paths in the browser.
        logger.error("%s failed (%s)", current_stage, type(exc).__name__)
        st.error(f"{current_stage} failed ({type(exc).__name__}). Check logs/application.log.")
    finally:
        status.empty()
        if info:
            try:
                delete_uploaded_file(info["file_path"])
            except OSError:
                st.warning(f"Check data/uploads for the temporary copy of {info['meeting_id']}.")


def show_result(result):
    mins, secs = divmod(round(result["duration_seconds"]), 60)
    a, b, c = st.columns(3)
    a.metric("Duration", f"{mins} min {secs:02d} sec")
    b.metric("Speakers detected", result["speaker_count"])
    c.metric("Transcription time", f"{result['elapsed']:.1f} s")

    st.subheader("Meeting transcript")
    if any(s["speaker"] in {"REVIEW", "UNKNOWN"} for s in result["merged_segments"]):
        st.warning("Verify REVIEW and UNKNOWN lines against the audio before assigning tasks.")

    st.text_area("Compact transcript", result["compact_transcript"], height=360,
                 disabled=True, key="text_" + result["meeting_id"])

    left, right = st.columns(2)
    prefix = result["meeting_id"]
    left.download_button("Download compact TXT", result["compact_transcript"],
                         file_name=prefix + "_compact_transcript.txt", mime="text/plain")
    
    full_json = json.dumps(result["full_transcript"], indent=2, ensure_ascii=False,
                           default=lambda value: value.item())
    right.download_button("Download full JSON", full_json,
                          file_name=prefix + "_full_transcript.json", mime="application/json")

    with st.expander("Audio details and stage timings"):
        st.write("Meeting ID", prefix)
        st.write("Sample rate", result["sample_rate"], "Hz")
        st.write("Waveform shape", result["shape"])
        st.write("Sample type", result["dtype"])
        st.write("Language", result["full_transcript"]["language"])
        st.caption("Stage times include model loading on the first run.")
        for stage, seconds in result["timings"].items():
            st.write(f"{stage} — {seconds:.2f} s")


def generate_draft(transcript):
    try:
        with st.spinner("Drafting meeting minutes with Gemini…"):
            st.session_state["mom_email"] = generate_mom_email(transcript)
    except (ValueError, RuntimeError) as exc:
        logger.error("MoM generation failed (%s)", type(exc).__name__)
        st.error(str(exc))
    except Exception as exc:
        logger.error("Unexpected MoM error (%s)", type(exc).__name__)
        st.error("Could not generate the draft. Please try again.")


def main():
    st.set_page_config(page_title="Meeting Intelligence", layout="centered")
    st.title("Meeting minutes")
    mode = st.radio("Input method", ["Upload audio", "Paste transcript"],
                    horizontal=True, on_change=clear_result)
    st.caption("Generating minutes sends the transcript to Gemini. Use only approved, "
               "non-confidential content. Download edits before changing the input.")

    if mode == "Upload audio":
        upload = st.file_uploader("Choose a WAV or MP3 recording", type=["wav", "mp3"],
                                  key="recording", on_change=clear_result)
        if upload is None:
            return
        if not upload.size:
            st.error("Please select a non-empty recording.")
            return

        st.caption(f"{upload.name} · {upload.size / 1024**2:.2f} MB")
        mime = "audio/mpeg" if Path(upload.name).suffix.lower() == ".mp3" else "audio/wav"
        st.audio(upload.getvalue(), format=mime)

        start = "meeting_result" not in st.session_state and st.button(
            "Transcribe and generate MoM", type="primary"
        )
        if start:
            process_upload(upload)

        result = st.session_state.get("meeting_result")
        if not result:
            return

        show_result(result)
        prefix = result["meeting_id"]
        if start:
            generate_draft(result["compact_transcript"])

        if "mom_email" not in st.session_state and st.button("Retry MoM only"):
            generate_draft(result["compact_transcript"])

    else:
        prefix = "meeting"
        transcript = st.text_area("Paste your transcript", height=280,
                                  key="pasted_text", on_change=clear_result)
        if "mom_email" not in st.session_state and st.button(
            "Generate MoM", type="primary", disabled=not transcript.strip()
        ):
            generate_draft(transcript)

    if "mom_email" in st.session_state:
        st.subheader("Minutes of meeting")
        st.caption("Review owners and deadlines. Press Ctrl+Enter to apply edits before downloading.")
        draft = st.text_area("Edit email draft", key="mom_email", height=480)
        st.download_button("Download MoM", draft, file_name=prefix + "_mom_email.txt",
                           mime="text/plain")


if __name__ == "__main__":
    main()
