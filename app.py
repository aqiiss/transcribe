import logging
import os
import sys
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from shutil import copyfileobj, which
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
from threading import Lock

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from transformers import AutoModel

from speaker_diarization import SpeakerDiarizer
from transcript_format import SourceSegment, format_transcript

MODEL_ID = "ai-sage/GigaAM-Multilingual-v2"
MODEL_REVISION = "c9d7aee4afe99fcc50064ac3ebab35d7db6fbc36"
MAX_FILE_BYTES = 100 * 1024 * 1024
LOGGER = logging.getLogger(__name__)


def configure_ffmpeg():
    if which("ffmpeg") is not None:
        return

    if os.name == "nt":
        # A terminal opened before installation can still have an old PATH.
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                user_path, _ = winreg.QueryValueEx(key, "Path")
        except OSError:
            user_path = ""

        directories = [str(Path(sys.executable).parent), *os.path.expandvars(user_path).split(os.pathsep)]
        if local_app_data := os.environ.get("LOCALAPPDATA"):
            winget = Path(local_app_data) / "Microsoft" / "WinGet"
            directories.append(str(winget / "Links"))
            directories.extend(
                str(path)
                for path in (winget / "Packages").glob("Gyan.FFmpeg*_*/*/bin")
            )

        for directory in filter(None, directories):
            if ffmpeg := which("ffmpeg", path=directory):
                # GigaAM starts FFmpeg as a subprocess, so it also needs this PATH.
                os.environ["PATH"] = os.pathsep.join((str(Path(ffmpeg).parent), os.environ.get("PATH", "")))
                return

    raise RuntimeError("Install FFmpeg and add it to PATH before starting the service")


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_ffmpeg()
    device = os.environ.get("ASR_DEVICE", "cpu")
    model = AutoModel.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        trust_remote_code=True,
        device=device,
        fp16_encoder=device.startswith("cuda"),
    ).eval()
    app.state.model = model
    app.state.languages = {"auto", *model.config.cfg["language_conditioning"]["languages"]}
    app.state.inference_lock = Lock()
    app.state.diarizer = SpeakerDiarizer()
    yield


app = FastAPI(title="Evidence Transcription", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ready", "model": MODEL_ID, "revision": MODEL_REVISION}


@app.post("/transcribe")
def transcribe(
    request: Request,
    file: UploadFile = File(...),
    language: str = Form("auto"),
    word_timestamps: bool = Form(False),
    diarization: bool = Form(False),
):
    language = language.strip().lower()
    if language not in request.app.state.languages:
        raise HTTPException(422, "Unsupported language")
    if not file.size:
        raise HTTPException(422, "The audio file is empty")
    if file.size > MAX_FILE_BYTES:
        raise HTTPException(413, "The audio file exceeds 100 MiB")

    lock = request.app.state.inference_lock
    if not lock.acquire(blocking=False):
        raise HTTPException(503, "The transcription worker is busy", headers={"Retry-After": "5"})

    try:
        with TemporaryDirectory() as directory:
            audio_path = Path(directory) / "audio"
            with audio_path.open("wb") as destination:
                copyfileobj(file.file, destination)

            try:
                result = request.app.state.model.transcribe_longform(
                    str(audio_path),
                    language=language,
                    word_timestamps=word_timestamps or diarization,
                    fr_batch_size=1,
                    vad_batch_size=4,
                )
            except RuntimeError as error:
                if str(error) != "Failed to load audio":
                    raise
                raise HTTPException(422, "The audio file could not be decoded") from error

            formatted = result["e2e"]
            segments = [asdict(segment) for segment in formatted.segments]
            response = {
                "requested_language": language,
                "text": formatted.text,
                "raw_text": result["raw"].text,
                "segments": segments,
            }
            if diarization:
                intervals = []
                if segments:
                    try:
                        intervals = request.app.state.diarizer.diarize(audio_path)
                    except (OSError, RuntimeError, ImportError, ValueError, CalledProcessError):
                        LOGGER.exception("Speaker diarization failed")
                source = [SourceSegment.model_validate(segment) for segment in segments]
                response["document"] = transcript_document(source, intervals)
                if not word_timestamps:
                    for segment in segments:
                        segment["words"] = None
            return response
    finally:
        lock.release()


def transcript_document(segments, intervals=()):
    turns, status = format_transcript(segments, intervals)
    return {"turns": [asdict(turn) for turn in turns], "status": status}


@app.post("/format-transcript")
def format_existing_transcript(segments: list[SourceSegment]):
    return transcript_document(segments)
