from dataclasses import dataclass
from pathlib import Path
from subprocess import PIPE, run

import numpy as np
from huggingface_hub import hf_hub_download

MODEL_CACHE = Path(__file__).resolve().parent / ".model-cache"
SEGMENTATION_MODEL = (
    "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0",
    "model.onnx",
    "9403a6902bb58e3d5ae8c7e77c3422de279db2e0",
)
EMBEDDING_MODEL = (
    "csukuangfj/speaker-embedding-models",
    "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
    "8be2a75c9ed7a590538b268e46fbb65e1aa9d208",
)


@dataclass(frozen=True)
class SpeakerInterval:
    start: float
    end: float
    speaker: int


class SpeakerDiarizer:
    def __init__(self):
        self.model = None

    def load_model(self):
        import sherpa_onnx

        segmentation, embedding = [
            hf_hub_download(repo, filename, revision=revision, cache_dir=MODEL_CACHE)
            for repo, filename, revision in (SEGMENTATION_MODEL, EMBEDDING_MODEL)
        ]
        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=segmentation,
                    window_shift_ratio=0.2,
                ),
                num_threads=4,
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=embedding, num_threads=2),
            clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=0.8),
            min_duration_on=0.2,
            min_duration_off=0.35,
        )
        if not config.validate():
            raise RuntimeError("Invalid sherpa-onnx diarization configuration")
        self.model = sherpa_onnx.OfflineSpeakerDiarization(config)

    def diarize(self, audio_path: Path) -> list[SpeakerInterval]:
        if self.model is None:
            self.load_model()

        pcm = run(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-i", str(audio_path),
                "-af", "dynaudnorm=f=250:g=15",
                "-ac", "1", "-ar", str(self.model.sample_rate),
                "-f", "f32le", "pipe:1",
            ],
            stdout=PIPE, stderr=PIPE, check=True,
        ).stdout
        samples = np.frombuffer(pcm, dtype="<f4")
        if not samples.size:
            return []

        result = self.model.process(samples).sort_by_start_time()
        return [SpeakerInterval(turn.start, turn.end, turn.speaker) for turn in result]
