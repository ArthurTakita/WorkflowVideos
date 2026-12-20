from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

Grade = Literal["A", "B", "C"]
VideoStyle = Literal["auto", "travel", "vlog", "gameplay", "sports_action"]
ConcreteStyle = Literal["travel", "vlog", "gameplay", "sports_action"]
AnalysisMode = Literal["fast", "ollama"]
ExportMode = Literal["clips", "montage", "full_video", "soundtrack"]
EncoderMode = Literal["auto", "nvenc", "cpu", "copy"]
TransitionMode = Literal["cut", "crossfade"]
SubtitleMode = Literal["none", "burn", "soft"]
AudioMixMode = Literal["mix", "replace"]
WhisperModelSize = Literal["tiny", "base", "small", "medium", "large-v3-turbo"]
WhisperDevice = Literal["auto", "cuda", "cpu"]
JobKind = Literal["flow1", "flow2", "transcribe", "soundtrack"]
JobState = Literal["queued", "running", "completed", "failed", "cancelled"]


class VideoMetadata(BaseModel):
    path: str
    filename: str
    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool
    audio_sample_rate: int = 0
    video_codec: str = ""
    audio_codec: str = ""
    file_size_bytes: int = 0


class SegmentMetrics(BaseModel):
    audio_energy: float = 0.0
    audio_peak: float = 0.0
    audio_onset: float = 0.0
    speech_ratio: float = 0.0
    silence_ratio: float = 0.0
    sharpness: float = 0.0
    motion: float = 0.0
    exposure: float = 0.0
    colorfulness: float = 0.0
    face_ratio: float = 0.0
    scene_change_strength: float = 0.0


class Segment(BaseModel):
    id: str
    index: int
    start: float
    end: float
    duration: float
    grade: Grade
    auto_grade: Grade
    score: float
    reason: str
    tags: list[str] = Field(default_factory=list)
    thumbnails: list[str] = Field(default_factory=list)
    contact_sheet: Optional[str] = None
    metrics: SegmentMetrics = Field(default_factory=SegmentMetrics)
    ai_used: bool = False
    ai_model: Optional[str] = None
    user_modified: bool = False


class Flow1Config(BaseModel):
    style: VideoStyle = "auto"
    mode: AnalysisMode = "fast"
    ollama_model: Optional[str] = None
    custom_instructions: str = ""
    min_segment_sec: float = Field(default=2.5, ge=0.8, le=30.0)
    max_segment_sec: float = Field(default=10.0, ge=2.0, le=60.0)
    scene_sensitivity: float = Field(default=0.5, ge=0.1, le=1.0)
    grade_a_threshold: float = Field(default=70.0, ge=40.0, le=95.0)
    grade_b_threshold: float = Field(default=45.0, ge=15.0, le=85.0)
    force_reextract: bool = False
    ollama_max_segments: int = Field(default=40, ge=1, le=300)
    unload_ollama_after: bool = True


class AnalysisResult(BaseModel):
    project_id: str
    analyzed_at: str
    requested_style: VideoStyle
    detected_style: ConcreteStyle
    style_detection_reason: str
    config: Flow1Config
    used_cached_signals: bool = False
    waveform: list[float] = Field(default_factory=list)
    waveform_duration: float = 0.0
    segments: list[Segment] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=lambda: {"A": 0, "B": 0, "C": 0})


class SelectionItem(BaseModel):
    segment_id: str
    start: float
    end: float
    grade: Grade = "A"
    note: str = ""


class SelectionPayload(BaseModel):
    items: list[SelectionItem] = Field(default_factory=list)


class SegmentUpdatePayload(BaseModel):
    grade: Optional[Grade] = None
    start: Optional[float] = None
    end: Optional[float] = None
    reason: Optional[str] = None


class TranscriptSegment(BaseModel):
    id: int
    start: float
    end: float
    text: str


class TranscriptResult(BaseModel):
    project_id: str
    created_at: str
    requested_language: str
    detected_language: str
    language_probability: float = 0.0
    model_size: str
    device_used: str
    segments: list[TranscriptSegment] = Field(default_factory=list)


class TranscribeRequest(BaseModel):
    language: str = "pt"
    model_size: WhisperModelSize = "small"
    device: WhisperDevice = "auto"
    unload_after: bool = True
    max_cue_duration_sec: float = Field(default=4.0, ge=1.5, le=10.0)
    max_cue_chars: int = Field(default=68, ge=24, le=120)


class TranscriptUpdatePayload(BaseModel):
    segments: list[TranscriptSegment] = Field(default_factory=list)


class Flow2Request(BaseModel):
    mode: ExportMode = "montage"
    encoder: EncoderMode = "auto"
    transition: TransitionMode = "cut"
    crossfade_sec: float = Field(default=0.35, ge=0.1, le=2.0)
    normalize_audio: bool = False
    output_name: str = ""
    export_edl: bool = True
    subtitle_mode: SubtitleMode = "none"
    subtitle_font_size: int = Field(default=44, ge=22, le=80)
    export_srt: bool = False
    items: Optional[list[SelectionItem]] = None


class ExportArtifact(BaseModel):
    filename: str
    path: str
    url: str
    size_bytes: int
    duration: float = 0.0
    kind: Literal["video", "edl", "srt", "manifest"] = "video"


class MusicDownloadRequest(BaseModel):
    url: str
    title: str = ""
    artist: str = ""
    license: str = "Royalty-Free"
    source: str = "url"
    attribution: str = ""


class MusicLocalAddRequest(BaseModel):
    audio_path: str
    title: str = ""


class SoundtrackApplyRequest(BaseModel):
    target_video_path: str = ""
    music_id: Optional[str] = None
    music_path: Optional[str] = None
    music_url: Optional[str] = None
    music_title: str = ""
    mix_mode: AudioMixMode = "mix"
    original_volume: float = Field(default=1.0, ge=0.0, le=2.0)
    music_volume: float = Field(default=0.35, ge=0.0, le=2.0)
    music_start_sec: float = Field(default=0.0, ge=0.0, le=3600.0)
    loop_music: bool = True
    fade_in_sec: float = Field(default=1.5, ge=0.0, le=15.0)
    fade_out_sec: float = Field(default=2.5, ge=0.0, le=15.0)
    fade_original_out: bool = False
    output_name: str = ""


class ExportRecord(BaseModel):
    export_id: str
    created_at: str
    mode: ExportMode
    encoder_used: str
    transition: TransitionMode
    clip_count: int
    total_duration: float
    output_dir: str
    artifacts: list[ExportArtifact] = Field(default_factory=list)


class ProjectCreateLocalRequest(BaseModel):
    video_path: str
    name: Optional[str] = None


class ProjectRecord(BaseModel):
    id: str
    name: str
    created_at: str
    updated_at: str
    video: VideoMetadata
    has_signals_cache: bool = False
    has_analysis: bool = False
    has_transcript: bool = False
    transcript_language: Optional[str] = None
    selected_count: int = 0
    detected_style: Optional[ConcreteStyle] = None
    grade_counts: dict[str, int] = Field(default_factory=lambda: {"A": 0, "B": 0, "C": 0})
    exports: list[ExportRecord] = Field(default_factory=list)


class JobStatus(BaseModel):
    job_id: str
    project_id: str
    kind: JobKind
    status: JobState
    progress: float = 0.0
    stage: str = ""
    message: str = ""
    created_at: str
    updated_at: str
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
