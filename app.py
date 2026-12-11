#!/usr/bin/env python3
"""
AI Voice Cloner using Coqui XTTS v2

A Streamlit web application for voice cloning using the XTTS v2 model.
Users can upload reference audio, then generate speech in the cloned voice from text input.

Requirements:
- Python 3.8+
- FFmpeg (for MP3 export)
- CUDA-compatible GPU (optional, for faster inference)

Author: AI Voice Cloner Project
License: MIT
"""

# Standard library imports
import os
import io
import time
import json
import uuid
import shutil
import threading
import base64
from datetime import datetime
from typing import Optional, List, Dict, Any

# Third-party imports
import librosa
import numpy as np
import soundfile as sf
import streamlit as st
import streamlit.components.v1 as components
from pydub import AudioSegment
from scipy.signal import butter, lfilter, sosfilt
from TTS.api import TTS

# Suppress torchaudio warnings
import warnings
warnings.filterwarnings("ignore", message=".*Torchaudio.*")

# =============================================================================
# CONFIGURATION
# =============================================================================

# Streamlit page configuration
st.set_page_config(
    page_title="AI Voice Cloner (XTTS v2)",
    page_icon="🗣️",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Model and device configuration
MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
DEVICE = "cpu"  # Change to "cuda" if you have a compatible GPU setup

# Directory configuration
VOICES_DIR = "voices"           # Directory for reference voice files
OUTPUTS_DIR = "outputs"         # Directory for generated audio files
META_DIR = os.path.join(OUTPUTS_DIR, "_meta")  # Metadata storage

# Application settings
RECENTS_LIMIT = 8  # Number of recent generations to show in gallery

# Create directories if they don't exist
for directory in (VOICES_DIR, OUTPUTS_DIR, META_DIR):
    os.makedirs(directory, exist_ok=True)

# =============================================================================
# SESSION STATE INITIALIZATION
# =============================================================================

def initialize_session_state():
    """Initialize Streamlit session state variables with default values."""
    default_states = {
        "speaker_path": None,
        "ref_display_name": None,
        "recorded_b64": None,
        "recording_processed": False,
        "pending_delete": None,
        "active_voice": None,  # Currently active voice filename
        "batch_delete": [],
        "confirm_batch_delete": False
    }
    
    for key, default_value in default_states.items():
        if key not in st.session_state:
            st.session_state[key] = default_value

# Initialize session state
initialize_session_state()

# =============================================================================
# STYLING
# =============================================================================

def apply_custom_styling():
    """Apply a shadcn/ui-style (zinc, dark) look to the Streamlit app."""
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    /* shadcn zinc dark tokens */
    :root {
        --background: #09090b;
        --foreground: #fafafa;
        --card: #09090b;
        --muted: #27272a;
        --muted-foreground: #a1a1aa;
        --border: #27272a;
        --input: #27272a;
        --ring: #d4d4d8;
        --primary: #fafafa;
        --primary-foreground: #18181b;
        --secondary: #27272a;
        --radius: 0.5rem;
    }

    html, body, .stApp, button, input, textarea, select {
        font-family: 'Inter', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif !important;
    }
    .stApp { background-color: var(--background); color: var(--foreground); }
    header[data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 760px; padding-top: 2.5rem; padding-bottom: 4rem; }

    /* Typography */
    h1, h2, h3, h4 { letter-spacing: -0.025em; font-weight: 600 !important; color: var(--foreground); }
    h1 { font-size: 1.875rem !important; }
    h3 { font-size: 1.15rem !important; }
    [data-testid="stCaptionContainer"], .stCaption, small { color: var(--muted-foreground) !important; }
    hr { border: none; border-top: 1px solid var(--border); margin: 1.75rem 0; }

    /* Card: st.container(border=True) */
    [data-testid="stVerticalBlockBorderWrapper"] {
        border: 1px solid var(--border) !important;
        border-radius: calc(var(--radius) + 4px) !important;
        background: var(--card);
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.4);
    }

    /* Inputs */
    textarea, input, [data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div {
        background-color: transparent !important;
        color: var(--foreground) !important;
        border-color: var(--input) !important;
        border-radius: var(--radius) !important;
    }
    textarea:focus, input:focus, [data-baseweb="select"] > div:focus-within {
        border-color: var(--ring) !important;
        box-shadow: 0 0 0 2px rgba(212, 212, 216, 0.25) !important;
    }
    [data-baseweb="select"] > div { min-height: 38px; }
    div[data-baseweb="menu"], div[data-baseweb="popover"] > div {
        background-color: #18181b !important;
        border: 1px solid var(--border) !important;
        border-radius: var(--radius) !important;
    }
    li[role="option"]:hover, li[role="option"][aria-selected="true"] { background-color: var(--muted) !important; }
    label, [data-testid="stWidgetLabel"] p { color: var(--foreground); font-weight: 500; font-size: 0.875rem; }

    /* Buttons: default = outline, primary = solid (shadcn variants) */
    .stButton > button, .stDownloadButton > button {
        border-radius: var(--radius) !important;
        font-weight: 500 !important;
        font-size: 0.875rem !important;
        padding: 0.5rem 1rem !important;
        background: transparent !important;
        color: var(--foreground) !important;
        border: 1px solid var(--input) !important;
        transition: background-color .15s ease, color .15s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background: var(--secondary) !important;
        color: var(--foreground) !important;
        border-color: var(--input) !important;
        transform: none;
    }
    .stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] {
        background: var(--primary) !important;
        color: var(--primary-foreground) !important;
        border: 1px solid var(--primary) !important;
    }
    .stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {
        background: rgba(250, 250, 250, 0.9) !important;
        color: var(--primary-foreground) !important;
    }
    .stButton > button:disabled {
        opacity: 0.5; cursor: not-allowed;
        background: transparent !important; color: var(--muted-foreground) !important;
    }
    .stButton > button:focus-visible { box-shadow: 0 0 0 2px var(--ring) !important; outline: none; }

    /* Alerts */
    [data-testid="stAlert"], [data-testid="stAlertContainer"] {
        background: #18181b !important;
        border: 1px solid var(--border);
        border-radius: var(--radius);
        color: var(--foreground) !important;
    }
    [data-testid="stAlert"] [data-testid="stAlertContainer"] { border: none; }
    [data-testid="stAlert"] p { color: var(--foreground) !important; }

    /* Checkbox: white fill needs a dark tick */
    [data-baseweb="checkbox"] > span:first-child { border-radius: 4px !important; }
    [data-testid="stCheckbox"] svg,
    [data-testid="stCheckbox"] svg * {
        color: var(--primary-foreground) !important;
        fill: var(--primary-foreground) !important;
        stroke: var(--primary-foreground) !important;
    }
    [data-testid="stCheckbox"] [data-testid="stTooltipIcon"] svg,
    [data-testid="stCheckbox"] [data-testid="stTooltipIcon"] svg * {
        fill: none !important;
        stroke: var(--muted-foreground) !important;
        color: var(--muted-foreground) !important;
    }

    /* Expander */
    [data-testid="stExpander"] {
        border: 1px solid var(--border) !important;
        border-radius: var(--radius) !important;
        background: transparent;
    }
    [data-testid="stExpander"] summary { font-weight: 500; }

    /* File uploader */
    [data-testid="stFileUploaderDropzone"] {
        background: transparent !important;
        border: 1px dashed var(--input) !important;
        border-radius: var(--radius) !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: var(--background) !important;
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { font-size: 1rem !important; }

    /* Audio player */
    audio { border-radius: 9999px; outline: none; margin-top: 0.5rem; color-scheme: dark; width: 100%; }

    /* Badge */
    .active-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 9999px;
        background: var(--primary);
        color: var(--primary-foreground);
        font-size: 0.75rem;
        font-weight: 600;
    }
    code { background: var(--muted); color: var(--foreground); border-radius: 4px; }
    </style>
    """, unsafe_allow_html=True)

# Apply styling
apply_custom_styling()

# =============================================================================
# CORE TTS AND AUDIO PROCESSING FUNCTIONS
# =============================================================================

@st.cache_resource(show_spinner=True)
def load_tts_model() -> TTS:
    """
    Load and cache the XTTS v2 model.
    
    Returns:
        TTS: Loaded TTS model instance
        
    Note:
        This function is cached to avoid reloading the model on every run.
        The model is loaded once and reused across sessions.
    """
    return TTS(MODEL_NAME, progress_bar=True).to(DEVICE)


def trim_silence(audio_data: np.ndarray, sample_rate: int, 
                top_db: int = 28, min_length_sec: float = 0.1) -> np.ndarray:
    """
    Trim long silent regions from audio signal.
    
    Args:
        audio_data: Audio signal as numpy array
        sample_rate: Sample rate of the audio
        top_db: Threshold for silence detection
        min_length_sec: Minimum length of audio segments to keep
        
    Returns:
        np.ndarray: Trimmed audio signal
    """
    intervals = librosa.effects.split(audio_data, top_db=top_db)
    if len(intervals) == 0:
        return audio_data
        
    chunks = []
    for start, end in intervals:
        if (end - start) / sample_rate >= min_length_sec:
            chunks.append(audio_data[start:end])
    
    if not chunks:
        return audio_data
        
    return np.concatenate(chunks)


def preprocess_audio_file(file_bytes: bytes, do_trim: bool = True, 
                         trim_db: int = 28) -> str:
    """
    Convert input audio bytes to WAV mono 16kHz PCM format for XTTS.
    
    Args:
        file_bytes: Raw audio file bytes
        do_trim: Whether to trim silence
        trim_db: Threshold for silence trimming
        
    Returns:
        str: Path to the processed WAV file
        
    Raises:
        Exception: If audio processing fails
    """
    try:
        # Load audio with librosa (handles most formats)
        audio_data, sample_rate = librosa.load(
            io.BytesIO(file_bytes), sr=None, mono=True
        )
        
        # Trim silence if requested
        if do_trim:
            audio_data = trim_silence(audio_data, sample_rate, top_db=trim_db)
        
        # Resample to 16kHz if needed
        if sample_rate != 16000:
            audio_data = librosa.resample(
                audio_data, orig_sr=sample_rate, target_sr=16000
            )
            sample_rate = 16000
        
        # Normalize audio to prevent clipping
        peak = np.max(np.abs(audio_data)) if audio_data.size > 0 else 1.0
        if peak > 0:
            audio_data = 0.98 * audio_data / peak
        
        # Save to voices directory with timestamp
        output_path = os.path.join(VOICES_DIR, f"ref_{int(time.time())}.wav")
        sf.write(output_path, audio_data, sample_rate, subtype="PCM_16")
        
        return output_path
        
    except Exception as e:
        raise Exception(f"Audio preprocessing failed: {str(e)}")


# Accent presets. XTTS copies the accent of the reference clip, but with free
# sampling it drifts toward the American English it was mostly trained on.
# Lower temperature / top_p plus more reference conditioning keeps the output
# closer to the reference speaker's own accent.
DEFAULT_ACCENT = "Indian English (stay close to my reference)"
ACCENT_PRESETS: Dict[str, Dict[str, Any]] = {
    DEFAULT_ACCENT: {
        "temperature": 0.35, "top_k": 30, "top_p": 0.7,
        "gpt_cond_len": 30, "gpt_cond_chunk_len": 6,
        "max_ref_len": 30, "sound_norm_refs": True,
    },
    "Balanced (reference accent, more natural variation)": {
        "temperature": 0.55, "top_k": 40, "top_p": 0.8,
        "gpt_cond_len": 20, "gpt_cond_chunk_len": 6,
        "max_ref_len": 30, "sound_norm_refs": True,
    },
    "Model default (tends toward American)": {},
}


def synthesize_speech(tts_model: TTS, text: str, speaker_wav_path: str,
                      language: str = "en", accent: str = DEFAULT_ACCENT,
                      speed: float = 1.0) -> str:
    """
    Generate speech using XTTS v2 model.

    Args:
        tts_model: Loaded TTS model instance
        text: Text to synthesize
        speaker_wav_path: Path to reference speaker audio
        language: Target language code
        accent: Key of ACCENT_PRESETS controlling sampling / conditioning
        speed: Speaking pace (1.0 = normal)

    Returns:
        str: Path to generated WAV file
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(
        OUTPUTS_DIR, f"xtts_{timestamp}_{uuid.uuid4().hex[:6]}.wav"
    )

    gen_params = dict(ACCENT_PRESETS.get(accent, ACCENT_PRESETS[DEFAULT_ACCENT]))

    tts_model.tts_to_file(
        text=text,
        file_path=output_path,
        speaker_wav=speaker_wav_path,
        language=language,
        speed=float(speed),
        **gen_params,
    )

    return output_path


def _shelf_or_peak(kind: str, fs: int, f0: float, gain_db: float, q: float = 0.707):
    """RBJ audio-EQ-cookbook biquad coefficients (b, a) for a shelf or peaking filter."""
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * f0 / fs
    cos_w, sin_w = np.cos(w0), np.sin(w0)
    alpha = sin_w / (2 * q)
    sqA = np.sqrt(A)
    if kind == "lowshelf":
        b0 = A * ((A + 1) - (A - 1) * cos_w + 2 * sqA * alpha)
        b1 = 2 * A * ((A - 1) - (A + 1) * cos_w)
        b2 = A * ((A + 1) - (A - 1) * cos_w - 2 * sqA * alpha)
        a0 = (A + 1) + (A - 1) * cos_w + 2 * sqA * alpha
        a1 = -2 * ((A - 1) + (A + 1) * cos_w)
        a2 = (A + 1) + (A - 1) * cos_w - 2 * sqA * alpha
    elif kind == "highshelf":
        b0 = A * ((A + 1) + (A - 1) * cos_w + 2 * sqA * alpha)
        b1 = -2 * A * ((A - 1) + (A + 1) * cos_w)
        b2 = A * ((A + 1) + (A - 1) * cos_w - 2 * sqA * alpha)
        a0 = (A + 1) - (A - 1) * cos_w + 2 * sqA * alpha
        a1 = 2 * ((A - 1) - (A + 1) * cos_w)
        a2 = (A + 1) - (A - 1) * cos_w - 2 * sqA * alpha
    else:  # peaking
        b0 = 1 + alpha * A
        b1 = -2 * cos_w
        b2 = 1 - alpha * A
        a0 = 1 + alpha / A
        a1 = -2 * cos_w
        a2 = 1 - alpha / A
    return np.array([b0, b1, b2]) / a0, np.array([1.0, a1 / a0, a2 / a0])


def process_audio(wav_path: str, bass_db: float = 0.0, clarity: float = 0.0,
                  normalize: bool = False, tempo: float = 1.0) -> str:
    """
    Apply pace, EQ and loudness processing to a raw generated WAV, in memory.

    Args:
        wav_path: Path to the raw generated WAV (never modified)
        bass_db: Low-shelf boost at 120 Hz in dB (0 = off)
        clarity: 0.0-1.0. Removes low rumble and lifts the speech-presence
            (3 kHz) and air (8 kHz) bands for a crisper voice.
        normalize: Scale the peak to -1 dBFS
        tempo: Playback-rate factor with pitch preserved (1.0 = unchanged)

    Returns:
        str: Path to "<raw>_final.wav". It is rewritten on every call, so
        repeated tuning does not pile up files in the outputs folder.
    """
    audio, fs = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if abs(tempo - 1.0) > 1e-3:
        audio = librosa.effects.time_stretch(audio, rate=float(tempo))

    if clarity > 0:
        sos = butter(2, 70, btype="highpass", fs=fs, output="sos")
        audio = sosfilt(sos, audio)
        b, a = _shelf_or_peak("peaking", fs, 3000, 4.0 * clarity, q=0.9)
        audio = lfilter(b, a, audio)
        b, a = _shelf_or_peak("highshelf", fs, 8000, 3.0 * clarity)
        audio = lfilter(b, a, audio)
    if bass_db > 0:
        b, a = _shelf_or_peak("lowshelf", fs, 120, bass_db)
        audio = lfilter(b, a, audio)

    # Normalize to -1 dBFS peak when asked; otherwise only prevent clipping
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0:
        target = 10 ** (-1.0 / 20) if normalize else 0.98
        if normalize or peak > 0.98:
            audio = audio * (target / peak)

    out_path = wav_path.replace(".wav", "_final.wav")
    sf.write(out_path, audio, fs, subtype="PCM_16")
    return out_path


def apply_post_processing(wav_path: str, bass_db: float, clarity: float,
                          normalize: bool, tempo: float = 1.0) -> str:
    """Run process_audio; fall back to the raw audio if processing fails."""
    try:
        return process_audio(wav_path, bass_db, clarity, normalize, tempo)
    except Exception as e:
        print(f"Warning: audio processing failed: {e}")
        return wav_path


def convert_wav_to_mp3(wav_path: str) -> str:
    """
    Convert WAV file to MP3 format using FFmpeg via pydub.
    
    Args:
        wav_path: Path to input WAV file
        
    Returns:
        str: Path to output MP3 file
        
    Raises:
        RuntimeError: If conversion fails or FFmpeg is not available
    """
    try:
        audio_segment = AudioSegment.from_wav(wav_path)
        mp3_path = wav_path.replace(".wav", ".mp3")
        audio_segment.export(mp3_path, format="mp3", bitrate="192k")
        return mp3_path
        
    except FileNotFoundError:
        raise RuntimeError(
            "MP3 conversion requires FFmpeg to be installed and available in PATH.\n"
            "Installation instructions:\n"
            "• Windows (Chocolatey): choco install ffmpeg\n"
            "• macOS (Homebrew): brew install ffmpeg\n"
            "• Linux (APT): sudo apt-get install ffmpeg"
        )
    except Exception as e:
        raise RuntimeError(f"MP3 conversion failed: {str(e)}")

# =============================================================================
# VOICE GALLERY MANAGEMENT
# =============================================================================

def get_voice_gallery() -> List[str]:
    """
    Get list of available voice files from the voices directory.
    
    Returns:
        List[str]: Sorted list of WAV filenames
    """
    try:
        files = os.listdir(VOICES_DIR)
        wav_files = [f for f in files if f.lower().endswith(".wav")]
        return sorted(wav_files)
    except FileNotFoundError:
        return []


def delete_voice_file(filename: str) -> bool:
    """
    Safely delete a voice file and update session state if needed.
    
    Args:
        filename: Name of the file to delete
        
    Returns:
        bool: True if deletion was successful, False otherwise
    """
    try:
        file_path = os.path.join(VOICES_DIR, filename)
        if os.path.exists(file_path):
            os.remove(file_path)
        
        # Clear active voice if the deleted file was active
        if st.session_state.get("active_voice") == filename:
            st.session_state.active_voice = None
            st.session_state.speaker_path = None
            st.session_state.ref_display_name = None
            
        return True
        
    except Exception as e:
        st.error(f"Failed to delete {filename}: {str(e)}")
        return False

# =============================================================================
# GENERATION METADATA MANAGEMENT
# =============================================================================

def save_generation_metadata(output_wav_path: str, text: str, language: str, 
                           style: str, reference_name: Optional[str],
                           extras: Optional[Dict[str, Any]] = None) -> str:
    """
    Save metadata for a generated audio file.
    
    Args:
        output_wav_path: Path to generated WAV file
        text: Input text used for generation
        language: Language used
        style: Style used
        reference_name: Name of reference voice file
        extras: Additional metadata
        
    Returns:
        str: Path to saved metadata file
    """
    metadata = {
        "id": str(uuid.uuid4()),
        "created": datetime.now().isoformat(),
        "wav": os.path.basename(output_wav_path),
        "text": text[:5000],  # Limit text length
        "language": language,
        "style": style,
        "reference": reference_name,
        "extras": extras or {},
    }
    
    metadata_path = os.path.join(META_DIR, f"{metadata['id']}.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    
    return metadata_path


def load_recent_metadata(limit: int = RECENTS_LIMIT) -> List[Dict[str, Any]]:
    """
    Load recent generation metadata files.
    
    Args:
        limit: Maximum number of metadata entries to return
        
    Returns:
        List[Dict[str, Any]]: List of metadata dictionaries, sorted by creation time
    """
    try:
        metadata_files = [
            os.path.join(META_DIR, f) 
            for f in os.listdir(META_DIR) 
            if f.endswith(".json")
        ]
        
        # Sort by modification time (most recent first)
        metadata_files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        
        metadata_list = []
        for file_path in metadata_files[:limit]:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    metadata_list.append(json.load(f))
            except Exception:
                # Skip corrupted metadata files
                continue
                
        return metadata_list
        
    except FileNotFoundError:
        return []

# =============================================================================
# AUDIO RECORDING COMPONENT
# =============================================================================

def create_audio_recorder_component() -> Optional[str]:
    """
    Create a browser-based audio recording component.
    
    Returns:
        Optional[str]: Base64-encoded audio data URL when recording is complete,
                      None otherwise
                      
    Note:
        This component uses HTML5 MediaRecorder API to capture audio in the browser
        and returns it as a base64-encoded data URL.
    """
    return components.html(
        """
        <style>
        .rec-btn {
            background: linear-gradient(135deg, #1f1c2c, #928DAB);
            color: white;
            border: none;
            padding: 10px 18px;
            border-radius: 8px;
            cursor: pointer;
            width: 100%;
            margin: 6px 0;
            font-family: 'Inter', sans-serif;
            font-size: 15px;
            font-weight: 600;
            transition: all 0.18s ease-in-out;
        }
        .rec-btn:hover:enabled {
            background: linear-gradient(135deg, #485563, #29323c);
            transform: scale(1.02);
        }
        .rec-btn:disabled {
            opacity: 0.6;
            cursor: not-allowed;
        }
        #recording-status {
            margin: 10px 0;
            font-family: 'Inter', sans-serif;
            font-size: 14px;
            color: #FFFFFF;
        }
        /* Pulsing animation for recording indicator */
        .pulse {
            display: inline-block;
            font-size: 18px;
            animation: pulseAnim 1s infinite;
        }
        @keyframes pulseAnim {
            0% { transform: scale(1); opacity: 1; }
            50% { transform: scale(1.25); opacity: 0.6; }
            100% { transform: scale(1); opacity: 1; }
        }
        </style>

        <div id="audio-recorder" style="text-align:center;">
            <button id="startBtn" class="rec-btn">🎤 Start Recording</button>
            <button id="stopBtn" class="rec-btn" disabled>⏹️ Stop Recording</button>
            <div id="recording-status">Ready</div>
            <audio id="audio-playback" controls style="width: 100%; margin: 10px 0; display: none; border-radius: 8px;"></audio>
        </div>

        <script>
        // Get DOM elements
        const startBtn = document.getElementById('startBtn');
        const stopBtn = document.getElementById('stopBtn');
        const statusDiv = document.getElementById('recording-status');
        const audioEl = document.getElementById('audio-playback');
        
        let mediaRecorder;
        let audioChunks = [];

        // Set iframe height for Streamlit
        function setFrameHeight() {
            if (window.Streamlit) {
                window.Streamlit.setFrameHeight(300);
            }
        }
        setFrameHeight();

        // Start recording
        startBtn.addEventListener('click', async () => {
            try {
                const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
                mediaRecorder = new MediaRecorder(stream);
                audioChunks = [];

                mediaRecorder.ondataavailable = (event) => {
                    if (event.data.size > 0) {
                        audioChunks.push(event.data);
                    }
                };

                mediaRecorder.onstop = async () => {
                    const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
                    const reader = new FileReader();
                    
                    reader.onloadend = () => {
                        const base64AudioData = reader.result;
                        audioEl.src = base64AudioData;
                        audioEl.style.display = 'block';
                        statusDiv.innerHTML = '<span style="color:#7ee787">✅ Recording captured</span>';
                        
                        // Send data back to Streamlit
                        if (window.parent) {
                            window.parent.postMessage({
                                isStreamlitMessage: true,
                                type: "streamlit:setComponentValue",
                                value: base64AudioData
                            }, "*");
                        }
                    };
                    reader.readAsDataURL(audioBlob);
                };

                mediaRecorder.start();
                startBtn.disabled = true;
                stopBtn.disabled = false;
                statusDiv.innerHTML = '<span class="pulse">🎤 Recording...</span>';
                
            } catch (error) {
                statusDiv.innerHTML = '<span style="color:#ff6b6b">Error: ' + error.message + '</span>';
                console.error('Recording error:', error);
            }
        });

        // Stop recording
        stopBtn.addEventListener('click', () => {
            if (mediaRecorder && mediaRecorder.state === 'recording') {
                mediaRecorder.stop();
                
                // Stop all tracks to release the microphone
                mediaRecorder.stream.getTracks().forEach(track => track.stop());
                
                startBtn.disabled = false;
                stopBtn.disabled = true;
                statusDiv.innerText = 'Processing...';
            }
        });
        </script>
        """,
        height=320,
    )


def process_recorded_audio(base64_audio_data: str) -> Optional[str]:
    """
    Process base64-encoded audio data and save as WAV file.
    
    Args:
        base64_audio_data: Base64-encoded audio data URL
        
    Returns:
        Optional[str]: Path to saved WAV file, None if processing failed
    """
    try:
        if not base64_audio_data or not isinstance(base64_audio_data, str):
            raise ValueError("Invalid base64 audio data provided")

        # Parse data URL: data:<mime>;base64,<payload>
        if "," in base64_audio_data:
            header, payload = base64_audio_data.split(",", 1)
        else:
            # Assume payload only if no comma found
            payload = base64_audio_data

        # Decode base64 data
        decoded_audio = base64.b64decode(payload)

        # First attempt: try librosa directly
        try:
            audio_buffer = io.BytesIO(decoded_audio)
            audio_data, sample_rate = librosa.load(audio_buffer, sr=None, mono=True)
            
        except Exception:
            # Fallback: use pydub to handle container formats like webm
            try:
                audio_segment = AudioSegment.from_file(io.BytesIO(decoded_audio))
                wav_buffer = io.BytesIO()
                audio_segment.export(wav_buffer, format="wav")
                wav_buffer.seek(0)
                audio_data, sample_rate = librosa.load(wav_buffer, sr=None, mono=True)
                
            except Exception as e:
                raise RuntimeError(f"Could not decode audio data: {str(e)}")

        # Process audio: trim silence, resample, normalize
        audio_data = trim_silence(audio_data, sample_rate, top_db=28)
        
        if sample_rate != 16000:
            audio_data = librosa.resample(
                audio_data, orig_sr=sample_rate, target_sr=16000
            )
            sample_rate = 16000

        # Normalize to prevent clipping
        peak = np.max(np.abs(audio_data)) if audio_data.size > 0 else 1.0
        if peak > 0:
            audio_data = 0.98 * audio_data / peak

        # Save processed audio
        timestamp = int(time.time())
        output_path = os.path.join(VOICES_DIR, f"recorded_{timestamp}.wav")
        sf.write(output_path, audio_data, sample_rate, subtype="PCM_16")
        
        return output_path
        
    except Exception as e:
        st.error(f"Error processing recorded audio: {str(e)}")
        return None

# =============================================================================
# SIDEBAR CONFIGURATION
# =============================================================================

def create_sidebar():
    """Create and populate the application sidebar with settings and controls."""
    with st.sidebar:
        st.subheader("⚙️ Settings")
        
        # Language selection
        language = st.selectbox(
            "Language",
            options=[
                "en", "es", "fr", "de", "it", "pt", "pl", "tr", 
                "ru", "nl", "cs", "ar", "zh-cn", "ja", "ko", "hi"
            ],
            index=0,
            help="Select the target language for voice synthesis"
        )

        # Accent selection
        accent = st.selectbox(
            "Accent / slang",
            options=list(ACCENT_PRESETS.keys()),
            index=0,
            help=(
                "XTTS copies the accent of your reference clip. The Indian English "
                "preset keeps generation close to the reference instead of drifting "
                "toward American English. Use a clean 20-30s Indian-accent clip."
            ),
        )

        st.markdown("---")
        st.markdown("**Voice Controls**")

        pace = st.slider(
            "Pace",
            min_value=0.7,
            max_value=1.4,
            value=1.0,
            step=0.05,
            help="Speaking speed (0.7 = slower, 1.4 = faster)",
        )
        bass_db = st.slider(
            "Bass boost (dB)",
            min_value=0.0,
            max_value=12.0,
            value=0.0,
            step=0.5,
            help="Adds low-end warmth and depth (low-shelf at 120 Hz)",
        )
        clarity = st.slider(
            "Voice clarity",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.1,
            help="Cuts low rumble and lifts the speech-presence and air bands",
        )

        # Output options
        normalize_output = st.checkbox(
            "Normalize output loudness", 
            value=True,
            help="Normalize audio loudness for consistent volume"
        )
        
        # Device info
        st.markdown(f"**Device:** `{DEVICE}`")

        st.markdown("---")
        
        # Active voice indicator
        st.markdown("**Active Voice**")
        if st.session_state.get("active_voice"):
            active_voice = st.session_state.active_voice
            st.markdown(
                f"<span class='active-badge'>{active_voice}</span>", 
                unsafe_allow_html=True
            )
            if st.button("Clear active voice", use_container_width=True):
                st.session_state.active_voice = None
                st.session_state.speaker_path = None
                st.session_state.ref_display_name = None
                st.success("Active voice cleared")
                st.rerun()
        else:
            st.info("No active voice selected")

        st.markdown("---")
        
        # Model loading button
        if st.button("🚀 Load / Warm up model", use_container_width=True):
            start_time = time.time()
            with st.spinner("Loading XTTS model..."):
                _ = load_tts_model()
            load_time = time.time() - start_time
            st.success(f"Model ready on {DEVICE} in {load_time:.1f}s")

    return {
        "language": language,
        "accent": accent,
        "pace": pace,
        "bass_db": bass_db,
        "clarity": clarity,
        "normalize_output": normalize_output
    }

# =============================================================================
# VOICE SELECTION INTERFACE
# =============================================================================

def create_voice_selection_interface():
    """Create the voice selection interface with upload and gallery options."""
    st.markdown("### 🎵 Choose Reference Voice")

    voice_option = st.radio(
        "Select input method",
        options=["Upload new voice", "Use voice from gallery"],
        horizontal=True
    )

    with st.container(border=True):
        if voice_option == "Upload new voice":
            handle_voice_upload()
        else:
            handle_voice_gallery()


def handle_voice_upload():
    """Handle new voice file upload and processing."""
    
    uploaded_file = st.file_uploader(
        "Upload reference voice (20–30s of clean speech recommended)",
        type=["wav", "mp3", "m4a", "flac", "ogg"],
        help="Upload a clear recording of the voice you want to clone"
    )
    
    # Audio processing options
    col1, col2 = st.columns(2)
    with col1:
        trim_silence_option = st.checkbox(
            "Trim long silences from reference", 
            value=True,
            help="Remove silent portions from the beginning and end"
        )
    with col2:
        trim_sensitivity = st.slider(
            "Trim sensitivity (dB)", 
            min_value=20, 
            max_value=40, 
            value=28,
            help="Higher values remove more quiet sounds"
        )
    
    if uploaded_file:
        try:
            file_bytes = uploaded_file.read()
            with st.spinner("Preprocessing uploaded voice..."):
                processed_path = preprocess_audio_file(
                    file_bytes, 
                    do_trim=trim_silence_option, 
                    trim_db=trim_sensitivity
                )
                
                reference_name = os.path.basename(processed_path)
                st.success(f"✅ Prepared reference: {reference_name}")
                
                # Display audio player
                st.audio(processed_path)
                
                # Show audio duration info
                audio_data, sample_rate = librosa.load(processed_path, sr=None, mono=True)
                duration = len(audio_data) / sample_rate if sample_rate else 0.0
                
                if duration < 8:
                    st.info("ℹ️ Reference is quite short (<8s). Longer samples often produce better clones.")
                elif duration > 60:
                    st.info("ℹ️ Reference is long (>60s). 20–30s usually works optimally.")
                
                # Update session state
                st.session_state.speaker_path = processed_path
                st.session_state.ref_display_name = reference_name
                st.session_state.active_voice = reference_name
                st.session_state.recording_processed = False
                
        except Exception as e:
            st.error(f"❌ Upload processing failed: {str(e)}")
    

def handle_voice_gallery():
    """Handle voice selection from the saved gallery."""
    
    existing_voices = get_voice_gallery()
    
    if existing_voices:
        st.markdown("**Available Voices** - Click 'Set Active' to use a voice for generation")
        
        st.markdown("---")
        create_voice_gallery_management(existing_voices)
        
    else:
        st.warning("📁 No saved voices found. Upload a voice to get started.")
    


def create_voice_gallery_management(existing_voices: List[str]):
    """Create the voice gallery management interface."""
    st.subheader("🎵 Voice Gallery")
    
    # Batch delete controls
    batch_col1, batch_col2 = st.columns([3, 1])
    with batch_col1:
        st.markdown("**Batch Operations** (optional)")
        selected_for_deletion = st.multiselect(
            "Select voices for batch deletion",
            options=existing_voices,
            key="batch_select",
            help="Select multiple voices to delete at once"
        )
        st.session_state.batch_delete = selected_for_deletion
        
    with batch_col2:
        if st.session_state.batch_delete:
            if not st.session_state.confirm_batch_delete:
                if st.button("🗑️ Delete Selected", use_container_width=True):
                    st.session_state.confirm_batch_delete = True
                    st.rerun()
            else:
                st.warning(f"⚠️ Delete {len(st.session_state.batch_delete)} files?")
                if st.button("✅ Confirm Delete", use_container_width=True):
                    deleted_count = 0
                    for filename in list(st.session_state.batch_delete):
                        if delete_voice_file(filename):
                            deleted_count += 1
                    
                    st.session_state.batch_delete = []
                    st.session_state.confirm_batch_delete = False
                    st.success(f"✅ Deleted {deleted_count} files")
                    st.rerun()
                    
                if st.button("❌ Cancel", use_container_width=True):
                    st.session_state.confirm_batch_delete = False
                    st.rerun()
        else:
            st.info("No selections")

    # Individual voice management
    st.markdown("**Individual Voice Controls**")
    for voice_filename in existing_voices:
        voice_path = os.path.join(VOICES_DIR, voice_filename)
        is_active = voice_filename == st.session_state.get("active_voice")
        
        # Voice name with active indicator
        if is_active:
            st.markdown(f"**✅ {voice_filename} (Active)**")
        else:
            st.markdown(f"🎵 {voice_filename}")
        
        # Controls layout
        control_cols = st.columns([3, 1, 1])
        
        with control_cols[0]:
            st.audio(voice_path)
            
        with control_cols[1]:
            if not is_active:
                if st.button("🎯 Set Active", key=f"activate_{voice_filename}"):
                    st.session_state.speaker_path = voice_path
                    st.session_state.ref_display_name = voice_filename
                    st.session_state.active_voice = voice_filename
                    st.session_state.recording_processed = False  # Reset recording flag
                    st.success(f"✅ Activated {voice_filename}")
                    st.rerun()
            else:
                st.success("✅ Active")
                
        with control_cols[2]:
            # Delete confirmation flow
            if st.session_state.pending_delete == voice_filename:
                confirm_col1, confirm_col2 = st.columns([1, 1])
                with confirm_col1:
                    if st.button("✅", key=f"confirm_del_{voice_filename}"):
                        if delete_voice_file(voice_filename):
                            st.success(f"Deleted {voice_filename}")
                        st.session_state.pending_delete = None
                        st.rerun()
                with confirm_col2:
                    if st.button("❌", key=f"cancel_del_{voice_filename}"):
                        st.session_state.pending_delete = None
                        st.rerun()
            else:
                if st.button("🗑️", key=f"delete_{voice_filename}"):
                    st.session_state.pending_delete = voice_filename
                    st.rerun()
        
        st.markdown("---")

# =============================================================================
# SPEECH GENERATION INTERFACE
# =============================================================================

def create_generation_interface(settings: Dict[str, Any]):
    """Create the speech generation interface."""
    st.markdown("### 🎙️ Generate Speech")

    # Generation controls
    control_col1, control_col2 = st.columns([1, 1])
    
    with control_col1:
        generation_disabled = (
            not st.session_state.get("speaker_path") or 
            not st.text_area_value.strip()
        )
        
        generate_clicked = st.button(
            "🎬 Generate Voice", 
            type="primary",
            use_container_width=True,
            disabled=generation_disabled,
            help="Generate speech using the selected reference voice"
        )
        
    with control_col2:
        if st.button("♻️ Reset Interface", use_container_width=True):
            # Reset relevant session state
            reset_keys = [
                "speaker_path", "ref_display_name", "recorded_b64",
                "recording_processed", "active_voice"
            ]
            for key in reset_keys:
                st.session_state[key] = None
            st.rerun()

    # Handle generation
    if generate_clicked and st.session_state.speaker_path:
        handle_speech_generation(settings)

    # Latest result with fine-tune controls (persists across reruns)
    render_result_editor()


def handle_speech_generation(settings: Dict[str, Any]):
    """Handle the speech generation process."""
    start_time = time.time()
    
    with st.spinner("🎭 Synthesizing speech..."):
        try:
            # Load TTS model
            tts_model = load_tts_model()
            
            # Generate speech
            output_wav = synthesize_speech(
                tts_model=tts_model,
                text=st.text_area_value.strip(),
                speaker_wav_path=st.session_state.speaker_path,
                language=settings["language"],
                accent=settings["accent"],
                speed=settings["pace"],
            )

            final_wav = apply_post_processing(
                output_wav, settings["bass_db"], settings["clarity"],
                settings["normalize_output"]
            )

            # Save generation metadata
            metadata_extras = {
                "device": DEVICE,
                "normalized": settings["normalize_output"],
                "pace": settings["pace"],
                "bass_db": settings["bass_db"],
                "clarity": settings["clarity"],
                "tempo": 1.0,
            }

            meta_path = save_generation_metadata(
                output_wav_path=final_wav,
                text=st.text_area_value.strip(),
                language=settings["language"],
                style=settings["accent"],
                reference_name=st.session_state.ref_display_name,
                extras=metadata_extras
            )

            # Keep the raw (unprocessed) audio so the fine-tune panel can
            # re-apply bass / clarity / loudness / tempo without regenerating.
            st.session_state.last_gen = {
                "id": uuid.uuid4().hex[:8],
                "raw": output_wav,
                "meta_path": meta_path,
                "seconds": time.time() - start_time,
                "bass_db": settings["bass_db"],
                "clarity": settings["clarity"],
                "normalize": settings["normalize_output"],
            }

        except Exception as e:
            st.error(f"❌ Generation failed: {str(e)}")


def update_generation_metadata(meta_path: str, wav_path: str,
                               extras_update: Dict[str, Any]) -> None:
    """Point a saved generation's metadata at the tuned audio and its settings."""
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        metadata["wav"] = os.path.basename(wav_path)
        metadata.setdefault("extras", {}).update(extras_update)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Warning: could not update metadata: {e}")


def render_result_editor():
    """Show the latest generation with live post-generation fine-tuning controls."""
    gen = st.session_state.get("last_gen")
    if not gen or not os.path.exists(gen["raw"]):
        return

    gid = gen["id"]
    if gen["seconds"] > 0:
        st.success(f"✅ Generation completed in {gen['seconds']:.1f} seconds")
    else:
        st.info("🎚️ Editing a saved generation. Tuned audio replaces its entry in Recent Generations.")

    with st.expander("🎚️ Fine-tune this voice (instant, no regeneration)", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            bass_db = st.slider(
                "Bass boost (dB)", 0.0, 12.0, float(gen["bass_db"]), 0.5,
                key=f"tune_bass_{gid}",
            )
            tempo = st.slider(
                "Pace adjust (×)", 0.8, 1.25, 1.0, 0.05, key=f"tune_tempo_{gid}",
                help="Speeds up or slows down the finished audio (pitch is kept). "
                     "Small changes sound clean; for big changes use Pace in the "
                     "sidebar and regenerate.",
            )
        with col2:
            clarity = st.slider(
                "Voice clarity", 0.0, 1.0, float(gen["clarity"]), 0.1,
                key=f"tune_clarity_{gid}",
            )
            normalize = st.checkbox(
                "Normalize loudness", bool(gen["normalize"]),
                key=f"tune_norm_{gid}",
            )

    tuned_wav = apply_post_processing(
        gen["raw"], bass_db, clarity, normalize, tempo=tempo
    )
    update_generation_metadata(
        gen["meta_path"], tuned_wav,
        {"bass_db": bass_db, "clarity": clarity, "normalized": normalize,
         "tempo": tempo},
    )
    display_generation_results(tuned_wav)

def display_generation_results(wav_path: str):
    """Display the generated audio results with download options."""
    result_col1, result_col2 = st.columns(2)
    
    with result_col1:
        st.markdown("**🎵 WAV Audio**")
        st.audio(wav_path, format="audio/wav")
        
        with open(wav_path, "rb") as wav_file:
            st.download_button(
                "⬇️ Download WAV",
                data=wav_file.read(),
                file_name=os.path.basename(wav_path),
                mime="audio/wav",
                key=f"download_wav_{os.path.basename(wav_path)}"  # Added _wav prefix
            )

    
    with result_col2:
        st.markdown("**🎵 MP3 Audio**")
        try:
            mp3_path = convert_wav_to_mp3(wav_path)
            st.audio(mp3_path, format="audio/mpeg")
            
            with open(mp3_path, "rb") as mp3_file:
                st.download_button(
                    "⬇️ Download MP3",
                    data=mp3_file.read(),
                    file_name=os.path.basename(mp3_path),
                    mime="audio/mpeg",
                    key=f"download_mp3_{os.path.basename(wav_path)}"  # Added _mp3 prefix
                )
        except Exception as e:
            st.warning(f"⚠️ MP3 conversion unavailable: {str(e)}")

# =============================================================================
# RECENT GENERATIONS GALLERY
# =============================================================================

def create_recent_generations_gallery():
    """Create the recent generations gallery interface."""
    st.markdown("### 📁 Recent Generations")
    
    recent_metadata = load_recent_metadata(RECENTS_LIMIT)
    
    if not recent_metadata:
        st.info("🎭 No generations yet. Create your first voice clone to see it here!")
        return
    
    for metadata in recent_metadata:
        create_generation_entry(metadata)


def create_generation_entry(metadata: Dict[str, Any]):
    """Create a single generation entry in the gallery."""
    # Format creation time
    created_time = metadata.get('created', 'Unknown')
    language = metadata.get('language', 'Unknown')
    style = metadata.get('style', 'Unknown')
    reference = metadata.get('reference', 'Unknown')
    
    # Create expandable entry
    with st.expander(
        f"🕒 {created_time} • {language} • {style} • ref: {reference}"
    ):
        wav_filename = metadata.get("wav", "")
        wav_path = os.path.join(OUTPUTS_DIR, wav_filename)
        
        entry_cols = st.columns([2, 1])
        
        with entry_cols[0]:
            st.markdown("**Audio Preview**")
            if os.path.exists(wav_path):
                st.audio(wav_path)
                
                # Display generation text (truncated)
                generation_text = metadata.get("text", "")
                if generation_text:
                    display_text = (
                        generation_text[:200] + "..." 
                        if len(generation_text) > 200 
                        else generation_text
                    )
                    st.markdown(f"**Text:** {display_text}")
            else:
                st.error("⚠️ Original audio file not found")
        
        with entry_cols[1]:
            # Download button
            if os.path.exists(wav_path):
                with open(wav_path, "rb") as audio_file:
                    st.download_button(
                        label="⬇️ Download WAV",
                        data=audio_file.read(),
                        file_name=wav_filename,
                        mime="audio/wav",
                        use_container_width=True
                    )
            
            # Re-synthesis button
            if st.button(
                "🔁 Re-synthesize", 
                key=f"resynth_{metadata.get('id', 'unknown')}",
                help="Generate again with the same settings"
            ):
                handle_resynthesis(metadata)

            # Load this generation into the fine-tune panel
            if st.button(
                "🎚️ Fine-tune",
                key=f"tune_{metadata.get('id', 'unknown')}",
                help="Adjust bass, clarity, pace and loudness without regenerating",
            ):
                load_generation_for_tuning(metadata)


def load_generation_for_tuning(metadata: Dict[str, Any]) -> None:
    """Load a saved generation into the fine-tune panel (Generate Speech section)."""
    wav_name = metadata.get("wav", "")
    raw_name = wav_name[:-4] if wav_name.endswith(".wav") else wav_name
    # Strip processing suffixes to find the original, unprocessed audio
    stripped = True
    while stripped:
        stripped = False
        for suffix in ("_final", "_norm", "_fx"):
            if raw_name.endswith(suffix):
                raw_name = raw_name[: -len(suffix)]
                stripped = True
    raw_path = os.path.join(OUTPUTS_DIR, raw_name + ".wav")
    meta_path = os.path.join(META_DIR, f"{metadata.get('id', '')}.json")

    if not os.path.exists(raw_path):
        st.error("❌ The original unprocessed audio for this generation is missing.")
        return
    if not os.path.exists(meta_path):
        meta_path = save_generation_metadata(
            output_wav_path=raw_path,
            text=metadata.get("text", ""),
            language=metadata.get("language", "en"),
            style=metadata.get("style", DEFAULT_ACCENT),
            reference_name=metadata.get("reference"),
            extras=metadata.get("extras", {}),
        )

    extras = metadata.get("extras", {})
    st.session_state.last_gen = {
        "id": uuid.uuid4().hex[:8],
        "raw": raw_path,
        "meta_path": meta_path,
        "seconds": 0.0,
        "bass_db": float(extras.get("bass_db", 0.0)),
        "clarity": float(extras.get("clarity", 0.0)),
        "normalize": bool(extras.get("normalized", True)),
    }
    st.rerun()


def handle_resynthesis(metadata: Dict[str, Any]):
    """Handle re-synthesis of a previous generation."""
    try:
        reference_name = metadata.get("reference")
        if not reference_name:
            st.error("❌ No reference voice information found")
            return
            
        reference_path = os.path.join(VOICES_DIR, reference_name)
        if not os.path.exists(reference_path):
            st.error(f"❌ Reference voice '{reference_name}' not found in gallery")
            return
        
        # Load TTS model and re-synthesize
        tts_model = load_tts_model()
        extras = metadata.get("extras", {})
        
        new_output = synthesize_speech(
            tts_model=tts_model,
            text=metadata.get("text", ""),
            speaker_wav_path=reference_path,
            language=metadata.get("language", "en"),
            accent=metadata.get("style", DEFAULT_ACCENT),
            speed=extras.get("pace", 1.0),
        )

        # Re-apply the same enhancements that were used originally
        final_output = apply_post_processing(
            new_output,
            extras.get("bass_db", 0.0),
            extras.get("clarity", 0.0),
            extras.get("normalized", False),
            tempo=extras.get("tempo", 1.0),
        )

        # Save new metadata
        save_generation_metadata(
            output_wav_path=final_output,
            text=metadata.get("text", ""),
            language=metadata.get("language", "en"),
            style=metadata.get("style", DEFAULT_ACCENT),
            reference_name=reference_name,
            extras=extras
        )
        
        st.success("✅ Re-synthesis completed!")
        st.audio(final_output)
        
    except Exception as e:
        st.error(f"❌ Re-synthesis failed: {str(e)}")

# =============================================================================
# HELP AND TIPS SECTION
# =============================================================================

def create_tips_section():
    """Create the tips and help section."""
    with st.expander("💡 Tips for Best Results"):
        st.markdown("""
        **🎯 For Natural-Sounding Voice Clones:**

        **1. Reference Audio Quality**
        - Use 20-30 seconds of clean, single-speaker audio
        - Record in a quiet environment with minimal background noise
        - Ensure consistent volume and clear pronunciation
        - Use a quality microphone if possible

        **2. Text Input Best Practices**
        - Use proper punctuation (periods, commas, question marks)
        - Break very long sentences into shorter, natural phrases
        - Use contractions and natural language ("don't" vs "do not")
        - Match the style of your reference audio (formal vs casual)

        **3. Optimal Settings**
        - **Accent / slang:** XTTS copies the accent of your reference clip. Use a clean
          20-30s clip in the accent you want, and keep the *Indian English* preset
          so generation stays close to it
        - Adjust **pace** between 0.9-1.1 for natural speech
        - **Bass boost** adds warmth (try 2-4 dB); **Voice clarity** adds crispness

        **4. Reference Speech Guidelines**
        - Use reference audio with similar emotion to desired output
        - Match speaking style (conversational, narrative, etc.)
        - Ensure clear articulation and consistent pacing
        - Avoid background music or multiple speakers

        **5. Troubleshooting**
        - If output sounds robotic, try a longer reference sample
        - If the accent drifts American, use the Indian English preset and a longer, cleaner reference
        - For muddy audio, raise Voice clarity; for thin audio, raise Bass boost
        - MP3 export requires FFmpeg installation
        """)

# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
    """Main application function."""
    # Application header
    st.title("🗣️ AI Voice Cloner")
    st.caption(
        "Powered by Coqui XTTS v2 • Upload 20-30 seconds of clean reference speech for best results"
    )

    # Text input section
    with st.container(border=True):
        st.markdown("### 📝 Text to Synthesize")
    
        # Use a global text area that persists across reruns
        if "text_input" not in st.session_state:
            st.session_state.text_input = (
                "Hello! This is my cloned voice running from a Streamlit web application. "
                "The voice should sound natural and expressive with proper intonation."
            )
    
        text_input = st.text_area(
            label="Enter the text you want to convert to speech",
            value=st.session_state.text_input,
            height=120,
            label_visibility="collapsed",
            help="Enter clear, well-punctuated text for best results. Avoid extremely long sentences.",
            key="text_area"
        )
    
        # Store text area value globally for access in other functions
        st.text_area_value = text_input
        st.session_state.text_input = text_input
    
    st.markdown("---")

    # Get sidebar settings
    settings = create_sidebar()

    # Voice selection interface
    create_voice_selection_interface()
    st.markdown("---")

    # Speech generation interface
    create_generation_interface(settings)
    st.markdown("---")

    # Recent generations gallery
    create_recent_generations_gallery()
    st.markdown("---")

    # Tips and help
    create_tips_section()


# Run the application
if __name__ == "__main__":
    main()
