import io
import json
import os
import pickle
import re
import logging
import base64
import hashlib
import hmac
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from math import gcd, log
from pathlib import Path
from typing import Optional
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import wavfile
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

try:
    import websocket
except Exception:  # pragma: no cover - optional dependency
    websocket = None

BASE_DIR = Path(__file__).resolve().parent
LOGGER = logging.getLogger(__name__)


def _read_env_file(path):
    values = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        values[key] = value
    return values


_ENV_FILE_VALUES = _read_env_file(BASE_DIR / ".env")


def _get_env(name, default=""):
    return os.environ.get(name, _ENV_FILE_VALUES.get(name, default))


VOICE_DATASETS = {
    "aliyun": {
        "train": BASE_DIR / "voice_features_dataset/ALiYun/ALiYun_train_asr.csv",
        "test": BASE_DIR / "voice_features_dataset/ALiYun/ALiYun_test_asr.csv",
    },
    "tencent": {
        "train": BASE_DIR / "voice_features_dataset/Tencent/Tencent_train_asr.csv",
        "test": BASE_DIR / "voice_features_dataset/Tencent/Tencent_test_asr.csv",
    },
    "xunfei": {
        "train": BASE_DIR / "voice_features_dataset/Xunfei/xunfei_train_asr.csv",
        "test": BASE_DIR / "voice_features_dataset/Xunfei/xunfei_test_asr.csv",
    },
}

VOICE_ID_COLUMN = "id"
VOICE_TARGET_COLUMN = "ad"
VOICE_TARGET_SR = 16000
VOICE_PROBABILITY_THRESHOLD = 0.5
VOICE_POSITIVE_LABEL_THRESHOLD = 0.6
VOICE_PRIMARY_PROVIDER = _get_env("VOICE_PRIMARY_PROVIDER", "xunfei").strip().lower()
VOICE_DROP_COLUMNS = {VOICE_ID_COLUMN, VOICE_TARGET_COLUMN, "CTP_MFCC", "CTP_TF-IDF"}
VOICE_OPTIONAL_FORM_COLUMNS = ["age", "sex", "mmse"]
# Deployed high-accuracy model contract (Xunfei TOP-15 feature set).
VOICE_MODEL_FEATURE_COLUMNS = [
    "mmse",
    "CTP_adv_ratio",
    "CTP_noun_ratio",
    "CTP_RST(-/s)",
    "CTP_Voiced Rate(1/s)",
    "CTP_Noun No Phrase Rate",
    "CTP_HS",
    "CTP_Word Rate(-/s)",
    "CTP_Pronouns_ratio",
    "CTP_unique_IU_efficiency",
    "CTP_num_unique_IU",
    "CTP_keyword_to_non_keyword_ratio",
    "CTP_verb_num",
    "CTP_total_IU_density",
    "CTP_num_unique_keywords",
]
VOICE_MODEL_REQUIRED_COLUMNS = list(VOICE_MODEL_FEATURE_COLUMNS)
VOICE_PROBABILITY_FLOOR = 0.35
VOICE_PROBABILITY_CEILING = 0.65
VOICE_MIN_RELIABILITY_FOR_DECISION = 0.22
VOICE_MAX_OUTLIER_RATE_FOR_DECISION = 0.55
VOICE_MIN_DURATION_SECONDS = 8.0
VOICE_RECOMMENDED_DURATION_SECONDS = 20.0
VOICE_MIN_TRANSCRIPT_WORDS = 8
VOICE_GATE_ENABLED = _get_env("VOICE_GATE_ENABLED", "1").strip().lower() in {"1", "true", "yes", "on"}
# Data-driven defaults (estimated from all provider train+test splits):
# duration 5th/95th ~= 29s / 137s, voiced_seconds 5th ~= 6.15s, word_count 5th ~= 21.35
VOICE_GATE_MIN_DURATION_SECONDS = float(_get_env("VOICE_GATE_MIN_DURATION_SECONDS", "29"))
VOICE_GATE_MAX_DURATION_SECONDS = float(_get_env("VOICE_GATE_MAX_DURATION_SECONDS", "137"))
VOICE_GATE_MIN_VOICED_SECONDS = float(_get_env("VOICE_GATE_MIN_VOICED_SECONDS", "6"))
VOICE_GATE_MIN_TRANSCRIPT_WORDS = int(_get_env("VOICE_GATE_MIN_TRANSCRIPT_WORDS", "21"))
VOICE_GATE_MIN_SNR_DB = float(_get_env("VOICE_GATE_MIN_SNR_DB", "8.0"))
VOICE_GATE_MAX_CLIPPING_RATIO = float(_get_env("VOICE_GATE_MAX_CLIPPING_RATIO", "0.03"))
VOICE_GATE_MAX_SILENCE_RATIO = float(_get_env("VOICE_GATE_MAX_SILENCE_RATIO", "0.80"))
VOICE_GATE_REQUIRE_TRANSCRIPT = _get_env("VOICE_GATE_REQUIRE_TRANSCRIPT", "1").strip().lower() in {"1", "true", "yes", "on"}
VOICE_GATE_REQUIRE_MMSE = _get_env("VOICE_GATE_REQUIRE_MMSE", "1").strip().lower() in {"1", "true", "yes", "on"}
VOICE_GATE_AGE_MIN = float(_get_env("VOICE_GATE_AGE_MIN", "50"))
VOICE_GATE_AGE_MAX = float(_get_env("VOICE_GATE_AGE_MAX", "79"))
VOICE_GATE_MMSE_MIN = float(_get_env("VOICE_GATE_MMSE_MIN", "1"))
VOICE_GATE_MMSE_MAX = float(_get_env("VOICE_GATE_MMSE_MAX", "30"))
XF_APP_ID = _get_env("XF_APP_ID", "").strip()
XF_API_KEY = _get_env("XF_API_KEY", "").strip()
XF_API_SECRET = _get_env("XF_API_SECRET", "").strip()
XF_UPLOAD_URL = _get_env(
    "XF_UPLOAD_URL",
    "https://sgw-gp.xf-yun.com/api/v1/spost",
).strip()
XF_CREATE_URL = _get_env(
    "XF_CREATE_URL",
    "https://ost-api-sg.xf-yun.com/v2/ost/create",
).strip()
XF_QUERY_URL = _get_env(
    "XF_QUERY_URL",
    "https://ost-api-sg.xf-yun.com/v2/ost/query",
).strip()
XF_TASK_TYPE = _get_env("XF_TASK_TYPE", "iflyrec_voice_cn_10m_ed").strip()
XF_UPLOAD_QUERY = {"get_link": "true", "link_ttl": "3600", "split_host": "true"}
XF_POLL_TIMEOUT_SECONDS = float(_get_env("XF_POLL_TIMEOUT_SECONDS", "120"))
XF_POLL_INTERVAL_SECONDS = float(_get_env("XF_POLL_INTERVAL_SECONDS", "2.5"))
XF_MAX_SMALL_UPLOAD_BYTES = 30 * 1024 * 1024
XF_TRANSCRIBE_MODE = _get_env("XF_TRANSCRIBE_MODE", "iat_ws").strip().lower()
XF_IAT_WS_URL = _get_env("XF_IAT_WS_URL", "ws://iat-api-sg.xf-yun.com/v2/iat").strip()
XF_IAT_LANGUAGE = _get_env("XF_IAT_LANGUAGE", "en_us").strip()
XF_IAT_DOMAIN = _get_env("XF_IAT_DOMAIN", "iat").strip()
XF_IAT_ACCENT = _get_env("XF_IAT_ACCENT", "mandarin").strip()
VOICE_DEBUG_FEATURES = _get_env("VOICE_DEBUG_FEATURES", "1").strip().lower() in {"1", "true", "yes", "on"}

FUNCTION_WORDS = {
    "a", "an", "the", "and", "or", "but", "if", "while", "because", "although", "since", "unless",
    "until", "than", "that", "which", "who", "whom", "whose", "this", "these", "those", "in", "on",
    "at", "to", "for", "from", "of", "with", "by", "about", "over", "under", "after", "before",
    "during", "through", "between", "into", "onto", "across", "around", "against", "as", "it", "its",
    "is", "am", "are", "was", "were", "be", "been", "being", "do", "does", "did", "have", "has", "had",
    "can", "could", "will", "would", "shall", "should", "may", "might", "must", "i", "you", "he", "she",
    "we", "they", "me", "him", "her", "us", "them", "my", "your", "our", "their", "mine", "yours",
    "ours", "theirs",
}
ARTICLES = {"a", "an", "the"}
PREPOSITIONS = {
    "in", "on", "at", "to", "for", "from", "of", "with", "by", "about", "over", "under", "after", "before",
    "during", "through", "between", "into", "onto", "across", "around", "against", "without", "within",
    "inside", "outside", "above", "below", "behind", "beside", "near", "beneath",
}
PRONOUNS = {
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them", "my", "your", "our",
    "their", "mine", "yours", "ours", "theirs", "this", "that", "these", "those", "someone", "anyone",
}
CONJUNCTIONS = {"and", "or", "but", "because", "while", "though", "although", "since", "so", "if", "when"}
INTERJECTIONS = {"oh", "ah", "wow", "hey", "um", "uh", "hmm", "oops"}
FILLER_WORDS = {
    "um", "umm", "uh", "uhh", "erm", "ah", "hmm", "huh", "mm",
    "like", "you", "know",
}
CONFUSION_WORDS = {"huh", "what", "sorry", "pardon", "maybe", "not", "forget", "forgot", "confused"}
DISCOURSE_MARKERS = {
    "and", "but", "so", "then", "because", "while", "after", "before", "first", "next", "finally", "however",
}
COMMON_VERBS = {
    "is", "am", "are", "was", "were", "be", "been", "being", "do", "does", "did", "done", "have", "has",
    "had", "go", "goes", "went", "gone", "make", "makes", "made", "see", "sees", "saw", "seen", "say",
    "says", "said", "come", "comes", "came", "coming", "look", "looks", "looked", "looking", "take",
    "takes", "took", "taken", "put", "puts", "putting", "sit", "sits", "sat", "standing", "stand", "stands",
    "standing", "walk", "walks", "walked", "walking", "talk", "talks", "talked", "talking", "eat", "eats",
    "ate", "eating", "fall", "falls", "fell", "falling", "wash", "washes", "washing", "dry", "dries",
    "reach", "reaches", "reaching", "climb", "climbs", "climbing", "grab", "grabs", "grabbing",
    "help", "helps", "helping", "spill", "spills", "spilling", "overflow", "overflows", "overflowing",
    "tilt", "tilts", "tilting", "balance", "balances", "balancing", "slip", "slips", "slipping",
    "notice", "notices", "noticing",
}
COMMON_ADJECTIVES = {
    "little", "small", "big", "old", "young", "wet", "dry", "happy", "sad", "good", "bad", "empty", "full",
    "open", "closed", "clean", "dirty",
    "unsafe", "dangerous", "careless", "messy", "tippy", "tilted",
}
COMMON_ADVERBS = {
    "very", "really", "slowly", "quickly", "carefully", "probably", "maybe", "quite", "just",
    "almost", "nearly", "barely", "suddenly", "quietly",
}
COOKIE_THEFT_KEYWORDS = {
    "boy", "girl", "mother", "woman", "cookie", "cookies", "jar", "stool", "sink", "water", "kitchen",
    "window", "dish", "dishes", "plate", "cabinet", "cupboard", "curtain", "floor", "reach", "fall", "wash",
    "overflow", "faucet", "tap", "counter", "ladder", "chair", "step", "steps", "puddle", "spill",
    "towel", "apron", "children", "kids", "son", "daughter", "outside", "garden", "yard", "house",
    "open", "door", "shelf", "top", "unsafe", "tilt", "tilting", "slip",
}

VOICE_PIPELINE = None
VOICE_PIPELINE_ERROR = None
VOICE_ENSEMBLE_PATH = BASE_DIR / "voice_xgb_ensemble.pkl"


@dataclass
class TranscriptResult:
    text: str
    source: str
    warnings: list[str]
    tokens: list[str]
    pos_tags: list[str]
    confidence: float


def clamp(value, lower, upper):
    return max(lower, min(upper, value))


def frame_audio(audio, frame_length, hop_length):
    if len(audio) == 0:
        return np.zeros((0, frame_length), dtype=np.float32)
    if len(audio) < frame_length:
        audio = np.pad(audio, (0, frame_length - len(audio)))
    starts = range(0, len(audio) - frame_length + 1, hop_length)
    frames = [audio[start : start + frame_length] for start in starts]
    if not frames:
        frames = [audio[:frame_length]]
    return np.asarray(frames, dtype=np.float32)


def mask_to_sample_bounds(mask, frame_length, hop_length, sample_count):
    if mask.size == 0 or not np.any(mask):
        return 0, sample_count
    indices = np.flatnonzero(mask)
    start = max(0, int(indices[0] * hop_length))
    end = min(sample_count, int(indices[-1] * hop_length + frame_length))
    return start, end


def contiguous_run_lengths(mask, hop_seconds):
    runs = []
    run = 0
    for value in mask:
        if value:
            run += 1
        elif run:
            runs.append(run * hop_seconds)
            run = 0
    if run:
        runs.append(run * hop_seconds)
    return runs


def load_wav_audio(raw_bytes):
    try:
        sample_rate, audio = wavfile.read(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise ValueError("Upload a PCM WAV file for voice analysis.") from exc

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if np.issubdtype(audio.dtype, np.integer):
        max_value = max(abs(np.iinfo(audio.dtype).min), np.iinfo(audio.dtype).max)
        audio = audio.astype(np.float32) / max_value
    else:
        audio = audio.astype(np.float32)
        peak = np.max(np.abs(audio)) or 1.0
        if peak > 1.5:
            audio = audio / peak

    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    return int(sample_rate), audio


def preprocess_audio(raw_bytes):
    sample_rate, audio = load_wav_audio(raw_bytes)
    if audio.size == 0:
        raise ValueError("The uploaded WAV file is empty.")

    audio = audio - np.mean(audio)

    if sample_rate != VOICE_TARGET_SR:
        common_divisor = gcd(sample_rate, VOICE_TARGET_SR)
        audio = signal.resample_poly(audio, VOICE_TARGET_SR // common_divisor, sample_rate // common_divisor)
        sample_rate = VOICE_TARGET_SR

    if len(audio) > 128:
        b, a = signal.butter(4, 60 / (sample_rate / 2), btype="highpass")
        audio = signal.filtfilt(b, a, audio)

    if len(audio) > 31:
        audio = signal.wiener(audio, mysize=31)

    noise_floor = float(np.percentile(np.abs(audio), 20))
    audio = np.sign(audio) * np.maximum(np.abs(audio) - noise_floor * 0.8, 0.0)

    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = audio / peak

    frame_length = max(400, int(sample_rate * 0.025))
    hop_length = max(160, int(sample_rate * 0.01))
    frames = frame_audio(audio, frame_length, hop_length)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-10)
    threshold = max(float(np.percentile(rms, 35) * 1.25), float(rms.max() * 0.12), 1e-4)
    voiced_mask = rms > threshold
    if np.any(voiced_mask):
        smoothed = np.convolve(voiced_mask.astype(np.float32), np.ones(7, dtype=np.float32), mode="same") >= 2
        start, end = mask_to_sample_bounds(smoothed, frame_length, hop_length, len(audio))
        audio = audio[start:end]

    if len(audio) < int(sample_rate * 0.4):
        raise ValueError("Please upload a longer speech sample. Around 8-45 seconds of natural speech works best.")

    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = audio / peak

    return sample_rate, audio.astype(np.float32)


def estimate_pitch_track(frames, voiced_mask, sample_rate):
    pitches = []
    if frames.size == 0:
        return np.asarray(pitches, dtype=np.float32)

    min_lag = max(1, int(sample_rate / 400))
    max_lag = min(frames.shape[1] - 1, int(sample_rate / 50))
    window = np.hanning(frames.shape[1]).astype(np.float32)

    for frame, is_voiced in zip(frames, voiced_mask):
        if not is_voiced:
            continue
        centered = (frame - frame.mean()) * window
        if np.max(np.abs(centered)) < 1e-4:
            continue
        autocorr = signal.correlate(centered, centered, mode="full")
        autocorr = autocorr[autocorr.size // 2 :]
        if max_lag <= min_lag or autocorr.size <= max_lag:
            continue
        search = autocorr[min_lag : max_lag + 1]
        lag = int(np.argmax(search)) + min_lag
        peak = float(autocorr[lag])
        reference = float(autocorr[0]) + 1e-8
        if peak / reference < 0.30:
            continue
        pitches.append(sample_rate / lag)

    return np.asarray(pitches, dtype=np.float32)


def extract_audio_feature_values(sample_rate, audio):
    frame_length = max(400, int(sample_rate * 0.025))
    hop_length = max(160, int(sample_rate * 0.01))
    hop_seconds = hop_length / sample_rate
    total_duration = len(audio) / sample_rate

    frames = frame_audio(audio, frame_length, hop_length)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-10)
    intensity_db = 20 * np.log10(rms + 1e-8)
    zcr = np.mean(np.abs(np.diff(np.signbit(frames), axis=1)), axis=1)

    voiced_threshold = max(float(np.percentile(rms, 40) * 1.15), float(rms.max() * 0.14), 1e-4)
    voiced_mask = (rms > voiced_threshold) & (zcr < 0.30)
    if not np.any(voiced_mask):
        voiced_mask = rms > max(float(rms.max() * 0.20), 1e-4)

    voiced_runs = contiguous_run_lengths(voiced_mask, hop_seconds)
    pause_runs = contiguous_run_lengths(~voiced_mask, hop_seconds)
    voiced_duration = float(np.sum(voiced_mask) * hop_seconds)
    pause_duration = max(0.0, total_duration - voiced_duration)
    silence_ratio = float(pause_duration / max(total_duration, 1e-6))
    clipped_ratio = float(np.mean(np.abs(audio) >= 0.985))
    noise_reference = np.percentile(rms, 20) if rms.size else 1e-6
    signal_reference = np.percentile(rms, 80) if rms.size else 1e-6
    snr_db = float(20 * np.log10((signal_reference + 1e-8) / (noise_reference + 1e-8)))

    pitch_track = estimate_pitch_track(frames, voiced_mask, sample_rate)
    if pitch_track.size:
        semitones = 12 * np.log2(np.maximum(pitch_track, 1e-4) / 55.0)
        f0_sd = float(np.std(semitones))
    else:
        f0_sd = 0.0

    voiced_intensity = intensity_db[voiced_mask] if np.any(voiced_mask) else intensity_db
    intensity_sd = float(np.std(voiced_intensity))
    dpi_ms = float(np.mean(pause_runs) * 1000) if pause_runs else 0.0

    envelope = signal.savgol_filter(intensity_db, 7, 2) if intensity_db.size >= 7 else intensity_db
    min_peak_distance = max(1, int(0.12 / hop_seconds))
    peaks, _ = signal.find_peaks(envelope, distance=min_peak_distance, prominence=0.75)
    rst = float(len(peaks) / max(total_duration, 1e-6))

    segment_lengths = np.asarray(voiced_runs + pause_runs, dtype=np.float32)
    if segment_lengths.size > 1 and segment_lengths.sum() > 0:
        distribution = segment_lengths / segment_lengths.sum()
        est = float(-np.sum(distribution * np.log2(distribution + 1e-8)) / np.log2(segment_lengths.size))
    else:
        est = 0.0

    voiced_rate = float(len(voiced_runs) / max(total_duration, 1e-6))
    hesitation_ratio = float(pause_duration / max(total_duration, 1e-6))
    energy_mean = float(np.mean(audio**2))

    feature_values = {
        "CTP_F0 SD(st)": f0_sd,
        "CTP_Intensity SD(dB)": intensity_sd,
        "CTP_DPI(ms)": dpi_ms,
        "CTP_RST(-/s)": rst,
        "CTP_EST": est,
        "CTP_Voiced Rate(1/s)": voiced_rate,
        "CTP_Hesitation Ratio": hesitation_ratio,
        "CTP_Energy Mean(Pa^2·s)": energy_mean,
    }

    diagnostics = {
        "sample_rate": sample_rate,
        "duration_seconds": total_duration,
        "voiced_seconds": voiced_duration,
        "pause_seconds": pause_duration,
        "silence_ratio": silence_ratio,
        "clipped_ratio": clipped_ratio,
        "snr_db": snr_db,
        "pitch_frames": int(pitch_track.size),
        "voiced_segments": len(voiced_runs),
        "pause_segments": len(pause_runs),
    }

    return feature_values, diagnostics


def coerce_optional_number(value):
    if value in (None, ""):
        return np.nan
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"Could not parse numeric form value: {value}") from exc


def _validate_voice_gate(diagnostics, metadata_features, transcript_word_count, transcript_text):
    if not VOICE_GATE_ENABLED:
        return

    failures = []
    duration = float(diagnostics.get("duration_seconds") or 0.0)
    voiced = float(diagnostics.get("voiced_seconds") or 0.0)
    snr_db = float(diagnostics.get("snr_db") or 0.0)
    clipped_ratio = float(diagnostics.get("clipped_ratio") or 0.0)
    silence_ratio = float(diagnostics.get("silence_ratio") or 1.0)

    if duration < VOICE_GATE_MIN_DURATION_SECONDS:
        failures.append(
            f"Recording is too short ({duration:.1f}s). Minimum required is {VOICE_GATE_MIN_DURATION_SECONDS:.0f}s."
        )
    if duration > VOICE_GATE_MAX_DURATION_SECONDS:
        failures.append(
            f"Recording is too long ({duration:.1f}s). Maximum allowed is {VOICE_GATE_MAX_DURATION_SECONDS:.0f}s."
        )
    if voiced < VOICE_GATE_MIN_VOICED_SECONDS:
        failures.append(
            f"Voiced speech is too short ({voiced:.1f}s). Minimum required is {VOICE_GATE_MIN_VOICED_SECONDS:.0f}s."
        )
    if snr_db < VOICE_GATE_MIN_SNR_DB:
        failures.append(
            f"Audio quality is too noisy (SNR {snr_db:.1f} dB). Minimum required is {VOICE_GATE_MIN_SNR_DB:.1f} dB."
        )
    if clipped_ratio > VOICE_GATE_MAX_CLIPPING_RATIO:
        failures.append(
            f"Audio clipping is too high ({clipped_ratio * 100:.1f}%). Keep recording input level lower and retry."
        )
    if silence_ratio > VOICE_GATE_MAX_SILENCE_RATIO:
        failures.append(
            f"Too much silence was detected ({silence_ratio * 100:.1f}%). Please speak continuously during the clip."
        )

    age = metadata_features.get("age")
    sex = metadata_features.get("sex")
    mmse = metadata_features.get("mmse")

    if age is None or pd.isna(age):
        failures.append("Age is required for voice screening.")
    elif not (VOICE_GATE_AGE_MIN <= float(age) <= VOICE_GATE_AGE_MAX):
        failures.append(
            f"Age must be between {VOICE_GATE_AGE_MIN:.0f} and {VOICE_GATE_AGE_MAX:.0f} for this voice model."
        )

    if sex is None or pd.isna(sex):
        failures.append("Sex is required for voice screening.")
    elif int(float(sex)) not in {0, 1}:
        failures.append("Sex must be coded as 0 (Male) or 1 (Female).")

    if VOICE_GATE_REQUIRE_MMSE:
        if mmse is None or pd.isna(mmse):
            failures.append("MMSE is required for voice screening.")
        elif not (VOICE_GATE_MMSE_MIN <= float(mmse) <= VOICE_GATE_MMSE_MAX):
            failures.append(
                f"MMSE must be between {VOICE_GATE_MMSE_MIN:.0f} and {VOICE_GATE_MMSE_MAX:.0f}."
            )

    if VOICE_GATE_REQUIRE_TRANSCRIPT:
        if not transcript_text:
            failures.append("Transcript is required. Please provide transcript or ensure ASR is available.")
        elif transcript_word_count < VOICE_GATE_MIN_TRANSCRIPT_WORDS:
            failures.append(
                f"Transcript is too short ({transcript_word_count} words). Minimum required is {VOICE_GATE_MIN_TRANSCRIPT_WORDS} words."
            )

    if failures:
        raise ValueError("Voice screening quality gate failed: " + " ".join(failures))


def _http_date_now():
    return datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")


def _json_dumps_compact(payload):
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _ws_auth_url(base_ws_url):
    parsed = urlparse(base_ws_url)
    host = parsed.netloc
    date = _http_date_now()
    path = parsed.path or "/"
    request_line = f"GET {path} HTTP/1.1"
    signature_origin = f"host: {host}\ndate: {date}\n{request_line}"
    signature_sha = hmac.new(
        XF_API_SECRET.encode("utf-8"),
        signature_origin.encode("utf-8"),
        hashlib.sha256,
    ).digest()
    signature = base64.b64encode(signature_sha).decode("utf-8")
    authorization_origin = (
        f'api_key="{XF_API_KEY}", algorithm="hmac-sha256", '
        f'headers="host date request-line", signature="{signature}"'
    )
    authorization = base64.b64encode(authorization_origin.encode("utf-8")).decode("utf-8")
    query = urlencode({"authorization": authorization, "date": date, "host": host})
    sep = "&" if parsed.query else "?"
    return f"{base_ws_url}{sep}{query}"


def _build_xf_signed_headers(url, method, body_bytes, content_type):
    parsed = urlparse(url)
    host = parsed.netloc
    date = _http_date_now()
    digest_hash = hashlib.sha256(body_bytes).digest()
    digest = f"SHA-256={base64.b64encode(digest_hash).decode('utf-8')}"

    request_line = f"{method.upper()} {parsed.path or '/'} HTTP/1.1"
    signature_origin = f"host: {host}\ndate: {date}\n{request_line}\ndigest: {digest}"
    signature_sha = hmac.new(
        XF_API_SECRET.encode("utf-8"),
        signature_origin.encode("utf-8"),
        hashlib.sha256,
    ).digest()
    signature = base64.b64encode(signature_sha).decode("utf-8")
    authorization = (
        f'api_key="{XF_API_KEY}", algorithm="hmac-sha256", '
        f'headers="host date request-line digest", signature="{signature}"'
    )

    return {
        "host": host,
        "date": date,
        "digest": digest,
        "authorization": authorization,
        "content-type": content_type,
    }


def _multipart_body(fields, files, boundary):
    boundary_bytes = boundary.encode("utf-8")
    chunks = []

    for key, value in fields.items():
        chunks.extend(
            [
                b"--" + boundary_bytes + b"\r\n",
                f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode("utf-8"),
                str(value).encode("utf-8"),
                b"\r\n",
            ]
        )

    for file_spec in files:
        chunks.extend(
            [
                b"--" + boundary_bytes + b"\r\n",
                (
                    f'Content-Disposition: form-data; name="{file_spec["field"]}"; '
                    f'filename="{file_spec["filename"]}"\r\n'
                ).encode("utf-8"),
                f'Content-Type: {file_spec["content_type"]}\r\n\r\n'.encode("utf-8"),
                file_spec["data"],
                b"\r\n",
            ]
        )

    chunks.append(b"--" + boundary_bytes + b"--\r\n")
    return b"".join(chunks)


def _xf_request_json(url, payload):
    body = _json_dumps_compact(payload)
    headers = _build_xf_signed_headers(url=url, method="POST", body_bytes=body, content_type="application/json")
    req = Request(url, data=body, headers=headers, method="POST")
    try:
        with urlopen(req, timeout=60) as response:
            response_bytes = response.read()
    except HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="ignore")
        except Exception:
            pass
        raise RuntimeError(f"Xunfei HTTP {exc.code} at {url}. {detail}".strip()) from exc
    if not response_bytes:
        return {}
    return json.loads(response_bytes.decode("utf-8", errors="ignore"))


def _xf_upload_small_file(raw_bytes):
    if len(raw_bytes) > XF_MAX_SMALL_UPLOAD_BYTES:
        raise ValueError("Audio file is larger than 30MB; chunked Xunfei upload is not yet enabled in this build.")

    request_id = f"voice-{uuid.uuid4().hex[:20]}"
    query = urlencode(XF_UPLOAD_QUERY)
    upload_url = f"{XF_UPLOAD_URL}?{query}"

    boundary = f"----xfboundary{uuid.uuid4().hex}"
    multipart = _multipart_body(
        fields={"app_id": XF_APP_ID, "request_id": request_id},
        files=[{"field": "data", "filename": "audio.wav", "content_type": "audio/wav", "data": raw_bytes}],
        boundary=boundary,
    )
    content_type = f"multipart/form-data; boundary={boundary}"
    headers = _build_xf_signed_headers(url=upload_url, method="POST", body_bytes=multipart, content_type=content_type)
    req = Request(upload_url, data=multipart, headers=headers, method="POST")
    try:
        with urlopen(req, timeout=120) as response:
            response_bytes = response.read()
    except HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="ignore")
        except Exception:
            pass
        raise RuntimeError(f"Xunfei upload HTTP {exc.code}. {detail}".strip()) from exc
    payload = json.loads(response_bytes.decode("utf-8", errors="ignore")) if response_bytes else {}
    if payload.get("code") != 0:
        raise RuntimeError(f"Xunfei upload failed: {payload}")

    link_path = ((payload.get("data") or {}).get("link_path") or "").strip()
    if not link_path:
        raise RuntimeError(f"Xunfei upload did not return link_path: {payload}")

    parsed_upload = urlparse(XF_UPLOAD_URL)
    return f"{parsed_upload.scheme}://{parsed_upload.netloc}{link_path}"


def _extract_text_from_xf_result(result_payload):
    lattice = result_payload.get("lattice") or []
    words = []
    token_items = []
    for segment in lattice:
        onebest = ((segment or {}).get("json_1best") or {}).get("st", {})
        rt_list = onebest.get("rt") or []
        for rt in rt_list:
            for ws in rt.get("ws") or []:
                for cw in ws.get("cw") or []:
                    token = (cw.get("w") or "").strip()
                    if token:
                        words.append(token)
                        token_items.append({"token": token, "wp": (cw.get("wp") or "").strip()})
    text = " ".join(words)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    cleaned = normalize_text(text)
    tokens = tokenize_text(cleaned)
    pos_tags = [_map_xf_wp_to_pos(item.get("wp"), item.get("token", "")) for item in token_items if item.get("token")]
    return {"text": cleaned, "tokens": tokens, "pos_tags": pos_tags}


def _extract_text_from_iat_payload(payload):
    ws_list = (((payload or {}).get("data") or {}).get("result") or {}).get("ws") or []
    words = []
    token_items = []
    for segment in ws_list:
        for cw in (segment.get("cw") or []):
            token = (cw.get("w") or "").strip()
            if token:
                words.append(token)
                token_items.append({"token": token, "wp": (cw.get("wp") or "").strip()})
    if not words:
        return {"text": "", "tokens": [], "pos_tags": []}

    rendered = words[0]
    for token in words[1:]:
        prev_char = rendered[-1:] if rendered else ""
        if re.match(r"[A-Za-z0-9]", token[:1] or "") and re.match(r"[A-Za-z0-9]", prev_char):
            rendered += f" {token}"
        elif token in {".", ",", "!", "?", ";", ":"}:
            rendered += token
        else:
            rendered += token
    rendered = re.sub(r"\s+([,.;:!?])", r"\1", rendered)
    cleaned = normalize_text(rendered)
    tokens = tokenize_text(cleaned)
    pos_tags = [_map_xf_wp_to_pos(item.get("wp"), item.get("token", "")) for item in token_items if item.get("token")]
    return {"text": cleaned, "tokens": tokens, "pos_tags": pos_tags}


def _audio_to_pcm16le_16k(raw_bytes):
    sample_rate, audio = load_wav_audio(raw_bytes)
    if sample_rate != VOICE_TARGET_SR:
        common_divisor = gcd(sample_rate, VOICE_TARGET_SR)
        audio = signal.resample_poly(audio, VOICE_TARGET_SR // common_divisor, sample_rate // common_divisor)
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767.0).astype(np.int16)
    return pcm.tobytes()


def transcribe_audio_with_xunfei_iat_ws(raw_bytes):
    if websocket is None:
        return None
    if not (XF_APP_ID and XF_API_KEY and XF_API_SECRET):
        return None

    pcm_bytes = _audio_to_pcm16le_16k(raw_bytes)
    ws_url = _ws_auth_url(XF_IAT_WS_URL)
    ws = websocket.create_connection(ws_url, timeout=max(10, int(XF_POLL_TIMEOUT_SECONDS)))

    text_parts = []
    all_tokens = []
    all_pos_tags = []
    frame_size = 8000  # about 250ms at 16kHz * 16bit mono
    try:
        business = {
            "language": XF_IAT_LANGUAGE,
            "domain": XF_IAT_DOMAIN,
            "accent": XF_IAT_ACCENT,
            "vad_eos": 5000,
            "dwa": "wpgs",
        }
        common = {"app_id": XF_APP_ID}

        index = 0
        first = True
        while index < len(pcm_bytes):
            chunk = pcm_bytes[index : index + frame_size]
            index += frame_size
            status = 0 if first else (2 if index >= len(pcm_bytes) else 1)
            payload = {
                "data": {
                    "status": status,
                    "format": "audio/L16;rate=16000",
                    "encoding": "raw",
                    "audio": base64.b64encode(chunk).decode("utf-8"),
                }
            }
            if first:
                payload["common"] = common
                payload["business"] = business
                first = False
            ws.send(json.dumps(payload))
            if status == 2:
                break
            time.sleep(0.04)

        while True:
            message = ws.recv()
            if not message:
                break
            response = json.loads(message)
            if response.get("code", 0) != 0:
                raise RuntimeError(f'Xunfei IAT error code={response.get("code")} msg={response.get("message")}')
            parsed = _extract_text_from_iat_payload(response)
            token_text = parsed.get("text", "")
            if token_text:
                text_parts.append(token_text)
            all_tokens.extend(parsed.get("tokens", []))
            all_pos_tags.extend(parsed.get("pos_tags", []))
            data = response.get("data") or {}
            if int(data.get("status", 2)) == 2:
                break
    finally:
        try:
            ws.close()
        except Exception:
            pass

    merged = normalize_text("".join(text_parts))
    if not merged:
        return None
    return {"text": merged, "tokens": all_tokens, "pos_tags": all_pos_tags}


def transcribe_audio_with_xunfei(raw_bytes, language_task_type=None):
    if not (XF_APP_ID and XF_API_KEY and XF_API_SECRET):
        return None

    task_type = language_task_type or XF_TASK_TYPE
    audio_url = _xf_upload_small_file(raw_bytes)
    request_id = f"voice-task-{uuid.uuid4().hex[:24]}"

    create_payload = {
        "common": {"app_id": XF_APP_ID, "uid": "alzimer-model"},
        "business": {
            "request_id": request_id,
            "task_type": task_type,
            "smoothproc": True,
            "colloqproc": False,
        },
        "data": {
            "audio_url": audio_url,
            "audio_src": "http",
            "format": "audio/L16;rate=16000",
            "encoding": "wav",
            "audio_size": len(raw_bytes),
        },
    }
    created = _xf_request_json(XF_CREATE_URL, create_payload)
    if created.get("code") != 0:
        raise RuntimeError(f"Xunfei create task failed: {created}")
    task_id = ((created.get("data") or {}).get("task_id") or "").strip()
    if not task_id:
        raise RuntimeError(f"Xunfei create task did not return task_id: {created}")

    deadline = time.time() + XF_POLL_TIMEOUT_SECONDS
    while time.time() < deadline:
        query_payload = {"common": {"app_id": XF_APP_ID}, "business": {"task_id": task_id}}
        queried = _xf_request_json(XF_QUERY_URL, query_payload)
        if queried.get("code") != 0:
            raise RuntimeError(f"Xunfei query failed: {queried}")
        data = queried.get("data") or {}
        status = str(data.get("task_status", ""))

        if status == "4":
            parsed = _extract_text_from_xf_result(data.get("result") or {})
            return parsed if parsed.get("text") else None
        if status in {"3", "5", "-1"}:
            raise RuntimeError(f"Xunfei task ended without success (status={status}): {queried}")
        time.sleep(XF_POLL_INTERVAL_SECONDS)

    raise TimeoutError(f"Xunfei task timed out after {XF_POLL_TIMEOUT_SECONDS:.0f} seconds.")


def normalize_text(text):
    text = text.replace("\r", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def tokenize_text(text):
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+", text.lower())


def _map_xf_wp_to_pos(wp_tag, token):
    if not wp_tag:
        return guess_pos(token)
    wp = str(wp_tag).lower()
    if wp.startswith("n"):
        return "noun"
    if wp.startswith("v"):
        return "verb"
    if wp.startswith("a"):
        return "adj"
    if wp.startswith("d"):
        return "adv"
    if wp.startswith("r"):
        return "pron"
    if wp.startswith("p"):
        return "prep"
    if wp.startswith("c"):
        return "conj"
    if wp.startswith("m"):
        return "num"
    if wp.startswith("i") or wp.startswith("e"):
        return "interj"
    return guess_pos(token)


def split_sentences(text):
    parts = [segment.strip() for segment in re.split(r"[.!?;\n]+", text) if segment.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def moving_average_ttr(tokens, window=20):
    if len(tokens) < 2:
        return 0.0
    if len(tokens) <= window:
        return len(set(tokens)) / len(tokens)
    scores = []
    for start in range(0, len(tokens) - window + 1):
        chunk = tokens[start : start + window]
        scores.append(len(set(chunk)) / window)
    return float(np.mean(scores)) if scores else 0.0


def guess_pos(token):
    if token.isdigit():
        return "num"
    if token in PRONOUNS:
        return "pron"
    if token in ARTICLES:
        return "article"
    if token in PREPOSITIONS:
        return "prep"
    if token in CONJUNCTIONS:
        return "conj"
    if token in INTERJECTIONS:
        return "interj"
    if token in COMMON_ADVERBS or token.endswith("ly"):
        return "adv"
    if token in COMMON_VERBS or token.endswith(("ed", "ing", "en", "ize", "ise", "fy")):
        return "verb"
    if token in COMMON_ADJECTIVES or token.endswith(("ous", "ful", "ive", "al", "able", "ible", "less")):
        return "adj"
    return "noun"


def extract_phrase_lengths(tokens, pos_tags, target):
    lengths = []
    idx = 0
    while idx < len(tokens):
        tag = pos_tags[idx]
        if target == "noun" and tag in {"article", "adj", "noun", "pron"}:
            start = idx
            seen_nounish = pos_tags[idx] in {"noun", "pron"}
            idx += 1
            while idx < len(tokens) and pos_tags[idx] in {"article", "adj", "noun", "pron"}:
                seen_nounish = seen_nounish or pos_tags[idx] in {"noun", "pron"}
                idx += 1
            if seen_nounish:
                lengths.append(idx - start)
            continue
        if target == "verb" and tag in {"adv", "verb"}:
            start = idx
            seen_verb = pos_tags[idx] == "verb"
            idx += 1
            while idx < len(tokens) and pos_tags[idx] in {"adv", "verb"}:
                seen_verb = seen_verb or pos_tags[idx] == "verb"
                idx += 1
            if seen_verb:
                lengths.append(idx - start)
            continue
        if target == "adj" and tag == "adj":
            start = idx
            while idx < len(tokens) and pos_tags[idx] == "adj":
                idx += 1
            lengths.append(idx - start)
            continue
        if target == "adv" and tag == "adv":
            start = idx
            while idx < len(tokens) and pos_tags[idx] == "adv":
                idx += 1
            lengths.append(idx - start)
            continue
        if target == "prep" and tag == "prep":
            start = idx
            idx += 1
            while idx < len(tokens) and pos_tags[idx] in {"article", "adj", "noun", "pron"}:
                idx += 1
            lengths.append(idx - start)
            continue
        idx += 1
    return lengths


def safe_ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def heuristic_transcript_features(transcript, duration_seconds):
    text = normalize_text(transcript)
    tokens = tokenize_text(text)
    sentences = split_sentences(text)
    sentence_tokens = [tokenize_text(sentence) for sentence in sentences]
    pos_tags = [guess_pos(token) for token in tokens]
    counts = Counter(pos_tags)

    word_count = len(tokens)
    unique_words = len(set(tokens))
    content_count = sum(counts[tag] for tag in ("noun", "verb", "adj", "adv"))
    function_count = sum(1 for token in tokens if token in FUNCTION_WORDS)
    filler_count = sum(1 for token in tokens if token in FILLER_WORDS)
    hapax_count = sum(1 for _, freq in Counter(tokens).items() if freq == 1)

    lexical_density = safe_ratio(unique_words, word_count)
    lexical_content_density = safe_ratio(content_count, word_count)
    function_word_ratio = safe_ratio(function_count, word_count)
    word_rate = safe_ratio(word_count, duration_seconds)
    disfluency_ratio = safe_ratio(filler_count, word_count)
    noun_to_verb = safe_ratio(counts["noun"], max(counts["verb"], 1))

    if word_count > 0 and unique_words > 0:
        brunet_index = float(word_count ** (unique_words ** -0.165))
    else:
        brunet_index = 0.0

    if unique_words > 0 and unique_words != hapax_count and word_count > 1:
        honore_statistic = float(100 * log(word_count) / max(1e-8, 1 - (hapax_count / unique_words)))
    else:
        honore_statistic = 0.0

    mattr = moving_average_ttr(tokens, window=20)
    sentence_count = max(len([s for s in sentences if s]), 1 if text else 0)
    mlu = safe_ratio(word_count, sentence_count)

    phrase_types = ("noun", "verb", "adj", "adv", "prep")
    phrase_lengths = {kind: extract_phrase_lengths(tokens, pos_tags, kind) for kind in phrase_types}
    phrase_counts = {kind: len(lengths) for kind, lengths in phrase_lengths.items()}
    total_phrase_count = sum(phrase_counts.values())

    subordinate_markers = sum(token in {"because", "while", "although", "since", "when", "if", "that"} for token in tokens)
    punctuation_depth = len(re.findall(r"[,;:]", text))
    parse_tree_height = float(1 + subordinate_markers + punctuation_depth / max(sentence_count, 1))
    yngve_max = float(1 + subordinate_markers)
    yngve_mean = safe_ratio(yngve_max + punctuation_depth, sentence_count)
    yngve_total = float(yngve_mean * sentence_count)
    frazier_max = float(max(1.0, parse_tree_height - 0.5))
    frazier_mean = safe_ratio(frazier_max + subordinate_markers, sentence_count)
    frazier_total = float(frazier_mean * sentence_count)

    dependency_spans = []
    for sentence in sentence_tokens:
        for idx, token in enumerate(sentence):
            if idx == 0:
                continue
            if guess_pos(token) in {"noun", "verb", "adj", "adv"}:
                dependency_spans.append(min(idx, 6))
    dependency_total = float(sum(dependency_spans))
    dependency_mean = safe_ratio(dependency_total, len(dependency_spans))

    keyword_tokens = [token for token in tokens if token in COOKIE_THEFT_KEYWORDS]
    unique_keywords = len(set(keyword_tokens))
    total_keywords = len(keyword_tokens)
    unique_content_words = len({token for token, tag in zip(tokens, pos_tags) if tag in {"noun", "verb", "adj", "adv"}})
    unique_iu_density = safe_ratio(unique_content_words, duration_seconds)
    total_iu_density = safe_ratio(content_count, duration_seconds)
    keyword_to_non_keyword = safe_ratio(total_keywords, max(word_count - total_keywords, 1))
    unique_iu_efficiency = safe_ratio(unique_content_words, duration_seconds)
    keyword_ttr = safe_ratio(unique_keywords, total_keywords)
    discourse_total = sum(token in DISCOURSE_MARKERS for token in tokens)
    discourse_rate = safe_ratio(discourse_total, duration_seconds)
    confusion_count = sum(token in CONFUSION_WORDS for token in tokens)
    information_units = unique_content_words
    efficiency = safe_ratio(information_units, duration_seconds)

    features = {
        "CTP_noun_num": float(counts["noun"]),
        "CTP_verb_num": float(counts["verb"]),
        "CTP_adj_num": float(counts["adj"]),
        "CTP_adv_num": float(counts["adv"]),
        "CTP_Numerals_num": float(counts["num"]),
        "CTP_Prepositions_num": float(counts["prep"]),
        "CTP_Pronouns_num": float(counts["pron"]),
        "CTP_Articles_num": float(counts["article"]),
        "CTP_Conjunctions_num": float(counts["conj"]),
        "CTP_Interjections_num": float(counts["interj"]),
        "CTP_noun_ratio": safe_ratio(counts["noun"], word_count),
        "CTP_verb_ratio": safe_ratio(counts["verb"], word_count),
        "CTP_adj_ratio": safe_ratio(counts["adj"], word_count),
        "CTP_adv_ratio": safe_ratio(counts["adv"], word_count),
        "CTP_Numerals_ratio": safe_ratio(counts["num"], word_count),
        "CTP_Prepositions_ratio": safe_ratio(counts["prep"], word_count),
        "CTP_Pronouns_ratio": safe_ratio(counts["pron"], word_count),
        "CTP_Articles_ratio": safe_ratio(counts["article"], word_count),
        "CTP_Conjunctions_ratio": safe_ratio(counts["conj"], word_count),
        "CTP_Interjections_ratio": safe_ratio(counts["interj"], word_count),
        "CTP_noun to verb": noun_to_verb,
        "CTP_noun_to_verb": noun_to_verb,
        "CTP_Lexical Content Density": lexical_content_density,
        "CTP_Lexical Density": lexical_density,
        "CTP_Function Word Ratio": function_word_ratio,
        "CTP_Word Num": float(word_count),
        "CTP_Word Rate(-/s)": word_rate,
        "CTP_Disfluency ratio": disfluency_ratio,
        "CTP_Disfluency_ratio": disfluency_ratio,
        "CTP_BI": brunet_index,
        "CTP_HS": honore_statistic,
        "CTP_MATTR": mattr,
        "CTP_Sentence Num": float(sentence_count),
        "CTP_MLU": mlu,
        "CTP_Parse Tree Height": parse_tree_height,
        "CTP_Yngve Depth Max": yngve_max,
        "CTP_Yngve Depth Mean": yngve_mean,
        "CTP_Yngve Depth Total": yngve_total,
        "CTP_Frazier Depth Max": frazier_max,
        "CTP_Frazier Depth Mean": frazier_mean,
        "CTP_Frazier Depth Total": frazier_total,
        "CTP_Dependency Distance Total": dependency_total,
        "CTP_Dependency Distance Mean": dependency_mean,
        "CTP_num_unique_IU": float(unique_content_words),
        "CTP_num_unique_keywords": float(unique_keywords),
        "CTP_unique_IU_densitys": unique_iu_density,
        "CTP_total_IU_density": total_iu_density,
        "CTP_keyword_to_non_keyword_ratio": keyword_to_non_keyword,
        "CTP_unique_IU_efficiency": unique_iu_efficiency,
        "CTP_ keyword_TTR": keyword_ttr,
        "CTP_num_total_keywords": float(total_keywords),
        "CTP_Discourse Total": float(discourse_total),
        "CTP_Discourse Rate": discourse_rate,
        "CTP_Confusion Count": float(confusion_count),
        "CTP_Confusion_Count": float(confusion_count),
        "CTP_Confusion Ratio": safe_ratio(confusion_count, word_count),
        "CTP_Confusion_Ratio": safe_ratio(confusion_count, word_count),
        "CTP_Information Units": float(information_units),
        "CTP_Efficiency": efficiency,
    }

    for kind in phrase_types:
        count = phrase_counts[kind]
        lengths = phrase_lengths[kind]
        avg_length = float(np.mean(lengths)) if lengths else 0.0
        features[f"CTP_{kind.title()} Phrase Rate"] = safe_ratio(count, sentence_count)
        features[f"CTP_{kind.title()} No Phrase Rate"] = safe_ratio(counts[kind], sentence_count)
        features[f"CTP_{kind.title()} phrase type proportion"] = safe_ratio(count, total_phrase_count)
        features[f"CTP_{kind.title()} average phrase type length 1"] = avg_length
        features[f"CTP_{kind.title()} average phrase type length 2"] = safe_ratio(sum(lengths), max(counts[kind], 1))
        features[f"CTP_{kind.title()} normalized average phras length"] = safe_ratio(avg_length, max(mlu, 1e-6))

    return features


def transcript_features_from_ai_tokens(transcript, duration_seconds, tokens, pos_tags):
    text = normalize_text(transcript)
    ai_tokens = [str(token).lower() for token in (tokens or []) if str(token).strip()]
    if not ai_tokens:
        ai_tokens = tokenize_text(text)

    ai_pos_tags = [str(tag).lower() for tag in (pos_tags or [])]
    if len(ai_pos_tags) != len(ai_tokens):
        ai_pos_tags = [guess_pos(token) for token in ai_tokens]

    if not ai_pos_tags:
        return heuristic_transcript_features(transcript, duration_seconds)

    ai_counts = Counter(ai_pos_tags)
    features = heuristic_transcript_features(transcript, duration_seconds)

    word_count = max(1, len(ai_tokens))
    features["CTP_noun_num"] = float(ai_counts["noun"])
    features["CTP_verb_num"] = float(ai_counts["verb"])
    features["CTP_adj_num"] = float(ai_counts["adj"])
    features["CTP_adv_num"] = float(ai_counts["adv"])
    features["CTP_Numerals_num"] = float(ai_counts["num"])
    features["CTP_Prepositions_num"] = float(ai_counts["prep"])
    features["CTP_Pronouns_num"] = float(ai_counts["pron"])
    features["CTP_Conjunctions_num"] = float(ai_counts["conj"])
    features["CTP_Interjections_num"] = float(ai_counts["interj"])
    features["CTP_noun_ratio"] = safe_ratio(ai_counts["noun"], word_count)
    features["CTP_verb_ratio"] = safe_ratio(ai_counts["verb"], word_count)
    features["CTP_adj_ratio"] = safe_ratio(ai_counts["adj"], word_count)
    features["CTP_adv_ratio"] = safe_ratio(ai_counts["adv"], word_count)
    features["CTP_noun_to_verb"] = safe_ratio(ai_counts["noun"], max(ai_counts["verb"], 1))
    features["CTP_noun to verb"] = features["CTP_noun_to_verb"]

    return features


def resolve_transcript(raw_bytes, metadata):
    warnings = []
    manual_transcript = normalize_text(metadata.get("transcript", "") or "")
    if manual_transcript:
        tokens = tokenize_text(manual_transcript)
        confidence = clamp(0.45 + min(len(tokens), 120) / 240, 0.45, 0.95)
        return TranscriptResult(
            text=manual_transcript,
            source="manual",
            warnings=warnings,
            tokens=tokens,
            pos_tags=[],
            confidence=confidence,
        )

    try:
        transcribed = None
        source = None
        if XF_TRANSCRIBE_MODE in {"iat_ws", "ws", "websocket"}:
            transcribed = transcribe_audio_with_xunfei_iat_ws(raw_bytes)
            source = "xunfei-iat-ws"
        if not transcribed:
            transcribed = transcribe_audio_with_xunfei(raw_bytes)
            source = "xunfei-ost-http"
        if transcribed:
            if isinstance(transcribed, dict):
                text = normalize_text(transcribed.get("text", ""))
                tokens = transcribed.get("tokens") or tokenize_text(text)
                pos_tags = transcribed.get("pos_tags") or []
            else:
                text = normalize_text(str(transcribed))
                tokens = tokenize_text(text)
                pos_tags = []
            confidence = 0.75 if "iat" in str(source) else 0.68
            confidence = clamp(confidence + min(len(tokens), 120) / 400, 0.50, 0.98)
            return TranscriptResult(
                text=text,
                source=source,
                warnings=warnings,
                tokens=tokens,
                pos_tags=pos_tags,
                confidence=confidence,
            )
    except Exception as exc:
        warnings.append(f"Xunfei transcription was unavailable ({exc}).")

    warnings.append(
        "No transcript was available. Paste a transcript manually if you want language-based features included."
    )
    return TranscriptResult(text="", source="unavailable", warnings=warnings, tokens=[], pos_tags=[], confidence=0.0)


class VoiceEnsemble:
    def __init__(self, provider_models=None, feature_ranges=None, model_source="runtime-trained", decision_threshold=None):
        self.provider_models = provider_models or {}
        self.feature_ranges = feature_ranges or {}
        self.model_source = model_source
        self.decision_threshold = float(decision_threshold) if decision_threshold is not None else VOICE_POSITIVE_LABEL_THRESHOLD
        if not self.provider_models:
            self._fit_models()

    @classmethod
    def load(cls, path):
        with open(path, "rb") as handle:
            bundle = pickle.load(handle)

        if not isinstance(bundle, dict) or "provider_models" not in bundle:
            raise ValueError(f"Voice model bundle at {path} is invalid.")

        metadata = bundle.get("metadata", {}) if isinstance(bundle, dict) else {}
        return cls(
            provider_models=bundle["provider_models"],
            feature_ranges=bundle.get("feature_ranges", {}),
            model_source=bundle.get("model_source", f"saved:{path}"),
            decision_threshold=metadata.get("decision_threshold"),
        )

    def _load_provider_frame(self, provider_paths):
        frames = []
        for split_name in ("train", "test"):
            path = provider_paths[split_name]
            if not path.exists():
                raise FileNotFoundError(f"Missing voice dataset file: {path}")
            frames.append(pd.read_csv(path))
        return pd.concat(frames, ignore_index=True)

    def _record_feature_ranges(self, frame):
        numeric = frame[VOICE_MODEL_FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
        for column in VOICE_MODEL_FEATURE_COLUMNS:
            series = numeric[column].dropna()
            if series.empty:
                continue
            self.feature_ranges[column] = {
                "q01": float(series.quantile(0.01)),
                "q99": float(series.quantile(0.99)),
                "median": float(series.median()),
            }

    def _sanitize_live_features(self, feature_values):
        sanitized = dict(feature_values)
        outlier_count = 0
        present_count = 0

        for column, stats in self.feature_ranges.items():
            value = sanitized.get(column)
            if value is None or pd.isna(value):
                continue

            present_count += 1
            original = float(value)
            clamped = clamp(original, stats["q01"], stats["q99"])
            if abs(clamped - original) > 1e-8:
                outlier_count += 1
            sanitized[column] = clamped

        outlier_rate = outlier_count / present_count if present_count else 1.0
        return sanitized, outlier_rate

    def _build_reliability(self, provider_scores, feature_values, outlier_rate, required_columns=None):
        disagreement = float(np.std(list(provider_scores.values()))) if provider_scores else 0.5
        required_columns = required_columns or VOICE_MODEL_REQUIRED_COLUMNS
        if not required_columns:
            required_coverage = 1.0
        else:
            missing_required = sum(
                feature_values.get(column) is None or pd.isna(feature_values.get(column))
                for column in required_columns
            )
            required_coverage = 1.0 - (missing_required / len(required_columns))

        reliability = 1.0
        reliability *= clamp(required_coverage, 0.25, 1.0)
        reliability *= clamp(1.0 - (disagreement / 0.20), 0.35, 1.0)
        reliability *= clamp(1.0 - outlier_rate, 0.35, 1.0)
        return {
            "score": float(reliability),
            "required_coverage": float(required_coverage),
            "provider_disagreement": disagreement,
            "outlier_rate": float(outlier_rate),
        }

    def _fit_models(self):
        for provider, paths in VOICE_DATASETS.items():
            df = self._load_provider_frame(paths)
            self._record_feature_ranges(df)
            y = df[VOICE_TARGET_COLUMN].astype(int).to_numpy()
            X = df[VOICE_MODEL_FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
            usable_columns = [column for column in VOICE_MODEL_FEATURE_COLUMNS if X[column].notna().any()]
            X = X[usable_columns]
            medians = X.median(numeric_only=True)
            X_imputed = X.fillna(medians)
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_imputed.to_numpy(dtype=np.float32))

            model = XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=42,
            )
            model.fit(X_scaled, y)

            self.provider_models[provider] = {
                "model": model,
                "feature_columns": usable_columns,
                "medians": medians,
                "scaler": scaler,
            }

    def predict(self, feature_values):
        provider_scores = {}
        provider_coverages = {}
        sanitized_features, outlier_rate = self._sanitize_live_features(feature_values)
        input_row = pd.DataFrame([sanitized_features])

        selected_provider = VOICE_PRIMARY_PROVIDER if VOICE_PRIMARY_PROVIDER in self.provider_models else None
        selected_models = (
            {selected_provider: self.provider_models[selected_provider]}
            if selected_provider
            else self.provider_models
        )

        for provider, bundle in selected_models.items():
            feature_columns = bundle["feature_columns"]
            row = input_row.reindex(columns=feature_columns)
            numeric_row = row.apply(pd.to_numeric, errors="coerce")
            provided_count = int(numeric_row.notna().sum(axis=1).iloc[0])
            coverage = provided_count / len(feature_columns)

            if "scaler" in bundle and "medians" in bundle:
                filled_row = numeric_row.fillna(bundle["medians"])
                scaled_row = bundle["scaler"].transform(filled_row.to_numpy(dtype=np.float32))
                probability = float(bundle["model"].predict_proba(scaled_row)[0, 1])
            else:
                probability = float(bundle["model"].predict_proba(numeric_row)[0, 1])

            provider_scores[provider] = probability
            provider_coverages[provider] = coverage

        active_required_columns = sorted(
            set().union(*[set(bundle["feature_columns"]) for bundle in selected_models.values()])
        )
        raw_probability = float(np.mean(list(provider_scores.values())))
        reliability = self._build_reliability(
            provider_scores,
            sanitized_features,
            outlier_rate,
            required_columns=active_required_columns,
        )
        ensemble_probability = 0.5 + (raw_probability - 0.5) * reliability["score"]
        ensemble_probability = clamp(ensemble_probability, VOICE_PROBABILITY_FLOOR, VOICE_PROBABILITY_CEILING)
        predicted_label = "Alzheimer's Likely" if ensemble_probability >= VOICE_PROBABILITY_THRESHOLD else "Alzheimer's Unlikely"
        return {
            "label": predicted_label,
            "probability": ensemble_probability * 100,
            "raw_probability": raw_probability * 100,
            "provider_scores": provider_scores,
            "provider_coverages": provider_coverages,
            "provider_mode": "single" if selected_provider else "ensemble",
            "primary_provider": selected_provider,
            "threshold": VOICE_PROBABILITY_THRESHOLD * 100,
            "decision_threshold": self.decision_threshold * 100,
            "reliability": reliability,
            "sanitized_features": sanitized_features,
        }


def get_voice_pipeline():
    global VOICE_PIPELINE, VOICE_PIPELINE_ERROR
    if VOICE_PIPELINE is None and VOICE_PIPELINE_ERROR is None:
        try:
            if not VOICE_ENSEMBLE_PATH.exists():
                raise FileNotFoundError(
                    f"Missing trained voice model bundle: {VOICE_ENSEMBLE_PATH}"
                )
            VOICE_PIPELINE = VoiceEnsemble.load(VOICE_ENSEMBLE_PATH)
        except Exception as exc:
            VOICE_PIPELINE_ERROR = exc
    if VOICE_PIPELINE_ERROR is not None:
        raise VOICE_PIPELINE_ERROR
    return VOICE_PIPELINE


def predict_voice(raw_bytes, metadata):
    sample_rate, processed_audio = preprocess_audio(raw_bytes)
    audio_features, diagnostics = extract_audio_feature_values(sample_rate, processed_audio)
    transcript_result = resolve_transcript(raw_bytes, metadata)
    transcript_word_count = len(tokenize_text(transcript_result.text)) if transcript_result.text else 0

    combined_features = dict(audio_features)
    transcript_features_used = False
    if transcript_result.text:
        transcript_features = transcript_features_from_ai_tokens(
            transcript_result.text,
            diagnostics["duration_seconds"],
            transcript_result.tokens,
            transcript_result.pos_tags,
        )
        combined_features.update(transcript_features)
        transcript_features_used = True
    else:
        transcript_features = {}

    for key in VOICE_OPTIONAL_FORM_COLUMNS:
        combined_features[key] = coerce_optional_number(metadata.get(key))

    _validate_voice_gate(
        diagnostics=diagnostics,
        metadata_features={
            "age": combined_features.get("age"),
            "sex": combined_features.get("sex"),
            "mmse": combined_features.get("mmse"),
        },
        transcript_word_count=transcript_word_count,
        transcript_text=transcript_result.text,
    )

    ensemble = get_voice_pipeline()
    prediction = ensemble.predict(combined_features)
    coverage_values = list(prediction["provider_coverages"].values())

    warnings = list(transcript_result.warnings)
    if not transcript_result.text:
        warnings.append(
            "Prediction is now based on the stable live feature set only: acoustic measures plus any age/sex/MMSE values you provide."
        )
    if prediction["reliability"]["required_coverage"] < 1.0:
        warnings.append("Some key model features were missing, so the prediction may be less stable.")
    if prediction["reliability"]["outlier_rate"] > 0.25:
        warnings.append("Some live audio features were outside the training range and were clipped for stability.")
    if prediction["reliability"]["provider_disagreement"] > 0.10:
        warnings.append("The provider models disagreed more than usual on this sample, so the final score was softened.")

    reliability_score = prediction["reliability"]["score"]
    outlier_rate = prediction["reliability"]["outlier_rate"]
    transcript_confidence = transcript_result.confidence
    feature_coverage = float(np.mean(coverage_values)) if coverage_values else 0.0
    weak_sample = (
        diagnostics["duration_seconds"] < VOICE_MIN_DURATION_SECONDS
        or diagnostics["voiced_seconds"] < 2.5
        or feature_coverage < 0.65
        or outlier_rate > VOICE_MAX_OUTLIER_RATE_FOR_DECISION
        or (transcript_result.text and transcript_word_count < VOICE_MIN_TRANSCRIPT_WORDS)
    )

    reliability_for_decision = reliability_score * clamp(0.65 + 0.35 * transcript_confidence, 0.65, 1.0)
    if weak_sample and reliability_for_decision < VOICE_MIN_RELIABILITY_FOR_DECISION:
        prediction["label"] = "Inconclusive"
        warnings.append(
            "This sample did not match the training data reliably enough for a confident voice-based screening result."
        )
    elif (prediction["probability"] / 100.0) >= ensemble.decision_threshold:
        prediction["label"] = "Alzheimer's Likely"
    else:
        prediction["label"] = "Alzheimer's Unlikely"

    prediction["feature_coverage"] = feature_coverage * 100
    prediction["audio_features"] = audio_features
    prediction["diagnostics"] = diagnostics
    prediction["transcript"] = transcript_result.text
    prediction["transcript_source"] = transcript_result.source
    prediction["transcript_word_count"] = transcript_word_count
    prediction["transcript_confidence"] = transcript_confidence * 100
    prediction["warnings"] = warnings
    prediction["transcript_features_used"] = transcript_features_used
    prediction["transcript_features"] = transcript_features
    prediction["extracted_features"] = combined_features
    prediction["model_source"] = ensemble.model_source
    prediction["coverage_note"] = (
        "The live scorer uses the deployed Xunfei TOP-15 voice/language feature set. "
        "A transcript helps compute language-derived features more reliably."
    )
    if diagnostics["duration_seconds"] < VOICE_RECOMMENDED_DURATION_SECONDS:
        warnings.append("Try a longer recording for better stability. Around 20-45 seconds usually works better than a very short clip.")
    if transcript_result.text and transcript_word_count < VOICE_MIN_TRANSCRIPT_WORDS:
        warnings.append("The transcript was very short, so the language-based features were limited for this sample.")

    feature_log_payload = {
        "transcript_source": transcript_result.source,
        "transcript_word_count": transcript_word_count,
        "transcript_preview": transcript_result.text[:240],
        "audio_features": audio_features,
        "transcript_features": transcript_features,
        "all_extracted_features": combined_features,
        "sanitized_features": prediction.get("sanitized_features", {}),
        "diagnostics": diagnostics,
        "prediction_label": prediction["label"],
        "prediction_probability": prediction["probability"],
        "primary_provider": prediction.get("primary_provider"),
    }
    feature_log_message = json.dumps(feature_log_payload, ensure_ascii=False)
    LOGGER.warning("voice_features_extracted %s", feature_log_message)
    if VOICE_DEBUG_FEATURES:
        print(f"voice_features_extracted {feature_log_message}", flush=True)
    return prediction
