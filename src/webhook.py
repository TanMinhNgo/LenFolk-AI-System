r"""
Webhook API for Bamboo Flute Audio Analyzer
Cung cấp REST API để phân tích âm thanh sáo trúc

Endpoints:
  POST /analyze/basic       - Phân tích cơ bản (Librosa)
  POST /analyze/advanced    - Phân tích nâng cao (CREPE + YIN)
  POST /analyze/compare     - So sánh cả 2 phương pháp
  POST /analyze/visualize   - Phân tích + trả về biểu đồ PNG
  GET  /health              - Kiểm tra trạng thái server
  GET  /docs                - Swagger UI (tự động)

Cách chạy:
python -m uvicorn src.webhook:app --host localhost --port 8000 --reload
C:\Users\Admin\PycharmProjects\PythonProject\.venv312\Scripts\Activate.ps1
"""

import asyncio
import io
import logging
import math
import os
import re
import sys
import json
import uuid
import tempfile
import base64
import unicodedata
from pathlib import Path
from urllib import request as urlrequest
from urllib import error as urlerror

# Cấu hình UTF-8 console cho Windows để tránh lỗi UnicodeEncodeError
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

import numpy as np
# pyrefly: ignore [missing-import]
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, BackgroundTasks, Query
# pyrefly: ignore [missing-import]
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
# pyrefly: ignore [missing-import]
from fastapi.middleware.cors import CORSMiddleware
# pyrefly: ignore [missing-import]
from fastapi.concurrency import run_in_threadpool
import aiofiles

try:
    # pyrefly: ignore [missing-import]
    from dotenv import load_dotenv
except ImportError:  # Fallback if python-dotenv is not installed
    load_dotenv = None

# Load environment variables from .env if present
if load_dotenv:
    load_dotenv()
else:
    env_path = Path(__file__).with_name(".env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if not line or line.strip().startswith("#"):
                continue
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if key and key not in os.environ:
                os.environ[key] = value

# Prepend ffmpeg folder to PATH if provided
ffmpeg_bin = os.getenv("FFMPEG_BIN", "").strip()
if ffmpeg_bin:
    os.environ["PATH"] = f"{ffmpeg_bin}{os.pathsep}{os.environ.get('PATH', '')}"

# Ensure a stable cache location for TensorFlow/CREPE
crepe_cache_dir = os.getenv("CREPE_CACHE_DIR", "").strip()
if not crepe_cache_dir:
    crepe_cache_dir = str(Path(__file__).with_name(".cache") / "keras")
if "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = crepe_cache_dir
Path(os.environ["KERAS_HOME"]).mkdir(parents=True, exist_ok=True)

# Import analyzers (after env/ffmpeg/cache setup)
from .tools.bamboo_flute_analyzer import BambooFluteAnalyzer
from .tools.advanced_bamboo_analyzer import AdvancedBambooFluteAnalyzer, CREPE_AVAILABLE

# ──────────────────────────────────────────────
# JSON serializer helper (fix numpy/bool types)
# ──────────────────────────────────────────────
class SafeJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        return super().default(obj)


def safe_jsonable(data):
    """Chuyển đổi dict/list sang dạng JSON-safe (xử lý numpy types)."""
    return json.loads(json.dumps(data, cls=SafeJSONEncoder))


# ──────────────────────────────────────────────
# App setup
# ──────────────────────────────────────────────
app = FastAPI(
    title="🎋 Bamboo Flute Audio Analyzer API",
    description=(
        "API phân tích chất lượng âm thanh sáo trúc.\n\n"
        "**Các tính năng:**\n"
        "- Phân tích pitch (YIN / CREPE)\n"
        "- Phân tích phổ tần số (Spectral Features)\n"
        "- Đánh giá chất lượng âm thanh\n"
        "- So sánh 2 phương pháp phân tích\n"
        "- Tạo biểu đồ visualization\n\n"
        "**Định dạng hỗ trợ:** `.wav`, `.mp3`, `.flac`, `.ogg`, `.aac`, `.m4a`"
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".aac", ".m4a"}
TEMP_DIR = Path(tempfile.gettempdir()) / "bamboo_flute_api"
TEMP_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)

ENABLE_FLUTE_ONLY = os.getenv("ENABLE_FLUTE_ONLY", "1").strip()
MIN_FLUTE_SCORE = int(os.getenv("MIN_FLUTE_SCORE", "4").strip())
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "15").strip())
UPLOAD_CHUNK_SIZE = 1024 * 1024
ANALYSIS_CONCURRENCY = max(1, int(os.getenv("ANALYSIS_CONCURRENCY", "1").strip()))
ANALYSIS_SEMAPHORE = asyncio.Semaphore(ANALYSIS_CONCURRENCY)

CREPE_WARMUP = os.getenv("CREPE_WARMUP", "1").strip()
ADVANCED_FAST_DEFAULT = os.getenv("ADVANCED_FAST_DEFAULT", "0").strip()
BASIC_FAST_DEFAULT = os.getenv("BASIC_FAST_DEFAULT", "0").strip()
ADVANCED_MAX_DURATION_SEC = float(os.getenv("ADVANCED_MAX_DURATION_SEC", "0") or 0)
CREPE_FAST_MODEL_CAPACITY = os.getenv("CREPE_FAST_MODEL_CAPACITY", "tiny").strip()
CREPE_FAST_STEP_SIZE = int(os.getenv("CREPE_FAST_STEP_SIZE", "20") or 20)
CREPE_FAST_VITERBI = os.getenv("CREPE_FAST_VITERBI", "0").strip()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-5.2")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
GEMINI_BASE_URL = os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")


# ──────────────────────────────────────────────
# LLM Summary Helpers
# ──────────────────────────────────────────────
SUMMARY_PROMPT_VI = (
    "Bạn là chuyên gia phân tích âm thanh sáo trúc. Dựa trên dữ liệu thô, hãy trả về JSON gọn, thân thiện.\n"
    "Trả về đúng JSON với các khóa: score (0-100), label, summary, issues, recommendations.\n"
    "- summary: 2-3 câu mô tả chất lượng âm thanh.\n"
    "- issues: danh sách ngắn các vấn đề (nếu có).\n"
    "- recommendations: 2-4 gợi ý cải thiện cụ thể.\n"
    "Dữ liệu thô:\n{data}"
)


def _call_openrouter(prompt: str) -> str:
    if not OPENROUTER_API_KEY:
        return ""
    payload = {
        "model": OPENROUTER_MODEL,
        "messages": [
            {"role": "system", "content": "Bạn chỉ trả về JSON hợp lệ."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urlrequest.Request(
        f"{OPENROUTER_BASE_URL}/chat/completions",
        data=data,
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlrequest.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return body["choices"][0]["message"]["content"].strip()
    except (urlerror.URLError, KeyError, IndexError, ValueError):
        return ""


def _call_gemini(prompt: str) -> str:
    if not GEMINI_API_KEY:
        return ""
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ],
        "generationConfig": {"temperature": 0.2},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urlrequest.Request(
        f"{GEMINI_BASE_URL}/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlrequest.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return body["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (urlerror.URLError, KeyError, IndexError, ValueError):
        return ""


def _parse_summary_json(text: str) -> dict | None:
    if not text:
        return None
    cleaned = text.replace("```json", "").replace("```", "").strip()
    try:
        data = json.loads(cleaned)
        if all(k in data for k in ("score", "label", "summary", "issues", "recommendations")):
            return data
    except json.JSONDecodeError:
        return None
    return None


def _fallback_basic_summary(results: dict) -> dict:
    score = results.get("quality_score", {}).get("overall_score", 0)
    label = results.get("quality_score", {}).get("quality_label", "")
    recs = results.get("quality_score", {}).get("recommendations", [])
    duration = results.get("file_info", {}).get("duration", 0)
    avg_pitch = results.get("pitch_analysis", {}).get("average_frequency", 0)
    summary = (
        f"Âm thanh dài khoảng {duration:.2f}s, cao độ trung bình ~{avg_pitch:.1f} Hz. "
        f"Điểm chất lượng {score}/100 ({label})."
    )
    issues = [r for r in recs if r.startswith("⚠") or r.startswith("✗")][:3]
    recommendations = recs[:4]
    return {
        "score": int(score),
        "label": label,
        "summary": summary,
        "issues": issues,
        "recommendations": recommendations,
    }


def _fallback_advanced_summary(results: dict) -> dict:
    score = results.get("quality_score", {}).get("overall_score", 0)
    label = results.get("quality_score", {}).get("quality_label", "")
    recs = results.get("quality_score", {}).get("recommendations", [])
    duration = results.get("file_info", {}).get("duration", 0)
    crepe = results.get("pitch_comparison", {}).get("crepe") or {}
    avg_pitch = crepe.get("average_pitch", 0) or results.get("pitch_comparison", {}).get("yin", {}).get("average_pitch", 0)
    summary = (
        f"Âm thanh dài khoảng {duration:.2f}s, pitch trung bình ~{avg_pitch:.1f} Hz. "
        f"Điểm chất lượng {score}/100 ({label})."
    )
    issues = [r for r in recs if r.startswith("⚠") or r.startswith("✗")][:3]
    recommendations = recs[:4]
    return {
        "score": int(score),
        "label": label,
        "summary": summary,
        "issues": issues,
        "recommendations": recommendations,
    }


def summarize_basic(results: dict) -> dict:
    prompt = SUMMARY_PROMPT_VI.format(data=json.dumps(results, ensure_ascii=False))
    llm_text = _call_gemini(prompt)
    parsed = _parse_summary_json(llm_text)
    return parsed or _fallback_basic_summary(results)


def summarize_advanced(results: dict) -> dict:
    prompt = SUMMARY_PROMPT_VI.format(data=json.dumps(results, ensure_ascii=False))
    llm_text = _call_openrouter(prompt)
    parsed = _parse_summary_json(llm_text)
    return parsed or _fallback_advanced_summary(results)


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────
def _to_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _resolve_duration(max_duration_sec: float | None) -> float | None:
    if max_duration_sec is not None and max_duration_sec > 0:
        return max_duration_sec
    return ADVANCED_MAX_DURATION_SEC if ADVANCED_MAX_DURATION_SEC > 0 else None


def _resolve_advanced_options(fast: bool, max_duration_sec: float | None) -> dict:
    use_fast = fast or _to_bool(ADVANCED_FAST_DEFAULT)
    duration = _resolve_duration(max_duration_sec)
    if use_fast:
        return {
            "crepe_model_capacity": CREPE_FAST_MODEL_CAPACITY,
            "crepe_step_size": CREPE_FAST_STEP_SIZE,
            "crepe_viterbi": _to_bool(CREPE_FAST_VITERBI),
            "max_duration_sec": duration,
        }
    return {"max_duration_sec": duration}


NOTE_ALIASES = {
    "do": "C",
    "re": "D",
    "mi": "E",
    "fa": "F",
    "sol": "G",
    "son": "G",
    "la": "A",
    "si": "B",
}
NOTE_OFFSETS = {
    "C": 0,
    "C#": 1,
    "DB": 1,
    "D": 2,
    "D#": 3,
    "EB": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "GB": 6,
    "G": 7,
    "G#": 8,
    "AB": 8,
    "A": 9,
    "A#": 10,
    "BB": 10,
    "B": 11,
}


def _normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFD", value.lower().replace("đ", "d"))
    return "".join(char for char in normalized if unicodedata.category(char) != "Mn")


def _note_frequency(note_name: str, octave: int) -> float:
    midi_note = 12 * (octave + 1) + NOTE_OFFSETS[note_name.upper()]
    return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))


def _parse_target_note(message: str | None) -> dict | None:
    if not message or not message.strip():
        return None

    normalized = _normalize_text(message)
    western_match = re.search(r"\b([a-g])\s*([#b]?)\s*([0-8])\b", normalized)
    if western_match:
        note_name = f"{western_match.group(1).upper()}{western_match.group(2)}"
        octave = int(western_match.group(3))
    else:
        note_match = re.search(
            r"\b(?:not\s+)?(do|re|mi|fa|sol|son|la|si|[a-g])(?:\s*([#b]))?(?:\s*([0-8]))?\b",
            normalized,
        )
        if not note_match:
            return None
        raw_note = note_match.group(1)
        note_name = NOTE_ALIASES.get(raw_note, raw_note.upper())
        accidental = note_match.group(2) or ""
        note_name = f"{note_name}{accidental}"
        octave = int(note_match.group(3)) if note_match.group(3) else 5

    canonical_note = note_name.upper()
    if canonical_note not in NOTE_OFFSETS:
        return None

    return {
        "note": f"{canonical_note}{octave}",
        "note_class": canonical_note,
        "octave": octave,
        "frequency_hz": _note_frequency(canonical_note, octave),
    }


def _frequency_to_note(frequency_hz: float) -> str | None:
    if frequency_hz <= 0:
        return None
    midi_note = round(69 + 12 * math.log2(frequency_hz / 440.0))
    note_names = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    return f"{note_names[midi_note % 12]}{midi_note // 12 - 1}"


def _pitch_accuracy(absolute_cents: float) -> float:
    """Map pitch error to a forgiving score inside 25 cents, then penalize sharply."""
    if absolute_cents <= 10:
        return 100.0
    if absolute_cents <= 25:
        return 100.0 - (absolute_cents - 10.0) * (10.0 / 15.0)
    if absolute_cents <= 50:
        return 90.0 - (absolute_cents - 25.0) * (30.0 / 25.0)
    if absolute_cents <= 100:
        return 60.0 - (absolute_cents - 50.0) * (60.0 / 50.0)
    return 0.0


def _build_target_analysis(message: str | None, measured_frequency_hz: float) -> dict:
    target = _parse_target_note(message)
    context = {
        "message": message.strip() if message else None,
        "target_recognized": target is not None,
    }
    if not target:
        context["target_analysis"] = None
        return context

    if measured_frequency_hz <= 0:
        context["target_analysis"] = {
            **target,
            "measured_frequency_hz": None,
            "accuracy_percent": 0.0,
            "feedback": "Không phát hiện được cao độ ổn định để so sánh.",
        }
        return context

    cents_error = 1200 * math.log2(measured_frequency_hz / target["frequency_hz"])
    absolute_cents = abs(cents_error)
    accuracy = _pitch_accuracy(absolute_cents)
    if absolute_cents <= 10:
        feedback = "Cao độ rất chính xác."
    elif absolute_cents <= 25:
        feedback = "Cao độ khá chính xác, cần chỉnh nhẹ."
    elif cents_error > 0:
        feedback = "Nốt thổi đang cao hơn nốt mục tiêu."
    else:
        feedback = "Nốt thổi đang thấp hơn nốt mục tiêu."

    context["target_analysis"] = {
        **target,
        "measured_note": _frequency_to_note(measured_frequency_hz),
        "measured_frequency_hz": round(measured_frequency_hz, 2),
        "frequency_error_hz": round(measured_frequency_hz - target["frequency_hz"], 2),
        "cents_error": round(cents_error, 2),
        "accuracy_percent": round(accuracy, 2),
        "feedback": feedback,
    }
    return context


def _score_label(score: int) -> str:
    if score >= 85:
        return "Xuất Sắc 🌟"
    if score >= 70:
        return "Tốt ✨"
    if score >= 55:
        return "Khá 👍"
    if score >= 40:
        return "Trung Bình ⚠️"
    return "Cần Cải Thiện ❌"


def _apply_target_score(results: dict, request_context: dict) -> None:
    """Make target-note accuracy the primary component of the final score."""
    target_analysis = request_context.get("target_analysis")
    if not target_analysis:
        return

    quality = results.setdefault("quality_score", {})
    base_score = int(quality.get("overall_score", 0) or 0)
    pitch_score = float(target_analysis.get("accuracy_percent", 0) or 0)
    final_score = round(base_score * 0.3 + pitch_score * 0.7)

    quality["audio_quality_score"] = base_score
    quality["pitch_accuracy_score"] = round(pitch_score, 2)
    quality["overall_score"] = final_score
    quality["quality_label"] = _score_label(final_score)

    recommendations = quality.setdefault("recommendations", [])
    if pitch_score < 60:
        recommendations.insert(0, f"✗ Sai nốt mục tiêu: {target_analysis['feedback']}")
    elif pitch_score < 90:
        recommendations.insert(0, f"⚠ Cần chỉnh cao độ: {target_analysis['feedback']}")


def validate_audio_file(file: UploadFile) -> None:
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng không hỗ trợ: '{ext}'. Chỉ chấp nhận: {', '.join(ALLOWED_EXTENSIONS)}"
        )


async def save_upload(file: UploadFile) -> Path:
    """Lưu file upload vào thư mục tạm, trả về path."""
    ext = Path(file.filename).suffix.lower()
    tmp_path = TEMP_DIR / f"{uuid.uuid4().hex}{ext}"
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    total_bytes = 0
    try:
        async with aiofiles.open(tmp_path, "wb") as f:
            while chunk := await file.read(UPLOAD_CHUNK_SIZE):
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File vượt quá giới hạn {MAX_UPLOAD_MB} MB.",
                    )
                await f.write(chunk)
        return tmp_path
    except Exception:
        cleanup(tmp_path)
        raise


async def run_analysis(func, *args, **kwargs):
    """Serialize CPU-heavy analysis to keep small instances responsive."""
    async with ANALYSIS_SEMAPHORE:
        return await run_in_threadpool(func, *args, **kwargs)


def cleanup(path: Path) -> None:
    try:
        if path.exists():
            os.remove(path)
    except Exception:
        pass


def _enforce_flute_only(results: dict):
    if ENABLE_FLUTE_ONLY != "1":
        return
    check = results.get("instrument_check") or {}
    score = int(check.get("score", 0) or 0)
    if score < MIN_FLUTE_SCORE:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Chỉ chấp nhận âm thanh sáo trúc.",
                "instrument_check": check,
            },
        )


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health_check():
    """Kiểm tra trạng thái server và thư viện."""
    return {
        "status": "ok",
        "crepe_available": CREPE_AVAILABLE,
        "supported_formats": list(ALLOWED_EXTENSIONS),
        "analyzers": {
            "basic": "BambooFluteAnalyzer (Librosa)",
            "advanced": "AdvancedBambooFluteAnalyzer (CREPE + YIN)" if CREPE_AVAILABLE else "AdvancedBambooFluteAnalyzer (YIN only - CREPE not installed)"
        }
    }


@app.post("/analyze/basic", tags=["Analysis"])
async def analyze_basic(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="File âm thanh cần phân tích"),
    message: str | None = Form(
        None,
        description="Mô tả bài học/nốt mục tiêu, ví dụ: 'Người dùng đang thổi nốt Đô (C5)'",
    ),
    max_duration_sec: float | None = Query(None, description="Giới hạn thời lượng đọc (giây) để tăng tốc"),
    fast: bool | None = Query(None, description="Dùng pipeline nhanh, phù hợp instance nhỏ"),
    use_llm: bool = Query(False, description="Sử dụng LLM AI để tóm tắt nhận xét (sẽ làm tăng thời gian phản hồi)"),
):
    """
    ## Phân tích cơ bản (Librosa)

    Chạy phân tích đầy đủ bằng Librosa:
    - Phân tích cao độ (YIN)
    - Đặc trưng phổ tần (Spectral Features)
    - Đặc trưng thời gian (Temporal Features)
    - MFCC
    - Phân tích hài hòa
    - Điểm chất lượng tổng thể

    **Trả về:** JSON kết quả phân tích
    """
    validate_audio_file(file)
    tmp_path = await save_upload(file)
    background_tasks.add_task(cleanup, tmp_path)

    try:
        analyzer = BambooFluteAnalyzer(str(tmp_path), max_duration_sec=_resolve_duration(max_duration_sec))
        use_fast = _to_bool(BASIC_FAST_DEFAULT) if fast is None else fast
        analysis_func = analyzer.run_fast_analysis if use_fast else analyzer.run_full_analysis
        results = await run_analysis(analysis_func)
        results["file_info"]["original_filename"] = file.filename
        _enforce_flute_only(results)
        request_context = _build_target_analysis(
            message,
            results.get("pitch_analysis", {}).get("average_frequency", 0),
        )
        _apply_target_score(results, request_context)
        results["request_context"] = request_context
        if use_llm:
            summary = summarize_basic(results)
        else:
            summary = _fallback_basic_summary(results)
        response = {
            "file_info": results.get("file_info", {}),
            "summary": summary,
            "request_context": request_context,
            "meta": {
                "analysis_mode": "fast" if use_fast else "full",
                "audio_quality_score": results.get("quality_score", {}).get("audio_quality_score"),
                "pitch_accuracy_score": results.get("quality_score", {}).get("pitch_accuracy_score"),
            },
        }
        return JSONResponse(content=safe_jsonable(response))
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Basic analysis failed")
        raise HTTPException(status_code=500, detail=f"Lỗi phân tích: {str(e)}")


@app.post("/analyze/advanced", tags=["Analysis"])
async def analyze_advanced(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="File âm thanh cần phân tích"),
    message: str | None = Form(
        None,
        description="Mô tả bài học/nốt mục tiêu, ví dụ: 'Người dùng đang thổi nốt Đô (C5)'",
    ),
    fast: bool = Query(False, description="Bật chế độ nhanh để giảm thời gian xử lý"),
    max_duration_sec: float | None = Query(None, description="Giới hạn thời lượng đọc (giây) để tăng tốc"),
    use_llm: bool = Query(False, description="Sử dụng LLM AI để tóm tắt nhận xét (sẽ làm tăng thời gian phản hồi)"),
):
    """
    ## Phân tích nâng cao (CREPE + YIN)

    Phân tích chuyên sâu hơn:
    - Phân tích pitch bằng **CREPE** (Deep Learning - nếu có)
    - Phân tích pitch bằng **YIN** algorithm
    - So sánh kết quả CREPE vs YIN
    - Phát hiện **vibrato**
    - Đặc trưng phổ tần số
    - Điểm chất lượng nâng cao

    **Trả về:** JSON kết quả phân tích nâng cao
    """
    validate_audio_file(file)
    tmp_path = await save_upload(file)
    background_tasks.add_task(cleanup, tmp_path)

    try:
        options = _resolve_advanced_options(fast, max_duration_sec)
        analyzer = AdvancedBambooFluteAnalyzer(str(tmp_path), **options)
        results = await run_analysis(analyzer.run_advanced_analysis)
        results["file_info"]["original_filename"] = file.filename
        results["meta"] = {"crepe_used": CREPE_AVAILABLE}
        _enforce_flute_only(results)
        pitch_comparison = results.get("pitch_comparison", {})
        crepe_pitch = (pitch_comparison.get("crepe") or {}).get("average_pitch", 0)
        yin_pitch = (pitch_comparison.get("yin") or {}).get("average_pitch", 0)
        request_context = _build_target_analysis(message, crepe_pitch or yin_pitch)
        _apply_target_score(results, request_context)
        results["request_context"] = request_context
        if use_llm:
            summary = summarize_advanced(results)
        else:
            summary = _fallback_advanced_summary(results)
        response = {
            "file_info": results.get("file_info", {}),
            "summary": summary,
            "meta": results.get("meta", {}),
            "request_context": request_context,
        }
        return JSONResponse(content=safe_jsonable(response))
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Advanced analysis failed")
        raise HTTPException(status_code=500, detail=f"Lỗi phân tích nâng cao: {str(e)}")


@app.post("/analyze/compare", tags=["Analysis"])
async def analyze_compare(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="File âm thanh cần phân tích"),
    message: str | None = Form(
        None,
        description="Mô tả bài học/nốt mục tiêu, ví dụ: 'Người dùng đang thổi nốt Đô (C5)'",
    ),
    fast: bool = Query(False, description="Bật chế độ nhanh cho phần nâng cao"),
    max_duration_sec: float | None = Query(None, description="Giới hạn thời lượng đọc (giây) để tăng tốc"),
):
    """
    ## So sánh Phân tích Cơ bản vs Nâng cao

    Chạy **cả hai** phiên bản và trả về kết quả so sánh:
    - Điểm tổng thể từ 2 phương pháp
    - So sánh pitch (Basic YIN vs Advanced CREPE/YIN)
    - Sự đồng thuận giữa các phương pháp
    - Đề xuất sử dụng phương pháp nào

    **Trả về:** JSON chứa kết quả cả 2 phiên bản + phân tích so sánh
    """
    validate_audio_file(file)
    tmp_path = await save_upload(file)
    background_tasks.add_task(cleanup, tmp_path)

    try:
        duration = _resolve_duration(max_duration_sec)
        basic_analyzer = BambooFluteAnalyzer(str(tmp_path), max_duration_sec=duration)
        basic_results = await run_analysis(basic_analyzer.run_full_analysis)
        basic_results["file_info"]["original_filename"] = file.filename
        _enforce_flute_only(basic_results)

        options = _resolve_advanced_options(fast, max_duration_sec)
        advanced_analyzer = AdvancedBambooFluteAnalyzer(str(tmp_path), **options)
        advanced_results = await run_analysis(advanced_analyzer.run_advanced_analysis)
        advanced_results["file_info"]["original_filename"] = file.filename

        pitch_basic = basic_results["pitch_analysis"]["average_frequency"]
        pitch_yin_adv = advanced_results.get("pitch_comparison", {}).get("yin", {}).get("average_pitch", 0)
        pitch_crepe = advanced_results.get("pitch_comparison", {}).get("crepe", {})
        pitch_crepe_val = pitch_crepe.get("average_pitch", 0) if pitch_crepe else 0
        measured_pitch = pitch_crepe_val or pitch_yin_adv or pitch_basic
        request_context = _build_target_analysis(message, measured_pitch)
        _apply_target_score(basic_results, request_context)
        _apply_target_score(advanced_results, request_context)
        basic_results["request_context"] = request_context
        advanced_results["request_context"] = request_context

        agreement = advanced_results.get("pitch_comparison", {}).get("agreement_percentage", None)

        # Recommendation
        basic_score = basic_results["quality_score"]["overall_score"]
        advanced_score = advanced_results["quality_score"]["overall_score"]
        if advanced_score > basic_score + 5:
            recommendation = "✓ Phân tích nâng cao cho điểm cao hơn đáng kể"
        elif advanced_score < basic_score - 5:
            recommendation = "⚠ Phân tích cơ bản cho điểm cao hơn - cần xem xét"
        else:
            recommendation = "✓ Kết quả 2 phiên bản tương đương"

        comparison = {
            "file_info": basic_results["file_info"],
            "score_comparison": {
                "basic_score": basic_score,
                "basic_label": basic_results["quality_score"]["quality_label"],
                "advanced_score": advanced_score,
                "advanced_label": advanced_results["quality_score"]["quality_label"],
                "difference": abs(advanced_score - basic_score),
                "recommendation": recommendation,
            },
            "pitch_comparison": {
                "basic_yin_hz": round(pitch_basic, 2),
                "advanced_yin_hz": round(pitch_yin_adv, 2),
                "advanced_crepe_hz": round(pitch_crepe_val, 2) if pitch_crepe_val else None,
                "crepe_confidence": round(pitch_crepe.get("average_confidence", 0), 4) if pitch_crepe else None,
                "crepe_vs_yin_agreement_pct": round(agreement, 2) if agreement else None,
                "vibrato_detected": pitch_crepe.get("vibrato_detected", False) if pitch_crepe else False,
                "vibrato_rate_hz": round(pitch_crepe.get("vibrato_rate", 0), 2) if pitch_crepe else None,
            },
            "basic_results": basic_results,
            "advanced_results": advanced_results,
            "meta": {"crepe_available": CREPE_AVAILABLE},
            "request_context": request_context,
        }

        return JSONResponse(content=safe_jsonable(comparison))
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Comparison analysis failed")
        raise HTTPException(status_code=500, detail=f"Lỗi so sánh: {str(e)}")


@app.post("/analyze/visualize", tags=["Visualization"])
async def analyze_visualize(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="File âm thanh cần phân tích"),
    mode: str = "basic",
    fast: bool = Query(False, description="Bật chế độ nhanh cho advanced"),
    max_duration_sec: float | None = Query(None, description="Giới hạn thời lượng đọc (giây) để tăng tốc"),
):
    """
    ## Phân tích + Trả về Biểu đồ PNG

    Chạy phân tích và trả về biểu đồ dạng **ảnh PNG** (base64 trong JSON).

    **Tham số query:**
    - `mode=basic` → dùng phân tích cơ bản (nhanh hơn)
    - `mode=advanced` → dùng phân tích nâng cao (chậm hơn, cần CREPE)

    **Trả về:** JSON gồm kết quả phân tích + ảnh PNG dạng base64
    """
    if mode not in ("basic", "advanced"):
        raise HTTPException(status_code=400, detail="mode phải là 'basic' hoặc 'advanced'")

    validate_audio_file(file)
    tmp_path = await save_upload(file)
    plot_path = TEMP_DIR / f"{uuid.uuid4().hex}_plot.png"
    background_tasks.add_task(cleanup, tmp_path)
    background_tasks.add_task(cleanup, plot_path)

    try:
        if mode == "basic":
            analyzer = BambooFluteAnalyzer(str(tmp_path), max_duration_sec=_resolve_duration(max_duration_sec))
            results = await run_analysis(analyzer.run_full_analysis)
            results["file_info"]["original_filename"] = file.filename
            _enforce_flute_only(results)
            await run_analysis(analyzer.visualize_results, save_path=str(plot_path))
        else:
            options = _resolve_advanced_options(fast, max_duration_sec)
            analyzer = AdvancedBambooFluteAnalyzer(str(tmp_path), **options)
            results = await run_analysis(analyzer.run_advanced_analysis)
            results["file_info"]["original_filename"] = file.filename
            _enforce_flute_only(results)
            await run_analysis(analyzer.visualize_advanced_results, results, save_path=str(plot_path))
            results["meta"] = {"crepe_used": CREPE_AVAILABLE}

        # Encode PNG → base64
        with open(plot_path, "rb") as img_f:
            img_b64 = base64.b64encode(img_f.read()).decode("utf-8")

        return JSONResponse(content={
            **safe_jsonable(results),
            "visualization": {
                "format": "image/png",
                "encoding": "base64",
                "data": img_b64,
            }
        })
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Visualization failed")
        raise HTTPException(status_code=500, detail=f"Lỗi tạo visualization: {str(e)}")


@app.post("/analyze/visualize/download", tags=["Visualization"])
async def analyze_visualize_download(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="File âm thanh cần phân tích"),
    mode: str = "basic",
    fast: bool = Query(False, description="Bật chế độ nhanh cho advanced"),
    max_duration_sec: float | None = Query(None, description="Giới hạn thời lượng đọc (giây) để tăng tốc"),
):
    """
    ## Download Biểu đồ PNG trực tiếp

    Tương tự `/analyze/visualize` nhưng trả về file PNG để download trực tiếp.

    **Tham số query:**
    - `mode=basic` → phân tích cơ bản
    - `mode=advanced` → phân tích nâng cao
    """
    if mode not in ("basic", "advanced"):
        raise HTTPException(status_code=400, detail="mode phải là 'basic' hoặc 'advanced'")

    validate_audio_file(file)
    tmp_path = await save_upload(file)
    plot_path = TEMP_DIR / f"{uuid.uuid4().hex}_plot.png"

    try:
        if mode == "basic":
            analyzer = BambooFluteAnalyzer(str(tmp_path), max_duration_sec=_resolve_duration(max_duration_sec))
            results = await run_analysis(analyzer.run_full_analysis)
            _enforce_flute_only(results)
            await run_analysis(analyzer.visualize_results, save_path=str(plot_path))
        else:
            options = _resolve_advanced_options(fast, max_duration_sec)
            analyzer = AdvancedBambooFluteAnalyzer(str(tmp_path), **options)
            results = await run_analysis(analyzer.run_advanced_analysis)
            _enforce_flute_only(results)
            await run_analysis(analyzer.visualize_advanced_results, results, save_path=str(plot_path))

        cleanup(tmp_path)

        original_stem = Path(file.filename).stem
        return FileResponse(
            path=str(plot_path),
            media_type="image/png",
            filename=f"{original_stem}_{mode}_analysis.png",
            background=background_tasks,
        )
    except HTTPException:
        cleanup(tmp_path)
        cleanup(plot_path)
        raise
    except Exception as e:
        cleanup(tmp_path)
        cleanup(plot_path)
        logger.exception("Visualization download failed")
        raise HTTPException(status_code=500, detail=f"Lỗi: {str(e)}")


@app.on_event("startup")
def warmup_crepe():
    if CREPE_WARMUP != "1" or not CREPE_AVAILABLE:
        return
    try:
        # Preload model weights once per process
        _ = AdvancedBambooFluteAnalyzer("warmup.wav")
        _._ensure_crepe_model_loaded()
    except Exception:
        pass


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    # pyrefly: ignore [missing-import]
    import uvicorn
    port = int(os.environ.get("PORT", 8001))
    uvicorn.run(
        "src.webhook:app",
        host="0.0.0.0",
        port=port,
        reload=True,
        log_level="info",
    )

