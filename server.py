"""
SoundTrace Backend — FastAPI + shazamio
=======================================
Install dependencies:
    pip install fastapi uvicorn python-multipart shazamio aiofiles

Run:
    uvicorn server:app --host 0.0.0.0 --port 8000 --reload

For HTTPS on mobile (required for getUserMedia):
    uvicorn server:app --host 0.0.0.0 --port 8000 --ssl-keyfile key.pem --ssl-certfile cert.pem

Generate a self-signed cert for local testing:
    openssl req -x509 -newkey rsa:4096 -keyout key.pem -out cert.pem -days 365 -nodes -subj '/CN=localhost'
"""

import os
import uuid
import asyncio
import logging
from pathlib import Path

import aiofiles
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from shazamio import Shazam

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
)
log = logging.getLogger(__name__)

# ─── App setup ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="SoundTrace API",
    description="Identify audio using shazamio",
    version="1.0.0",
)

# Allow requests from any origin so the HTML file can POST from a file:// URL
# or any domain.  Tighten this in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Temp directory for uploaded audio
TMP_DIR = Path("/tmp/soundtrace")
TMP_DIR.mkdir(parents=True, exist_ok=True)

# Allowed audio MIME types
ALLOWED_TYPES = {
    "audio/webm",
    "audio/ogg",
    "audio/mp4",
    "audio/mpeg",
    "audio/wav",
    "audio/x-wav",
    "audio/aac",
    "application/octet-stream",  # fallback some browsers send
}

MAX_FILE_SIZE_MB = 10


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {"status": "ok", "message": "SoundTrace API is running"}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/identify")
async def identify_song(file: UploadFile = File(...)):
    """
    Receive an audio recording, run it through shazamio, and return metadata.
    """

    # ── Validate ──────────────────────────────────────────────────────────────
    content_type = (file.content_type or "").lower().split(";")[0].strip()
    log.info("Received file: name=%s  type=%s", file.filename, content_type)

    if content_type not in ALLOWED_TYPES and content_type != "":
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type: {content_type}",
        )

    # ── Save to temp file ─────────────────────────────────────────────────────
    # Preserve extension so ffmpeg (used internally by shazamio) sniffs format
    original_name = file.filename or "recording.webm"
    ext = Path(original_name).suffix or ".webm"
    tmp_path = TMP_DIR / f"{uuid.uuid4()}{ext}"

    raw = await file.read()

    if len(raw) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File too large (max {MAX_FILE_SIZE_MB} MB)",
        )

    async with aiofiles.open(tmp_path, "wb") as f:
        await f.write(raw)

    log.info("Saved to %s  (%d bytes)", tmp_path, len(raw))

    # ── Shazam ────────────────────────────────────────────────────────────────
    try:
        shazam = Shazam()
        result = await shazam.recognize(str(tmp_path))
        log.info(
            "Shazam result: matches=%d",
            len(result.get("matches", [])),
        )
    except Exception as exc:
        log.exception("shazamio error")
        raise HTTPException(
            status_code=502,
            detail=f"Shazam recognition failed: {exc}",
        ) from exc
    finally:
        # Always clean up temp file
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    # ── Return ────────────────────────────────────────────────────────────────
    return JSONResponse(content=result)


# ─── Dev entry point ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
