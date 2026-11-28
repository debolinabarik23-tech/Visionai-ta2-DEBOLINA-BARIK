"""
app.py - Flask REST API for VisionCaption AI
============================================

Endpoints
---------
GET    /api/health            service + model status
POST   /api/upload            validate an image, store it temporarily, return file info + upload_id
DELETE /api/upload/<id>       delete a temporary upload (used by the Reset button)
POST   /api/caption           run BLIP on an image (multipart `image` OR form field `upload_id`)
                              optional form fields: social=true, tone, length, emoji
POST   /api/caption/stream    same as /api/caption but streams REAL pipeline stages as NDJSON lines
POST   /api/social            (re)generate Instagram/Facebook/LinkedIn/Aesthetic captions from descriptions
GET    /api/history/<id>      one saved entry
PATCH  /api/history/<id>      update the saved captions / social captions of an entry
GET    /api/history           list saved captions
DELETE /api/history           clear all history
DELETE /api/history/<id>      delete one history entry
GET    /api/model-info        model + pipeline details
GET    /api/datasets-info     supported datasets (documentation)

Run:  python app.py        (development)       http://127.0.0.1:5000
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context
from flask_cors import CORS
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

import image_processing as ip
import social
from model import STYLE_CONFIGS, CaptionModel, ModelLoadError

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
UPLOAD_DIR = Path(os.environ.get("VISIONCAPTION_UPLOADS", ROOT_DIR / "uploads"))
HISTORY_FILE = Path(os.environ.get("VISIONCAPTION_HISTORY", BASE_DIR / "history.json"))
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
MAX_HISTORY = 100

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("visioncaption")

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = ip.MAX_FILE_BYTES + 1024 * 1024   # headroom for multipart overhead
CORS(app, origins=os.environ.get("VISIONCAPTION_CORS", "http://localhost:5173,http://127.0.0.1:5173").split(","))

caption_model = CaptionModel()
_started = time.time()


# --------------------------------------------------------------------------- #
# History store (JSON file guarded by a lock)
# --------------------------------------------------------------------------- #
_history_lock = threading.Lock()


def _read_history() -> list:
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (json.JSONDecodeError, OSError):
        log.warning("History file unreadable; starting empty.")
        return []


def _write_history(items: list) -> None:
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = HISTORY_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    tmp.replace(HISTORY_FILE)                                  # atomic swap


def _error(message: str, status: int):
    return jsonify({"error": message}), status


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": caption_model.loaded,
        "model_id": caption_model.model_id,
        "device": caption_model.device,
        "model_error": caption_model.last_error,
        "uptime_seconds": round(time.time() - _started, 1),
        "social_engine": social.engine_info(),
    })


@app.post("/api/upload")
def upload():
    ip.cleanup_expired(UPLOAD_DIR)
    raw, name = ip.validate_upload(request.files.get("image"))
    image = ip.load_rgb(raw)                                    # also checks dimensions
    fmt = "PNG" if name.lower().endswith("png") else "JPEG"
    info = ip.analyse(image, name, fmt, len(raw))
    upload_id = ip.save_temp(raw, UPLOAD_DIR, name.rsplit(".", 1)[-1].lower())
    return jsonify({"upload_id": upload_id, "info": info.to_dict()}), 201


@app.delete("/api/upload/<upload_id>")
def delete_upload(upload_id: str):
    caption_model.forget(upload_id)
    return jsonify({"deleted": ip.delete_temp(upload_id, UPLOAD_DIR)})


def _flag(name: str, default: str = "false") -> bool:
    return request.form.get(name, default).lower() in ("1", "true", "yes", "on")


def _load_request_image():
    """Resolve the image of a caption request -> (image, info, upload_id_or_None).

    A direct upload is decoded straight into memory and never kept on disk. An id from
    /api/upload is kept (so regenerate works) until Reset or the TTL expires.
    """
    if request.files.get("image"):
        raw, name = ip.validate_upload(request.files["image"])
        temp_id = None
    else:
        upload_id = request.form.get("upload_id", "")
        path = ip.find_temp(upload_id, UPLOAD_DIR)
        if path is None:
            raise ip.ImageValidationError("Image not found or expired. Please upload it again.", 404)
        raw, name, temp_id = path.read_bytes(), request.form.get("filename", path.name), upload_id
    image = ip.load_rgb(raw)
    fmt = "PNG" if raw[:8] == b"\x89PNG\r\n\x1a\n" else "JPEG"
    return image, ip.analyse(image, name, fmt, len(raw)), temp_id


def _social_for(captions: list, opts: dict):
    descriptions = {c["style"]: c["text"] for c in captions if c.get("text")}
    try:
        return social.generate(descriptions, **opts), None
    except social.SocialError as exc:
        return None, str(exc)


def _social_opts() -> dict:
    return {"tone": request.form.get("tone"), "length": request.form.get("length"),
            "emoji": request.form.get("emoji")}


def _finish_result(result: dict, image, info, temp_id, variation: bool, save: bool,
                   want_social: bool, opts: dict) -> dict:
    """Attach file info, social captions and the history id to a model result."""
    result["info"] = info.to_dict()
    result["upload_id"] = temp_id
    if want_social:
        result["social"], result["social_error"] = _social_for(result["captions"], opts)
    if save:
        entry = {
            "id": uuid.uuid4().hex,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "thumbnail": ip.make_thumbnail_data_url(image),
            "info": result["info"],
            "captions": result["captions"],
            "social": result.get("social"),
            "total_seconds": result["total_seconds"],
            "model_id": result["model_id"],
            "variation": variation,
        }
        with _history_lock:
            items = _read_history()
            items.insert(0, entry)
            _write_history(items[:MAX_HISTORY])
        result["history_id"] = entry["id"]
    return result


@app.post("/api/caption")
def caption():
    ip.cleanup_expired(UPLOAD_DIR)
    styles = _parse_styles()
    variation, save, want_social = _flag("variation"), _flag("save_history", "true"), _flag("social")
    opts = _social_opts()
    if want_social:
        social.normalise_options(**opts)                      # fail early with a clear 400
    image, info, temp_id = _load_request_image()
    result = caption_model.caption(image, styles, variation=variation, cache_key=temp_id)
    return jsonify(_finish_result(result, image, info, temp_id, variation, save, want_social, opts))


def _ndjson(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False) + "\n"


@app.post("/api/caption/stream")
def caption_stream():
    """Same work as /api/caption, but every line is a real event from the running pipeline."""
    ip.cleanup_expired(UPLOAD_DIR)
    styles = _parse_styles()
    variation, save, want_social = _flag("variation"), _flag("save_history", "true"), _flag("social")
    opts = _social_opts()
    if want_social:
        social.normalise_options(**opts)
    image, info, temp_id = _load_request_image()              # validation errors are normal JSON 4xx

    def events():
        try:
            if not caption_model.loaded:
                yield _ndjson({"event": "stage", "stage": "model_load"})
                caption_model.load()
            for ev in caption_model.pipeline(image, styles, variation=variation, cache_key=temp_id):
                if ev["event"] != "done":
                    yield _ndjson(ev)
                    continue
                if want_social:
                    yield _ndjson({"event": "stage", "stage": "finalize"})
                result = _finish_result(ev["result"], image, info, temp_id, variation, save, want_social, opts)
                yield _ndjson({"event": "done", "result": result})
        except ModelLoadError as exc:
            log.error("Model load failed: %s", exc)
            yield _ndjson({"event": "error", "error": str(exc), "status": 503})
        except Exception:                                     # noqa: BLE001 - reported to the client as JSON
            log.exception("Unhandled error while streaming captions")
            yield _ndjson({"event": "error", "error": "Something went wrong on the server while processing your image.",
                           "status": 500})

    return Response(stream_with_context(events()), mimetype="application/x-ndjson",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/social")
def social_captions():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise social.SocialError("Send a JSON body with 'descriptions', 'tone', 'length' and 'emoji'.")
    result = social.generate(body.get("descriptions"), tone=body.get("tone"), length=body.get("length"),
                             emoji=body.get("emoji"), platforms=body.get("platforms"), seed=body.get("seed"))
    return jsonify(result)


def _parse_styles() -> list:
    raw = request.form.getlist("styles") or request.args.getlist("styles")
    styles = [s.strip().lower() for chunk in raw for s in chunk.split(",") if s.strip()]
    styles = styles or ["short", "descriptive", "detailed"]
    bad = [s for s in styles if s not in STYLE_CONFIGS]
    if bad:
        raise ip.ImageValidationError(
            f"Unknown caption style: {', '.join(bad)}. Choose from {', '.join(STYLE_CONFIGS)}.")
    return list(dict.fromkeys(styles))


@app.get("/api/history")
def history():
    with _history_lock:
        return jsonify({"items": _read_history()})


@app.get("/api/history/<entry_id>")
def history_entry(entry_id: str):
    with _history_lock:
        for item in _read_history():
            if item.get("id") == entry_id:
                return jsonify(item)
    return _error("History entry not found.", 404)


@app.patch("/api/history/<entry_id>")
def update_history_entry(entry_id: str):
    """Persist regenerated captions / social captions for an existing entry."""
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return _error("Send a JSON body.", 400)
    with _history_lock:
        items = _read_history()
        for item in items:
            if item.get("id") != entry_id:
                continue
            if isinstance(body.get("social"), dict):
                item["social"] = body["social"]
            if isinstance(body.get("captions"), list):
                for upd in body["captions"]:
                    for cap in item["captions"]:
                        if cap["style"] == upd.get("style") and isinstance(upd.get("text"), str):
                            cap["text"] = upd["text"][:1000]
                            cap["seconds"] = upd.get("seconds", cap.get("seconds"))
            _write_history(items)
            return jsonify(item)
    return _error("History entry not found.", 404)


@app.delete("/api/history")
def clear_history():
    with _history_lock:
        count = len(_read_history())
        _write_history([])
    return jsonify({"cleared": count})


@app.delete("/api/history/<entry_id>")
def delete_history_entry(entry_id: str):
    with _history_lock:
        items = _read_history()
        kept = [i for i in items if i.get("id") != entry_id]
        _write_history(kept)
    return jsonify({"deleted": len(items) - len(kept)})


@app.get("/api/model-info")
def model_info():
    return jsonify(caption_model.info())


@app.get("/api/datasets-info")
def datasets_info():
    return jsonify({"datasets": DATASETS_INFO,
                    "note": "Datasets are NOT downloaded by the web app. See README -> Dataset "
                            "information for how to download and use them with dataset.py/train.py."})


DATASETS_INFO = [
    {"name": "Flickr8k", "images": 8091, "captions_per_image": 5, "size": "~1 GB",
     "description": "Small everyday-scene dataset. Best choice for a quick fine-tuning demo on a laptop or free GPU.",
     "official_splits": "6,000 train / 1,000 validation / 1,000 test",
     "url": "https://www.kaggle.com/datasets/adityajn105/flickr8k"},
    {"name": "Flickr30k", "images": 31783, "captions_per_image": 5, "size": "~4.4 GB",
     "description": "Larger people-and-activities dataset. Good for a stronger fine-tune.",
     "official_splits": "No single official split; a seeded 80/10/10 split is used",
     "url": "https://www.kaggle.com/datasets/adityajn105/flickr30k"},
    {"name": "MS COCO Captions", "images": 123287, "captions_per_image": 5, "size": "~19 GB (2014/2017 images)",
     "description": "The standard benchmark for image captioning (80 object categories in complex scenes).",
     "official_splits": "train2017 / val2017 official; val is split into validation and test here",
     "url": "https://cocodataset.org/#download"},
]


# --------------------------------------------------------------------------- #
# Static frontend (optional: after `npm run build` the UI is served at /)
# --------------------------------------------------------------------------- #
@app.get("/", defaults={"path": ""})
@app.get("/<path:path>")
def frontend(path: str):
    if path.startswith("api/"):
        return _error("Not found.", 404)
    if FRONTEND_DIST.is_dir():
        target = FRONTEND_DIST / path
        if path and target.is_file():
            return send_from_directory(FRONTEND_DIST, path)
        return send_from_directory(FRONTEND_DIST, "index.html")
    return jsonify({"message": "VisionCaption AI API is running. Start the React frontend "
                               "(see README) or run `npm run build` in frontend/ to serve it here."})


# --------------------------------------------------------------------------- #
# Error handling - every error is returned as JSON {"error": "..."}
# --------------------------------------------------------------------------- #
@app.errorhandler(ip.ImageValidationError)
def handle_validation(e):
    return _error(str(e), e.status)


@app.errorhandler(social.SocialError)
def handle_social(e):
    return _error(str(e), 400)


@app.errorhandler(ModelLoadError)
def handle_model_load(e):
    log.error("Model load failed: %s", e)
    return _error(str(e), 503)


@app.errorhandler(RequestEntityTooLarge)
def handle_too_large(_):
    return _error(f"File is too large. Maximum size is {ip.MAX_FILE_BYTES // (1024 * 1024)} MB.", 413)


@app.errorhandler(HTTPException)
def handle_http(e):
    return _error(e.description or e.name, e.code or 500)


@app.errorhandler(Exception)
def handle_unexpected(e):
    log.exception("Unhandled error")
    return _error("Something went wrong on the server while processing your image.", 500)


if __name__ == "__main__":
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    ip.cleanup_expired(UPLOAD_DIR, ttl=0)                     # remove leftovers from earlier runs
    if os.environ.get("VISIONCAPTION_PRELOAD", "1") == "1":   # warm the model so the first request is fast
        def _warm():
            try:
                caption_model.load()
                log.info("Model ready on %s in %.1fs", caption_model.device, caption_model.load_seconds)
            except ModelLoadError as exc:
                log.error("Preload failed (will retry on first request): %s", exc)
        threading.Thread(target=_warm, daemon=True).start()
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)),
            debug=False, threaded=True)
