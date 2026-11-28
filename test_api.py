"""
API tests. They run fully offline against the tiny random model from make_tiny_model.py, so they
verify the code path (validation, preprocessing, ViT encoder, decoder, generate, history, cleanup)
but NOT caption quality. Run:  cd backend && python -m pytest tests -q
"""
import io
import os
import sys
import tempfile
from pathlib import Path

import pytest
from PIL import Image

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "tests"))

TMP = Path(tempfile.mkdtemp())
from make_tiny_model import build  # noqa: E402

os.environ["VISIONCAPTION_MODEL"] = str(build(TMP / "tiny"))
os.environ["VISIONCAPTION_UPLOADS"] = str(TMP / "uploads")
os.environ["VISIONCAPTION_HISTORY"] = str(TMP / "history.json")

import app as app_module  # noqa: E402


@pytest.fixture()
def client():
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


def make_image(fmt="JPEG", size=(300, 200), mode="RGB", color=(200, 80, 40)):
    buf = io.BytesIO()
    Image.new(mode, size, color if mode == "RGB" else (200, 80, 40, 128)).save(buf, fmt)
    buf.seek(0)
    return buf


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json["status"] == "ok"


def test_upload_valid_jpg_and_png(client):
    for fmt, name, mode in (("JPEG", "a.jpg", "RGB"), ("PNG", "b.png", "RGB"), ("PNG", "c.png", "RGBA")):
        r = client.post("/api/upload", data={"image": (make_image(fmt, mode=mode), name)})
        assert r.status_code == 201, r.json
        info = r.json["info"]
        assert (info["width"], info["height"]) == (300, 200)
        assert info["size_bytes"] > 0 and len(r.json["upload_id"]) == 32


def test_rejects_wrong_extension(client):
    r = client.post("/api/upload", data={"image": (io.BytesIO(b"hello"), "x.gif")})
    assert r.status_code == 415 and "JPG" in r.json["error"]


def test_rejects_fake_image(client):
    r = client.post("/api/upload", data={"image": (io.BytesIO(b"not really an image"), "x.jpg")})
    assert r.status_code == 415 and "not a valid image" in r.json["error"]


def test_rejects_wrong_content_type(client):
    buf = make_image("GIF")
    r = client.post("/api/upload", data={"image": (buf, "x.png")})
    assert r.status_code == 415


def test_rejects_oversize(client):
    big = io.BytesIO(b"\xff\xd8" + b"0" * (11 * 1024 * 1024))
    r = client.post("/api/upload", data={"image": (big, "big.jpg")})
    assert r.status_code == 413 and "too large" in r.json["error"].lower()


def test_rejects_tiny_dimensions(client):
    r = client.post("/api/upload", data={"image": (make_image(size=(10, 10)), "t.jpg")})
    assert r.status_code == 400 and "too small" in r.json["error"]


def test_missing_file(client):
    assert client.post("/api/upload").status_code == 400
    assert client.post("/api/caption", data={}).status_code == 404


def test_caption_direct_upload_runs_real_inference_and_cleans_up(client):
    uploads = Path(os.environ["VISIONCAPTION_UPLOADS"])
    before = set(uploads.glob("*"))
    r = client.post("/api/caption", data={"image": (make_image(), "p.jpg"), "styles": "short,descriptive,detailed"})
    assert r.status_code == 200, r.json
    styles = [c["style"] for c in r.json["captions"]]
    assert styles == ["short", "descriptive", "detailed"]
    assert all(isinstance(c["text"], str) and c["text"].strip() and c["seconds"] >= 0 for c in r.json["captions"])
    lengths = [len(c["text"].split()) for c in r.json["captions"]]
    assert lengths[0] < lengths[1] < lengths[2], "short < descriptive < detailed decoding settings"
    assert r.json["total_seconds"] > 0
    assert set(uploads.glob("*")) == before, "direct-upload temp file must be deleted"


def test_caption_from_upload_id_alternatives_and_reset(client):
    up = client.post("/api/upload", data={"image": (make_image(), "p.jpg")}).json
    r = client.post("/api/caption", data={"upload_id": up["upload_id"], "styles": "descriptive", "variation": "true"})
    assert r.status_code == 200 and r.json["variation"] is True
    assert client.delete(f"/api/upload/{up['upload_id']}").json["deleted"] is True
    assert client.post("/api/caption", data={"upload_id": up["upload_id"]}).status_code == 404


def test_path_traversal_blocked(client):
    r = client.post("/api/caption", data={"upload_id": "../../etc/passwd"})
    assert r.status_code == 404


def test_bad_style(client):
    r = client.post("/api/caption", data={"image": (make_image(), "p.jpg"), "styles": "poetic"})
    assert r.status_code == 400 and "Unknown caption style" in r.json["error"]


def test_history_flow(client):
    client.delete("/api/history")
    client.post("/api/caption", data={"image": (make_image(), "one.jpg")})
    client.post("/api/caption", data={"image": (make_image("PNG"), "two.png"), "save_history": "false"})
    items = client.get("/api/history").json["items"]
    assert len(items) == 1 and items[0]["thumbnail"].startswith("data:image/jpeg;base64,")
    assert items[0]["info"]["filename"] == "one.jpg"
    assert client.delete(f"/api/history/{items[0]['id']}").json["deleted"] == 1
    client.post("/api/caption", data={"image": (make_image(), "three.jpg")})
    assert client.delete("/api/history").json["cleared"] == 1
    assert client.get("/api/history").json["items"] == []


def test_model_info_and_datasets(client):
    client.post("/api/caption", data={"image": (make_image(), "p.jpg")})
    info = client.get("/api/model-info").json
    assert info["loaded"] and info["parameters"] > 0 and "descriptive" in info["styles"]
    assert len(client.get("/api/datasets-info").json["datasets"]) == 3


def test_unknown_api_route_is_json(client):
    r = client.get("/api/nope")
    assert r.status_code == 404 and "error" in r.json


# ------------------------------------------------------------------ v2: stream, social, cache, history
def _stream(client, **data):
    r = client.post("/api/caption/stream", data=data)
    assert r.status_code == 200, r.data
    assert r.mimetype == "application/x-ndjson"
    import json as _json
    return [_json.loads(l) for l in r.data.decode().splitlines() if l.strip()]


def test_stream_emits_real_stages_in_order_then_done(client):
    up = client.post("/api/upload", data={"image": (make_image(), "s.jpg")}).json
    evs = _stream(client, upload_id=up["upload_id"], styles="short,descriptive,detailed", social="true",
                  save_history="false")
    stages = [e["stage"] for e in evs if e["event"] == "stage"]
    assert stages[:2] == ["preprocess", "encode"] and stages.count("decode") == 3 and stages[-1] == "finalize"
    assert [e["style"] for e in evs if e["event"] == "caption"] == ["short", "descriptive", "detailed"]
    done = evs[-1]
    assert done["event"] == "done" and set(done["result"]["social"]["platforms"]) == {
        "instagram", "facebook", "linkedin", "aesthetic"}
    assert done["result"]["social"]["engine"] == "template"


def test_stream_validation_errors_are_normal_json(client):
    r = client.post("/api/caption/stream", data={"upload_id": "0" * 32})
    assert r.status_code == 404 and "expired" in r.json["error"]


def test_regenerate_reuses_cached_features(client):
    up = client.post("/api/upload", data={"image": (make_image(), "c.jpg")}).json
    first = client.post("/api/caption", data={"upload_id": up["upload_id"], "styles": "short"}).json
    again = client.post("/api/caption", data={"upload_id": up["upload_id"], "styles": "short",
                                              "variation": "true"}).json
    assert first["features_cached"] is False and again["features_cached"] is True
    assert again["preprocess_seconds"] == 0 and again["encode_seconds"] == 0
    client.delete(f"/api/upload/{up['upload_id']}")


def test_encoder_reuse_matches_stock_generate(client):
    """The encoder-once decoding path must give the same text as BLIP's own generate()."""
    from PIL import Image as _I
    cm = app_module.caption_model
    cm.load()
    img = _I.new("RGB", (120, 90), (30, 120, 200))
    for style in ("short", "descriptive"):
        pv = cm._processor(images=img, return_tensors="pt")["pixel_values"].to(cm.device)
        fast = cm._decode(pv, cm._encode(pv), style, False)
        ids = cm._model.generate(pixel_values=pv, **cm._decoder_cfg(style, False))
        assert fast == cm._finish(cm._processor.batch_decode(ids, skip_special_tokens=True)[0])
        assert cm._fast_decode, "fast path should be active"


def test_social_endpoint_and_errors(client):
    body = {"descriptions": {"short": "A cat on a sofa."}, "tone": "casual", "length": "short", "emoji": False,
            "platforms": ["instagram"], "seed": 4}
    r = client.post("/api/social", json=body)
    assert r.status_code == 200 and list(r.json["platforms"]) == ["instagram"] and r.json["seed"] == 4
    assert client.post("/api/social", json={"descriptions": {}}).status_code == 400
    assert client.post("/api/social", json={**body, "tone": "rude"}).status_code == 400
    assert client.post("/api/social", data="nope").status_code == 400


def test_social_saved_in_history_and_patchable(client):
    client.delete("/api/history")
    r = client.post("/api/caption", data={"image": (make_image(), "h.jpg"), "social": "true", "tone": "funny",
                                          "length": "long", "emoji": "false"}).json
    assert r["social"]["options"] == {"tone": "funny", "length": "long", "emoji": False}
    hid = r["history_id"]
    saved = client.get(f"/api/history/{hid}").json
    assert saved["social"]["platforms"]["instagram"]["caption"] == r["social"]["platforms"]["instagram"]["caption"]
    new_social = client.post("/api/social", json={"descriptions": {"short": "x y z"}, "tone": "casual"}).json
    patched = client.patch(f"/api/history/{hid}", json={"social": new_social, "captions": [
        {"style": "short", "text": "Edited text.", "seconds": 0.5}]}).json
    assert patched["social"]["options"]["tone"] == "casual"
    items = client.get("/api/history").json["items"]
    assert items[0]["captions"][0]["text"] == "Edited text." and items[0]["social"]["options"]["tone"] == "casual"
    assert client.patch("/api/history/nope", json={}).status_code == 404
    assert client.get("/api/history/nope").status_code == 404
    assert client.delete(f"/api/history/{hid}").json["deleted"] == 1


def test_caption_without_social_is_unchanged(client):
    r = client.post("/api/caption", data={"image": (make_image(), "n.jpg"), "save_history": "false"}).json
    assert "social" not in r and "captions" in r


def test_health_reports_social_engine(client):
    assert client.get("/api/health").json["social_engine"]["engine"] in ("template", "llm")
