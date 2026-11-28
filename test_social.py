"""Social caption layer tests. No model and no network needed."""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import social  # noqa: E402

DESC = {"short": "A dog running on the beach.",
        "descriptive": "A brown dog running along a sandy beach near the water.",
        "detailed": "A brown dog is running along a sandy beach next to the ocean with waves in the background."}
EMOJI_RE = re.compile("[\U0001F000-\U0001FFFF\u2600-\u27BF\uFE0F]")


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    for k in ("PROVIDER", "API_KEY", "MODEL", "BASE_URL"):
        monkeypatch.delenv("VISIONCAPTION_LLM_" + k, raising=False)


def test_template_engine_is_labelled_honestly():
    r = social.generate(DESC)
    assert r["engine"] == "template" and "not an LLM" in r["engine_label"]
    assert set(r["platforms"]) == set(social.PLATFORMS)


@pytest.mark.parametrize("tone", social.TONES)
@pytest.mark.parametrize("length", social.LENGTHS)
def test_every_tone_and_length_gives_text_for_every_platform(tone, length):
    r = social.generate(DESC, tone=tone, length=length, emoji=True, seed=3)
    for p in social.PLATFORMS:
        assert r["platforms"][p]["caption"].strip(), (tone, length, p)


def test_captions_use_only_the_description():
    r = social.generate(DESC, tone="casual", length="medium", seed=1)
    assert "brown dog running along a sandy beach" in r["platforms"]["instagram"]["caption"].lower()
    r = social.generate(DESC, tone="minimalist", length="short", emoji=False, seed=1)
    assert "dog running on the beach" in r["platforms"]["aesthetic"]["caption"].lower()


def test_emoji_preference_and_linkedin_never_gets_emoji():
    with_e = social.generate(DESC, tone="casual", emoji=True, seed=2)
    without = social.generate(DESC, tone="casual", emoji=False, seed=2)
    assert EMOJI_RE.search(with_e["platforms"]["instagram"]["caption"])
    assert not any(EMOJI_RE.search(v["caption"]) for v in without["platforms"].values())
    assert not EMOJI_RE.search(with_e["platforms"]["linkedin"]["caption"])


def test_hashtags_come_from_the_content_and_avoid_generic_ones():
    r = social.generate(DESC)
    tags = r["hashtags"]
    assert 10 <= len(tags) <= 15
    assert "#dog" in tags and "#beach" in tags
    assert not {"#love", "#instagood", "#followme", "#like4like", "#photooftheday"} & {t.lower() for t in tags[:8]}
    assert all(re.fullmatch(r"#[a-z0-9]+", t) for t in tags)
    assert len(r["platforms"]["instagram"]["hashtags"]) >= 10
    assert 3 <= len(r["platforms"]["linkedin"]["hashtags"]) <= 5


def test_people_are_not_turned_into_identity_hashtags():
    r = social.generate({"short": "A woman sitting at a desk with a laptop."})
    assert "#woman" not in r["hashtags"] and "#laptop" in r["hashtags"]
    assert any("workplace" in t or "technology" in t for t in r["platforms"]["linkedin"]["hashtags"])


def test_seed_is_reproducible_and_regenerate_can_differ():
    a = social.generate(DESC, tone="funny", seed=5)["platforms"]["instagram"]["caption"]
    b = social.generate(DESC, tone="funny", seed=5)["platforms"]["instagram"]["caption"]
    assert a == b
    seen = {social.generate(DESC, tone="funny", seed=s)["platforms"]["instagram"]["caption"] for s in range(30)}
    assert len(seen) > 1


@pytest.mark.parametrize("kwargs,msg", [
    ({"tone": "angry"}, "Unknown tone"), ({"length": "huge"}, "Unknown length"),
    ({"platforms": ["myspace"]}, "Unknown platform"), ({"descriptions": {}}, "no image description")])
def test_validation(kwargs, msg):
    args = {"descriptions": DESC, **kwargs}
    with pytest.raises(social.SocialError, match=msg):
        social.generate(**args)


def _enable_llm(monkeypatch, provider="anthropic"):
    monkeypatch.setenv("VISIONCAPTION_LLM_PROVIDER", provider)
    monkeypatch.setenv("VISIONCAPTION_LLM_API_KEY", "sk-test")


def test_llm_engine_is_used_when_configured(monkeypatch):
    _enable_llm(monkeypatch)
    calls = {}

    def fake_post(url, headers, payload, timeout):
        calls.update(url=url, headers=headers, payload=payload)
        body = {p: {"caption": f"{p} caption 🎉", "hashtags": ["#dog", "beach", "#bad tag!"]} for p in social.PLATFORMS}
        import json
        return {"content": [{"type": "text", "text": "```json\n" + json.dumps(body) + "\n```"}]}

    monkeypatch.setattr(social, "_http_post_json", fake_post)
    r = social.generate(DESC, tone="funny", emoji=False)
    assert r["engine"] == "llm" and calls["url"].endswith("/v1/messages")
    assert calls["headers"]["x-api-key"] == "sk-test"
    assert "dog running on the beach" in calls["payload"]["messages"][0]["content"].lower()
    assert r["platforms"]["instagram"]["hashtags"] == ["#dog", "#beach", "#badtag"]
    assert "🎉" not in r["platforms"]["linkedin"]["caption"]
    assert "sk-test" not in str(r)


def test_openai_compatible_provider(monkeypatch):
    _enable_llm(monkeypatch, "openai")
    import json
    body = {p: {"caption": "x", "hashtags": ["#a1b"]} for p in social.PLATFORMS}
    monkeypatch.setattr(social, "_http_post_json", lambda u, h, p, t: (
        {"choices": [{"message": {"content": json.dumps(body)}}]} if u.endswith("/chat/completions") else 1 / 0))
    assert social.generate(DESC)["engine"] == "llm"


def test_llm_failure_falls_back_to_templates_and_says_so(monkeypatch):
    _enable_llm(monkeypatch)

    def boom(*a, **k):
        raise TimeoutError("timed out")
    monkeypatch.setattr(social, "_http_post_json", boom)
    r = social.generate(DESC)
    assert r["engine"] == "template" and "TimeoutError" in r["llm_error"]
    assert r["platforms"]["instagram"]["caption"]
