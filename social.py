"""
social.py - Social Media Caption Studio (text-generation layer)
================================================================

BLIP stays the *only* image-understanding model. This module never looks at pixels: it receives
the captions BLIP already produced (short / descriptive / detailed) and turns that text into
platform-specific posts. Because of that, every post can only talk about what BLIP actually said.

Two engines
-----------
``llm``       An external LLM, used ONLY when you configure it with environment variables (the API
              key lives on the server and is never sent to the browser):

                  VISIONCAPTION_LLM_PROVIDER   anthropic | openai        (openai = any OpenAI-compatible API)
                  VISIONCAPTION_LLM_API_KEY    secret key
                  VISIONCAPTION_LLM_MODEL      optional model id
                  VISIONCAPTION_LLM_BASE_URL   optional, for OpenAI-compatible servers
                  VISIONCAPTION_LLM_TIMEOUT    optional seconds (default 25)

``template``  A rule-based fallback. It wraps BLIP's own wording in tone-specific openers and
              closers. It is NOT an LLM and the API/UI always say so (``engine`` field).

If the LLM call fails for any reason, the request still succeeds with the template engine and the
response carries ``llm_error`` so the UI can tell the user what happened.

Nothing here invents events, places, people's identities or feelings: templates only use generic,
non-factual wording around the description, and the LLM is instructed to do the same.
"""
from __future__ import annotations

import json
import logging
import os
import random
import re
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional

log = logging.getLogger("visioncaption.social")

PLATFORMS = ("instagram", "facebook", "linkedin", "aesthetic")
TONES = ("aesthetic", "funny", "professional", "emotional", "casual", "inspirational", "minimalist")
LENGTHS = ("short", "medium", "long")
MAX_DESC_CHARS = 600


class SocialError(ValueError):
    """Invalid request for social caption generation (maps to HTTP 400)."""


# --------------------------------------------------------------------------- #
# Options / input validation
# --------------------------------------------------------------------------- #
def normalise_options(tone=None, length=None, emoji=None) -> dict:
    tone = (tone or "aesthetic").strip().lower()
    length = (length or "medium").strip().lower()
    if tone not in TONES:
        raise SocialError(f"Unknown tone '{tone}'. Choose from {', '.join(TONES)}.")
    if length not in LENGTHS:
        raise SocialError(f"Unknown length '{length}'. Choose from {', '.join(LENGTHS)}.")
    if isinstance(emoji, str):
        emoji = emoji.strip().lower() in ("1", "true", "yes", "on")
    return {"tone": tone, "length": length, "emoji": True if emoji is None else bool(emoji)}


def normalise_descriptions(descriptions: Optional[dict]) -> Dict[str, str]:
    if not isinstance(descriptions, dict):
        raise SocialError("Send the generated image descriptions in a 'descriptions' object.")
    out = {}
    for key in ("short", "descriptive", "detailed"):
        value = descriptions.get(key)
        if isinstance(value, str) and value.strip():
            out[key] = re.sub(r"\s+", " ", value.strip())[:MAX_DESC_CHARS]
    if not out:
        raise SocialError("There is no image description to build social captions from.")
    return out


def normalise_platforms(platforms) -> List[str]:
    if not platforms:
        return list(PLATFORMS)
    if isinstance(platforms, str):
        platforms = [p for p in platforms.split(",") if p.strip()]
    bad = [p for p in platforms if p not in PLATFORMS]
    if bad:
        raise SocialError(f"Unknown platform: {', '.join(map(str, bad))}. Choose from {', '.join(PLATFORMS)}.")
    return list(dict.fromkeys(platforms))


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
def _core(text: str) -> str:
    """Lower-case description without the final full stop: 'A dog on a beach.' -> 'a dog on a beach'."""
    text = text.strip().rstrip(".!?… ").strip()
    return text[:1].lower() + text[1:] if text else text


def _sentence(text: str) -> str:
    text = text.strip().rstrip(".!?… ").strip()
    return (text[:1].upper() + text[1:] + ".") if text else ""


def _trim_words(text: str, limit: int) -> str:
    words = text.split()
    return text if len(words) <= limit else " ".join(words[:limit]).rstrip(",;:") 


# --------------------------------------------------------------------------- #
# Hashtags - derived from the words BLIP actually used
# --------------------------------------------------------------------------- #
_STOP = set("""a an the of on in with and at is are was were be to from by for into onto over under near
next front back behind beside between among up down out off it its this that these those there their his her
them they he she we you i as or but not no very some any other both each one two three four five six
while which who whom whose what when where has have had having does do doing can could will would
picture image photo photograph view shot scene looking looks looked appears appear seen showing shows
large small big little middle side top bottom left right close around across along through during
sitting standing holding wearing walking running playing riding laying lying posing smiling eating drinking
being getting getting going coming taking making using wearing carrying pointing watching
man men woman women boy girl person people child children lady guy gentleman kid kids someone
many several few lot lots piece pair group bunch full empty open closed old new young
background foreground surface area part edge scene together another while behind
""".split())

_CONCEPTS = {
    # word: (emoji, hashtags)
    "dog": ("🐶", ["dog", "dogsofinstagram", "doglovers"]),
    "dogs": ("🐶", ["dogs", "dogsofinstagram"]),
    "puppy": ("🐶", ["puppy", "puppylove"]),
    "cat": ("🐱", ["cat", "catsofinstagram", "catlovers"]),
    "cats": ("🐱", ["cats", "catsofinstagram"]),
    "kitten": ("🐱", ["kitten", "kittensofinstagram"]),
    "horse": ("🐴", ["horse", "horsesofinstagram"]),
    "bird": ("🐦", ["bird", "birdphotography"]),
    "birds": ("🐦", ["birds", "birdphotography"]),
    "beach": ("🏖️", ["beach", "beachvibes", "seaside"]),
    "ocean": ("🌊", ["ocean", "seascape"]),
    "sea": ("🌊", ["sea", "seascape"]),
    "water": ("💧", ["water", "waterscape"]),
    "lake": ("🏞️", ["lake", "lakeview"]),
    "river": ("🏞️", ["river", "riverside"]),
    "mountain": ("⛰️", ["mountain", "mountainview"]),
    "mountains": ("⛰️", ["mountains", "mountainview"]),
    "snow": ("❄️", ["snow", "winterscene"]),
    "forest": ("🌲", ["forest", "forestwalk"]),
    "tree": ("🌳", ["tree", "naturephotography"]),
    "trees": ("🌳", ["trees", "naturephotography"]),
    "flower": ("🌸", ["flower", "flowerphotography"]),
    "flowers": ("🌸", ["flowers", "flowerphotography"]),
    "garden": ("🌿", ["garden", "gardenphotography"]),
    "sunset": ("🌅", ["sunset", "sunsetphotography"]),
    "sunrise": ("🌄", ["sunrise", "sunrisephotography"]),
    "sky": ("☁️", ["sky", "skyphotography"]),
    "city": ("🏙️", ["city", "cityscape", "urbanphotography"]),
    "building": ("🏢", ["architecture", "buildings"]),
    "buildings": ("🏢", ["architecture", "buildings"]),
    "street": ("🛣️", ["street", "streetphotography"]),
    "bridge": ("🌉", ["bridge", "bridgephotography"]),
    "car": ("🚗", ["car", "carphotography"]),
    "bus": ("🚌", ["bus", "citytransport"]),
    "train": ("🚆", ["train", "traintravel"]),
    "bike": ("🚲", ["bike", "cycling"]),
    "bicycle": ("🚲", ["bicycle", "cycling"]),
    "boat": ("⛵", ["boat", "boating"]),
    "ship": ("🚢", ["ship", "maritime"]),
    "food": ("🍽️", ["food", "foodphotography"]),
    "pizza": ("🍕", ["pizza", "foodphotography"]),
    "cake": ("🍰", ["cake", "dessert"]),
    "coffee": ("☕", ["coffee", "coffeetime"]),
    "tea": ("🍵", ["tea", "teatime"]),
    "fruit": ("🍎", ["fruit", "foodphotography"]),
    "table": ("🍽️", []),
    "laptop": ("💻", ["laptop", "technology"]),
    "computer": ("💻", ["computer", "technology"]),
    "office": ("🏢", ["office", "workplace"]),
    "desk": ("🖥️", ["desk", "workspace"]),
    "meeting": ("📋", ["meeting", "collaboration"]),
    "conference": ("🎤", ["conference", "networking"]),
    "presentation": ("📊", ["presentation"]),
    "stage": ("🎤", ["stage", "livestage"]),
    "team": ("🤝", ["team", "teamwork"]),
    "book": ("📚", ["book", "reading"]),
    "books": ("📚", ["books", "reading"]),
    "guitar": ("🎸", ["guitar", "music"]),
    "piano": ("🎹", ["piano", "music"]),
    "camera": ("📷", ["camera", "photography"]),
    "park": ("🌳", ["park", "parkwalk"]),
    "field": ("🌾", ["field", "countryside"]),
    "grass": ("🌱", ["grass", "greenery"]),
    "road": ("🛣️", ["road", "roadtrip"]),
}

_WORK_WORDS = {"laptop", "computer", "office", "desk", "meeting", "conference", "presentation",
               "stage", "team", "microphone", "podium", "suit", "business", "classroom", "whiteboard"}
_TONE_EMOJI = {"aesthetic": "✨", "funny": "😄", "emotional": "💫", "casual": "😊",
               "inspirational": "🌟", "professional": "", "minimalist": ""}
_PAD_TAGS = ["photography", "photooftheday", "visualstories"]          # only used to reach 10 tags
_COLORS = {"red", "blue", "green", "yellow", "orange", "pink", "purple", "white", "black", "brown", "gray",
           "grey", "golden", "silver"}


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z]+", text.lower())


def extract_concepts(descriptions: Dict[str, str]) -> dict:
    """Words, bigrams and known concepts that appear in the descriptions (nothing is added)."""
    order: List[str] = []
    freq: Dict[str, int] = {}
    for key in ("short", "descriptive", "detailed"):
        for w in _words(descriptions.get(key, "")):
            if len(w) < 3 or w in _STOP or w.endswith("ing") and w not in _CONCEPTS:
                continue
            if w not in freq:
                order.append(w)
            freq[w] = freq.get(w, 0) + 1
    # colour + noun bigrams from the short/descriptive caption ("red car" -> #redcar)
    bigrams: List[str] = []
    base = _words(descriptions.get("short") or descriptions.get("descriptive") or "")
    for a, b in zip(base, base[1:]):
        if a in _COLORS and b not in _STOP and len(b) > 2 and not b.endswith("ing"):
            bigrams.append(a + b)
    ranked = sorted(order, key=lambda w: (-freq[w], order.index(w)))
    concepts = [w for w in ranked if w in _CONCEPTS]
    return {"ranked": ranked, "concepts": concepts, "bigrams": bigrams,
            "work": [w for w in ranked if w in _WORK_WORDS]}


def build_hashtags(descriptions: Dict[str, str], limit: int = 15, minimum: int = 10) -> dict:
    info = extract_concepts(descriptions)
    tags: List[str] = []

    def add(tag: str):
        tag = re.sub(r"[^a-z0-9]", "", tag.lower())
        if 3 <= len(tag) <= 30 and tag not in tags:
            tags.append(tag)

    for b in info["bigrams"]:
        add(b)
    for w in info["concepts"]:                 # curated tags for things that are really in the text
        for t in _CONCEPTS[w][1]:
            add(t)
    for w in info["ranked"]:                   # the description's own content words
        add(w)
    if len(tags) < minimum:                    # last resort, neutral photography tags
        for t in _PAD_TAGS:
            if len(tags) >= minimum:
                break
            add(t)
    tags = tags[:limit]
    return {"tags": ["#" + t for t in tags], "info": info}


def _plain(tags: List[str]) -> List[str]:
    """Drop Instagram-culture tags (#dogsofinstagram, #beachvibes, #doglovers) for other platforms."""
    return [t for t in tags if not re.search(r"instagram|vibes|lovers|love$", t)]


def _platform_tags(platform: str, all_tags: List[str], info: dict) -> List[str]:
    if platform == "instagram":
        return all_tags[:15]
    plain = _plain(all_tags)
    if platform == "linkedin":
        work = []
        for w in info["work"]:
            work += ["#" + t for t in _CONCEPTS.get(w, ("", [w]))[1]]
        merged = list(dict.fromkeys(_plain(work) + plain))[:4]
        for pad in ("#photography", "#visualstorytelling"):
            if len(merged) < 3 and pad not in merged:
                merged.append(pad)
        return merged
    return plain[:4] if platform == "facebook" else all_tags[:4] if len(plain) < 4 else plain[:4]


def _emojis(info: dict, tone: str, enabled: bool, platform: str) -> List[str]:
    if not enabled or platform == "linkedin" or tone in ("professional", "minimalist"):
        return []
    found = [_CONCEPTS[w][0] for w in info["concepts"] if _CONCEPTS[w][0]]
    found = list(dict.fromkeys(found))[: 2 if platform == "instagram" else 1]
    tone_e = _TONE_EMOJI.get(tone, "")
    if tone_e and tone_e not in found:
        found.append(tone_e)
    return found[: 3 if platform == "instagram" else 2]


# --------------------------------------------------------------------------- #
# Template engine (fallback). The wording around the description is deliberately generic.
# --------------------------------------------------------------------------- #
_HOOKS = {
    "aesthetic": ["Soft moments, saved.", "A frame worth keeping.", "Quietly beautiful."],
    "funny": ["Caption contest, anyone?", "No context needed.", "Behold, a photo."],
    "professional": ["Sharing a snapshot.", "A quick visual update.", "From the camera roll."],
    "emotional": ["Some pictures say more than words.", "A frame to hold on to.", "Worth remembering."],
    "casual": ["Quick snap!", "Just sharing this one.", "Look what I found in my camera roll."],
    "inspirational": ["Look closely, there is a story in every frame.", "Notice the small things.", "Every picture starts a story."],
    "minimalist": ["", "", ""],
}
_CLOSERS = {
    "aesthetic": ["Save this for later.", "More frames soon.", "Tell me what you see."],
    "funny": ["Rate this photo out of ten.", "Tell me I'm not the only one who would post this.", "Caption it better than me."],
    "professional": ["Thoughts or feedback are always welcome.", "What stands out to you?", "Feel free to share your perspective."],
    "emotional": ["What picture are you holding on to?", "Tell me what it reminds you of.", "Share a photo that means something to you."],
    "casual": ["What do you think?", "Drop a comment and tell me.", "Send this to someone who'd like it."],
    "inspirational": ["What story do you see?", "Where will your next frame come from?", "Look for your own story today."],
    "minimalist": ["", "", ""],
}
_LINKEDIN_OPEN = {
    "aesthetic": ["A visual note:", "Taking a moment to share this image:"],
    "funny": ["A lighter note for the feed:", "Not every post has to be a keynote:"],
    "professional": ["Sharing a recent image:", "A visual from my camera roll:"],
    "emotional": ["Some images deserve a pause:", "A frame that stayed with me:"],
    "casual": ["Quick share:", "Sharing this image:"],
    "inspirational": ["Every image holds a story:", "Perspective matters:"],
    "minimalist": ["", ""],
}
_LINKEDIN_CLOSE = {
    "aesthetic": "What catches your eye first?",
    "funny": "Which caption would you have picked?",
    "professional": "I'd value your perspective on it.",
    "emotional": "What does this image bring to mind for you?",
    "casual": "What do you make of it?",
    "inspirational": "What story do you see here?",
    "minimalist": "",
}
_AESTHETIC = {
    "aesthetic": ["{S}, kept as a small story.", "Frame of the day: {s}.", "{S}, just as it was."],
    "funny": ["{S}. That's the post.", "Me, pretending {s} was the plan.", "{S}, and that's all I've got."],
    "professional": ["{S}: a considered frame.", "Today's frame: {s}.", "{S}, documented."],
    "emotional": ["{S}, held close.", "Keeping this one: {s}.", "{S}, a frame to return to."],
    "casual": ["{S}, nothing fancy.", "Today: {s}.", "{S}. Good enough for me."],
    "inspirational": ["{S}. Begin where you are.", "Notice it: {s}.", "{S}, a story waiting to be told."],
    "minimalist": ["{s}.", "{S}.", "{s}"],
}
_FACEBOOK_OPEN = {
    "aesthetic": ["Sharing a favourite frame:", "Here's one I wanted to keep:"],
    "funny": ["Okay, this one made the cut:", "Posting this without further explanation:"],
    "professional": ["Sharing a recent photo:", "A recent photo from my collection:"],
    "emotional": ["This one means something to share:", "A picture worth sharing with all of you:"],
    "casual": ["Hey everyone, look at this:", "Sharing this one with you all:"],
    "inspirational": ["A reminder to look around:", "Sharing a frame that made me look twice:"],
    "minimalist": ["", ""],
}


def _template_platform(platform: str, d: Dict[str, str], opts: dict, info: dict, tags: List[str],
                       rng: random.Random) -> str:
    tone, length = opts["tone"], opts["length"]
    short = d.get("short") or d.get("descriptive") or d.get("detailed")
    medium = d.get("descriptive") or short
    long_ = _trim_words(d.get("detailed") or medium, 45)
    body_text = {"short": short, "medium": medium, "long": long_}[length]
    body, s, S = _sentence(body_text), _core(short), _sentence(short).rstrip(".")
    emo = _emojis(info, tone, opts["emoji"], platform)
    e_end = (" " + " ".join(emo)) if emo else ""
    hook = rng.choice(_HOOKS[tone])
    closer = rng.choice(_CLOSERS[tone]) if length != "short" else ""

    if platform == "aesthetic":
        line = rng.choice(_AESTHETIC[tone]).format(s=s, S=S)
        line = line[:1].upper() + line[1:] if tone != "minimalist" else line
        return line + (" " + emo[0] if emo else "")

    if platform == "linkedin":
        opener = rng.choice(_LINKEDIN_OPEN[tone])
        close = _LINKEDIN_CLOSE[tone] if length != "short" else ""
        parts = [(opener + " " + body_text.rstrip(".") + ".").strip() if opener else body]
        if length == "long":
            parts = [opener] if opener else []
            parts.append(body)
        if close:
            parts.append(close)
        return "\n\n".join(p for p in parts if p)

    if platform == "facebook":
        opener = rng.choice(_FACEBOOK_OPEN[tone])
        first = (opener + " " + body).strip()
        text = first + e_end if length == "short" else first + e_end + ("\n\n" + closer if closer else "")
        return text.strip()

    # instagram
    lines = []
    if hook:
        lines.append(hook + (" " + emo[0] if emo and tone != "minimalist" else ""))
    lines.append(body + (e_end if not hook else ""))
    if closer:
        lines.append(closer)
    return "\n\n".join(l for l in lines if l.strip())


def template_generate(descriptions: Dict[str, str], opts: dict, platforms: List[str],
                      seed: Optional[int] = None) -> dict:
    rng = random.Random(seed)
    ht = build_hashtags(descriptions)
    out = {}
    for p in platforms:
        out[p] = {"caption": _template_platform(p, descriptions, opts, ht["info"], ht["tags"], rng),
                  "hashtags": _platform_tags(p, ht["tags"], ht["info"])}
    return {"platforms": out, "hashtags": ht["tags"]}


# --------------------------------------------------------------------------- #
# Optional LLM engine
# --------------------------------------------------------------------------- #
def llm_settings() -> Optional[dict]:
    provider = os.environ.get("VISIONCAPTION_LLM_PROVIDER", "").strip().lower()
    key = os.environ.get("VISIONCAPTION_LLM_API_KEY", "").strip()
    if not provider or not key:
        return None
    if provider not in ("anthropic", "openai"):
        log.warning("VISIONCAPTION_LLM_PROVIDER must be 'anthropic' or 'openai'; ignoring '%s'.", provider)
        return None
    defaults = {"anthropic": ("claude-haiku-5-5", "https://api.anthropic.com"),
                "openai": ("gpt-4o-mini", "https://api.openai.com/v1")}[provider]
    return {"provider": provider, "key": key,
            "model": os.environ.get("VISIONCAPTION_LLM_MODEL", defaults[0]),
            "base_url": os.environ.get("VISIONCAPTION_LLM_BASE_URL", defaults[1]).rstrip("/"),
            "timeout": float(os.environ.get("VISIONCAPTION_LLM_TIMEOUT", "25"))}


def engine_info() -> dict:
    s = llm_settings()
    if s:
        return {"engine": "llm", "label": f"LLM · {s['model']}", "provider": s["provider"], "model": s["model"]}
    return {"engine": "template", "label": "Template engine (no LLM configured)", "provider": None, "model": None}


_SYSTEM = (
    "You write social media captions for a photo. You are given ONLY text descriptions produced by an "
    "image-captioning model; you cannot see the photo. Use only what the descriptions state. Never invent "
    "events, locations, names, identities, relationships, emotions or activities that the descriptions do not "
    "establish. Return ONLY a JSON object, no prose and no code fences."
)


def _prompt(d: Dict[str, str], opts: dict, platforms: List[str], seed_hint: Optional[int]) -> str:
    spec = {
        "instagram": "creative, conversational, attractive opening hook, 10-15 relevant hashtags",
        "facebook": "friendly, expressive, slightly descriptive, 3-5 hashtags",
        "linkedin": "professional and meaningful, no emojis, 3-5 professional hashtags",
        "aesthetic": "one short, beautiful, expressive line, 3-5 hashtags",
    }
    wanted = {p: spec[p] for p in platforms}
    return json.dumps({
        "image_descriptions": d,
        "tone": opts["tone"], "length": opts["length"],
        "emojis": "use fitting emojis" if opts["emoji"] else "do not use any emoji",
        "platforms": wanted,
        "variation_hint": seed_hint,
        "output_format": {p: {"caption": "string without hashtags", "hashtags": ["#tag", "..."]} for p in platforms},
        "rules": ["Hashtags must come from things named in the descriptions; avoid generic ones like #love or #instagood.",
                  "Do not mention that you are an AI or that you only had a description."],
    }, ensure_ascii=False)


def _http_post_json(url: str, headers: dict, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as resp:        # noqa: S310 (fixed https endpoints)
        return json.loads(resp.read().decode("utf-8"))


def _parse_llm_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("The LLM did not return JSON.")
    return json.loads(text[start:end + 1])


def _clean_tags(raw, limit: int) -> List[str]:
    tags = []
    for t in raw if isinstance(raw, list) else str(raw).split():
        t = "#" + re.sub(r"[^A-Za-z0-9_]", "", str(t))
        if len(t) > 2 and t.lower() not in [x.lower() for x in tags]:
            tags.append(t)
    return tags[:limit]


def llm_generate(d: Dict[str, str], opts: dict, platforms: List[str], seed: Optional[int]) -> dict:
    s = llm_settings()
    if not s:
        raise RuntimeError("No LLM configured.")
    user = _prompt(d, opts, platforms, seed)
    if s["provider"] == "anthropic":
        data = _http_post_json(s["base_url"] + "/v1/messages",
                               {"x-api-key": s["key"], "anthropic-version": "2023-06-01"},
                               {"model": s["model"], "max_tokens": 1200, "system": _SYSTEM,
                                "messages": [{"role": "user", "content": user}]}, s["timeout"])
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    else:
        data = _http_post_json(s["base_url"] + "/chat/completions", {"Authorization": "Bearer " + s["key"]},
                               {"model": s["model"], "temperature": 0.9,
                                "messages": [{"role": "system", "content": _SYSTEM},
                                             {"role": "user", "content": user}]}, s["timeout"])
        text = data["choices"][0]["message"]["content"]
    parsed = _parse_llm_json(text)
    limits = {"instagram": 15, "facebook": 5, "linkedin": 5, "aesthetic": 5}
    out, collected = {}, []
    for p in platforms:
        item = parsed.get(p)
        if not isinstance(item, dict) or not str(item.get("caption", "")).strip():
            raise ValueError(f"The LLM response had no caption for {p}.")
        tags = _clean_tags(item.get("hashtags", []), limits[p])
        caption = str(item["caption"]).strip()
        if p == "linkedin":                                # LinkedIn never gets emojis
            caption = re.sub(r"[\U0001F000-\U0001FFFF\u2600-\u27BF\uFE0F]", "", caption).strip()
        out[p] = {"caption": caption, "hashtags": tags}
        collected += tags
    return {"platforms": out, "hashtags": list(dict.fromkeys(collected))[:15]}


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def generate(descriptions: dict, tone=None, length=None, emoji=None, platforms=None,
             seed: Optional[int] = None) -> dict:
    """Generate social captions. Always returns a result; ``engine`` tells which engine wrote it."""
    d = normalise_descriptions(descriptions)
    opts = normalise_options(tone, length, emoji)
    plats = normalise_platforms(platforms)
    seed = seed if isinstance(seed, int) else random.randrange(1, 10**9)
    t0 = time.time()
    engine, llm_error, result = "template", None, None
    if llm_settings():
        try:
            result = llm_generate(d, opts, plats, seed)
            engine = "llm"
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, RuntimeError, OSError) as exc:
            llm_error = f"{type(exc).__name__}: {str(exc)[:160]}"
            log.warning("LLM caption generation failed, using templates: %s", llm_error)
    if result is None:
        result = template_generate(d, opts, plats, seed)
    if engine == "template" or "hashtags" not in result:
        result["hashtags"] = result.get("hashtags") or build_hashtags(d)["tags"]
    info = engine_info()
    return {
        "engine": engine,
        "engine_label": info["label"] if engine == "llm" else "Template engine (not an LLM)",
        "llm_error": llm_error,
        "options": opts,
        "seed": seed,
        "platforms": result["platforms"],
        "hashtags": result["hashtags"],
        "seconds": round(time.time() - t0, 3),
    }
