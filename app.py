import os
import re
import json
import uuid

from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
from PIL import Image
from pdf2image import convert_from_path
import pytesseract
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------- providers

PROVIDER_PRESETS = {
    "openai":     {"base_url": None,                                              "default_model": "gpt-4o-mini",                       "env_key": "OPENAI_API_KEY",     "env_model": "OPENAI_MODEL",     "env_base": "OPENAI_BASE_URL"},
    "anthropic":  {"base_url": "https://api.anthropic.com/v1/",                   "default_model": "claude-3-5-sonnet-latest",          "env_key": "ANTHROPIC_API_KEY",  "env_model": "ANTHROPIC_MODEL",  "env_base": "ANTHROPIC_BASE_URL"},
    "gemini":     {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "default_model": "gemini-2.0-flash", "env_key": "GEMINI_API_KEY",     "env_model": "GEMINI_MODEL",     "env_base": "GEMINI_BASE_URL"},
    "groq":       {"base_url": "https://api.groq.com/openai/v1",                  "default_model": "llama-3.3-70b-versatile",           "env_key": "GROQ_API_KEY",       "env_model": "GROQ_MODEL",       "env_base": "GROQ_BASE_URL"},
    "mistral":    {"base_url": "https://api.mistral.ai/v1",                       "default_model": "mistral-large-latest",              "env_key": "MISTRAL_API_KEY",    "env_model": "MISTRAL_MODEL",    "env_base": "MISTRAL_BASE_URL"},
    "deepseek":   {"base_url": "https://api.deepseek.com/v1",                     "default_model": "deepseek-chat",                     "env_key": "DEEPSEEK_API_KEY",   "env_model": "DEEPSEEK_MODEL",   "env_base": "DEEPSEEK_BASE_URL"},
    "together":   {"base_url": "https://api.together.xyz/v1",                     "default_model": "meta-llama/Llama-3.3-70B-Instruct-Turbo", "env_key": "TOGETHER_API_KEY", "env_model": "TOGETHER_MODEL", "env_base": "TOGETHER_BASE_URL"},
    "xai":        {"base_url": "https://api.x.ai/v1",                             "default_model": "grok-2-latest",                     "env_key": "XAI_API_KEY",        "env_model": "XAI_MODEL",        "env_base": "XAI_BASE_URL"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1",                    "default_model": "openai/gpt-4o-mini",                "env_key": "OPENROUTER_API_KEY", "env_model": "OPENROUTER_MODEL", "env_base": "OPENROUTER_BASE_URL"},
    "ollama":     {"base_url": "http://localhost:11434/v1",                       "default_model": "llama3.1",                          "env_key": None,                 "env_model": "OLLAMA_MODEL",     "env_base": "OLLAMA_BASE_URL"},
    "lmstudio":   {"base_url": "http://localhost:1234/v1",                        "default_model": "local-model",                       "env_key": None,                 "env_model": "LMSTUDIO_MODEL",   "env_base": "LMSTUDIO_BASE_URL"},
    "custom":     {"base_url": None,                                              "default_model": "",                                  "env_key": "CUSTOM_API_KEY",     "env_model": "CUSTOM_MODEL",     "env_base": "CUSTOM_BASE_URL"},
}

LOCAL_PROVIDERS = {"ollama", "lmstudio"}


def provider_meta(name):
    p = PROVIDER_PRESETS[name]
    return {
        "name": name,
        "default_model": p["default_model"],
        "default_base": p["base_url"] or "",
        "env_key": p["env_key"],
    }


def build_client(provider, api_key, model, base_url):
    provider = (provider or "").strip().lower()
    if provider not in PROVIDER_PRESETS:
        raise ValueError(f"Unknown provider: {provider}")
    p = PROVIDER_PRESETS[provider]

    key = (api_key or "").strip()
    if not key and p["env_key"]:
        key = (os.getenv(p["env_key"]) or "").strip()

    url = (base_url or "").strip()
    if not url and p["env_base"]:
        url = (os.getenv(p["env_base"]) or "").strip()
    if not url:
        url = p["base_url"]

    mdl = (model or "").strip()
    if not mdl and p["env_model"]:
        mdl = (os.getenv(p["env_model"]) or "").strip()
    if not mdl:
        mdl = p["default_model"]

    is_local = provider in LOCAL_PROVIDERS

    if provider == "custom":
        if not url:
            raise ValueError("Custom provider requires a Base URL.")
        if not mdl:
            raise ValueError("Custom provider requires a Model name.")
    elif not is_local and not key:
        raise ValueError(
            f"{provider} requires an API key. Enter it in the UI "
            f"(or set {p['env_key']} in .env as a fallback)."
        )

    if not key:
        key = "not-needed"

    if url:
        client = OpenAI(api_key=key, base_url=url)
    else:
        client = OpenAI(api_key=key)

    return client, mdl, provider


# ------------------------------------------------------------------- schema

SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "deadline": {"type": "string"},
        "amount_owed": {"type": "string"},
        "action_required": {"type": "string"},
        "documents_needed": {"type": "array", "items": {"type": "string"}},
        "consequences_if_ignored": {"type": "string"},
        "call_script": {"type": "string"},
        "draft_reply": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "field": {"type": "string"},
                    "quote": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["field", "quote", "reason"],
                "additionalProperties": False,
            },
        },
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": [
        "summary", "deadline", "amount_owed", "action_required",
        "documents_needed", "consequences_if_ignored", "call_script",
        "draft_reply", "citations", "confidence",
    ],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "You are a careful document-analysis assistant. You read confusing official "
    "letters and explain them in plain language. You must only state facts that "
    "are supported by the supplied letter text. For every deadline, amount, or "
    "required action, include a verbatim quote from the letter in the citations "
    "array, with field set to one of: 'deadline', 'amount', 'action_required'. "
    "If a field is not present in the letter, write 'Not stated in the letter' "
    "and set confidence lower. You are not a lawyer and must not give legal advice."
)

MAX_OCR_CHARS = 12000


# ---------------------------------------------------------------- flask app

app = Flask(__name__)
app.secret_key = os.urandom(24)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "pdf", "tif", "tiff"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def ocr_image(path: str) -> str:
    return pytesseract.image_to_string(Image.open(path))


def ocr_pdf(path: str) -> str:
    pages = convert_from_path(path, dpi=200)
    parts = []
    for i, page in enumerate(pages):
        parts.append(f"\n--- Page {i + 1} ---\n")
        parts.append(pytesseract.image_to_string(page))
    return "\n".join(parts)


def extract_text(path: str) -> str:
    if path.lower().endswith(".pdf"):
        return ocr_pdf(path)
    return ocr_image(path)


# -------------------------------------------------------- normalise + verify

def _normalise(text: str) -> str:
    text = (
        text.replace("\u201c", '"').replace("\u201d", '"')
            .replace("\u2018", "'").replace("\u2019", "'")
    )
    return re.sub(r"\s+", " ", text).strip().lower()


def _fill_defaults(result: dict) -> dict:
    defaults = {
        "summary": "Not stated in the letter",
        "deadline": "Not stated in the letter",
        "amount_owed": "Not stated in the letter",
        "action_required": "Not stated in the letter",
        "documents_needed": [],
        "consequences_if_ignored": "Not stated in the letter",
        "call_script": "",
        "draft_reply": "",
        "citations": [],
        "confidence": "low",
    }
    for k, v in defaults.items():
        if k not in result or result[k] is None:
            result[k] = v
    if not isinstance(result["documents_needed"], list):
        result["documents_needed"] = (
            [str(result["documents_needed"])] if result["documents_needed"] else []
        )
    if not isinstance(result["citations"], list):
        result["citations"] = []
    if result["confidence"] not in ("high", "medium", "low"):
        result["confidence"] = "low"
    return result


def _verify_citations(result: dict, letter_text: str) -> dict:
    norm_letter = _normalise(letter_text)
    any_failed = False
    verified = []
    for c in result.get("citations", []):
        quote = (c.get("quote") or "").strip()
        ok = bool(quote) and _normalise(quote) in norm_letter
        if not ok:
            any_failed = True
        verified.append({**c, "verified": ok})
    result["citations"] = verified

    def has_citation_for(field_keys):
        for c in verified:
            if not c.get("verified"):
                continue
            f = (c.get("field") or "").lower()
            if any(k in f for k in field_keys):
                return True
        return False

    needs_downgrade = False
    for value_key, field_keys in (
        ("deadline", ("deadline", "due")),
        ("amount_owed", ("amount", "owed", "balance", "total")),
    ):
        value = (result.get(value_key) or "").strip().lower()
        if value and "not stated" not in value and not has_citation_for(field_keys):
            needs_downgrade = True

    if any_failed or needs_downgrade:
        if result.get("confidence") == "high":
            result["confidence"] = "medium"
    return result


# ------------------------------------------------------------ AI call helpers

def _strip_fences_and_extract_json(content: str) -> str:
    content = content.strip()
    if content.startswith("```"):
        content = content.split("```", 2)[1]
        if content.lower().startswith("json"):
            content = content[4:]
        content = content.rsplit("```", 1)[0]
    start = content.find("{")
    end = content.rfind("}")
    if start >= 0 and end > start:
        content = content[start:end + 1]
    return content.strip()


def _call_strict_schema(client, model, user_prompt):
    return client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "letter_analysis",
                "strict": True,
                "schema": SCHEMA,
            },
        },
        temperature=0,
    )


def _call_json_object(client, model, user_prompt):
    return client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT +
                " Return ONLY a single valid JSON object. No prose, no markdown."},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )


def _call_plain(client, model, user_prompt):
    return client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT +
                " Return ONLY a single JSON object with these keys: "
                "summary, deadline, amount_owed, action_required, "
                "documents_needed, consequences_if_ignored, call_script, "
                "draft_reply, citations, confidence. No markdown, no prose."},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
    )


def analyze_with_ai(letter_text, provider, api_key, model, base_url):
    client, mdl, provider_name = build_client(provider, api_key, model, base_url)

    if len(letter_text) > MAX_OCR_CHARS:
        letter_text = (
            letter_text[:MAX_OCR_CHARS]
            + "\n\n[TRUNCATED - letter is longer than the limit]"
        )

    user_prompt = (
        "LETTER TEXT START\n"
        f"{letter_text}\n"
        "LETTER TEXT END\n\n"
        "Analyse the letter and return the structured JSON object."
    )

    last_error = None
    for mode_name, call_fn in (
        ("json_schema", _call_strict_schema),
        ("json_object", _call_json_object),
        ("plain", _call_plain),
    ):
        try:
            resp = call_fn(client, mdl, user_prompt)
            content = resp.choices[0].message.content or ""
            if not content.strip():
                raise ValueError("Empty response from provider")
            data = json.loads(_strip_fences_and_extract_json(content))
            if not isinstance(data, dict):
                raise ValueError("Response was not a JSON object")
            data = _fill_defaults(data)
            data = _verify_citations(data, letter_text)
            data["_provider"] = provider_name
            data["_model"] = mdl
            data["_mode"] = mode_name
            return data
        except Exception as e:
            last_error = e
            continue

    raise RuntimeError(f"All AI backends failed. Last error: {last_error}")


# --------------------------------------------------------------------- routes

@app.route("/", methods=["GET", "POST"])
def index():
    providers = [provider_meta(n) for n in PROVIDER_PRESETS]
    result = None
    raw_text = None
    filename = None

    if request.method == "POST":
        provider = (request.form.get("provider") or "openai").strip().lower()
        api_key = request.form.get("api_key") or ""
        model = request.form.get("model") or ""
        base_url = request.form.get("base_url") or ""

        file = request.files.get("letter")
        if not file or file.filename == "":
            flash("Please choose a file.")
            return render_template("index.html", providers=providers)
        if not allowed_file(file.filename):
            flash("Unsupported file type. Use PNG, JPG, TIF, or PDF.")
            return render_template("index.html", providers=providers)

        safe_name = secure_filename(file.filename)
        stored_name = f"{uuid.uuid4().hex}_{safe_name}"
        path = os.path.join(app.config["UPLOAD_FOLDER"], stored_name)
        file.save(path)

        try:
            text = extract_text(path)
            if not text or len(text.strip()) < 20:
                flash("OCR produced almost no text. Try a clearer image or PDF.")
                return redirect(url_for("index"))
            result = analyze_with_ai(text, provider, api_key, model, base_url)
            raw_text = text
            filename = safe_name
        except Exception as e:
            flash(f"Analysis failed: {e}")
            return redirect(url_for("index"))
        finally:
            if os.path.exists(path):
                os.remove(path)

    return render_template(
        "index.html",
        providers=providers,
        result=result,
        raw_text=raw_text,
        filename=filename,
    )


@app.route("/status")
def status():
    out = []
    for name in PROVIDER_PRESETS:
        p = PROVIDER_PRESETS[name]
        has_env_key = bool(p["env_key"] and (os.getenv(p["env_key"]) or "").strip())
        out.append({
            "name": name,
            "default_model": p["default_model"],
            "env_key": p["env_key"],
            "env_key_present": has_env_key,
            "local": name in LOCAL_PROVIDERS,
        })
    return {"providers": out}


if __name__ == "__main__":
    # Only used if you run `python app.py` directly.
    # In production use gunicorn/waitress (see README commands).
    app.run(host="127.0.0.1", port=5000, debug=False)