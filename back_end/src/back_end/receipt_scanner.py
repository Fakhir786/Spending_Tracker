import json
from pathlib import Path
from typing import Any


# Resolve F:\FAKHIR\Projects\Spending_Tracker from back_end\src\back_end\receipt_scanner.py
PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = PROJECT_ROOT / "back_end"
RAW_DATA_DIR = BACKEND_ROOT / "data" / "raw"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".jfif", ".webp"}
PDF_EXTENSIONS = {".pdf"}
TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".json"}
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def resolve_local_path(file_input: str | Path) -> Path:
    """Resolve and verify that a receipt file exists on disk.

    Args:
        file_input: Relative or absolute path to a receipt file.

    Returns:
        Resolved `Path` pointing to an existing file.
    """
    path = Path(file_input)
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    else:
        path = path.resolve()

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Receipt file not found: {path}")
    return path


def _extract_text_from_file(path: Path) -> str:
    """Read plain text from a text or PDF receipt file.

    Args:
        path: Verified path to a text or PDF file.

    Returns:
        Extracted text content string.
    """
    ext = path.suffix.lower()
    if ext in TEXT_EXTENSIONS:
        return path.read_text(encoding="utf-8", errors="replace")

    if ext in PDF_EXTENSIONS:
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            return "\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception:
            return path.read_bytes().decode("latin-1", errors="ignore")

    raise ValueError(f"Unsupported receipt file extension: {ext}")


def _clean_json_fence(raw_response: str) -> str:
    """Strip optional markdown code fences around a JSON model response.

    Args:
        raw_response: Raw text returned by the LLM.

    Returns:
        Trimmed JSON string ready for `json.loads`.
    """
    text = raw_response.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _try_gemini_scan(
    *,
    resolved_path: Path | None,
    raw_text: str | None,
    api_key: str | None,
    model_name: str,
) -> dict[str, Any] | None:
    """Extract structured receipt fields using Gemini when an API key and SDK exist.

    Args:
        resolved_path: Optional verified file path (image, PDF, or text).
        raw_text: Optional raw receipt text provided directly.
        api_key: Gemini API key passed explicitly.
        model_name: Gemini model identifier to call.

    Returns:
        Parsed dictionary of receipt fields, or None if unavailable/unparseable.
    """
    if not api_key:
        return None

    try:
        from google import genai
        from google.genai import types
    except Exception:
        return None

    prompt = (
        "Extract receipt fields as JSON with keys: transaction_id, transaction_date (YYYY-MM-DD), "
        "amount (number), currency, payment_method, merchant_name, item_description, category."
    )
    contents: list[Any] = [prompt]

    if raw_text and raw_text.strip():
        contents.append(raw_text.strip())

    if resolved_path is not None:
        ext = resolved_path.suffix.lower()
        mime_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".jfif": "image/jpeg",
            ".webp": "image/webp",
        }
        if ext in IMAGE_EXTENSIONS:
            contents.append(
                types.Part.from_bytes(
                    data=resolved_path.read_bytes(),
                    mime_type=mime_map.get(ext, "image/jpeg"),
                )
            )
        elif ext in PDF_EXTENSIONS:
            contents.append(
                types.Part.from_bytes(
                    data=resolved_path.read_bytes(),
                    mime_type="application/pdf",
                )
            )
        elif ext in TEXT_EXTENSIONS:
            contents.append(resolved_path.read_text(encoding="utf-8", errors="replace"))

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(model=model_name, contents=contents)
        cleaned = _clean_json_fence(response.text or "")
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            return None
        parsed.setdefault("scanner_source", f"gemini:{model_name}")
        parsed.setdefault("confidence_score", 0.9)
        return parsed
    except Exception:
        return None


def _fallback_parse_text(text: str, image_name: str | None = None) -> dict[str, Any]:
    """Build a basic structured record from plain text when Gemini is not used.

    Args:
        text: Receipt text lines to inspect.
        image_name: Optional filename when an image had no extracted text.

    Returns:
        Dictionary with default/fallback receipt fields for manual review.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    merchant_name = lines[0] if lines else "unknown"
    description = ", ".join(lines[1:4]) if len(lines) > 1 else ""
    if not description and image_name:
        description = f"Receipt scan: {image_name}"

    return {
        "transaction_id": None,
        "transaction_date": None,
        "amount": None,
        "currency": "PKR",
        "payment_method": "unknown",
        "merchant_name": merchant_name,
        "item_description": description,
        "category": None,
        "scanner_source": "local_fallback",
        "confidence_score": 0.5,
    }


def scan_receipt(
    image_input: str | Path | None = None,
    raw_text: str | None = None,
    api_key: str | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Scan a receipt from a file path and/or raw text into structured fields.

    Args:
        image_input: Optional path to an image, PDF, or text file.
        raw_text: Optional raw receipt text.
        api_key: Optional Gemini API key. If None, uses the local fallback parser.
        model_name: Optional Gemini model name override.

    Returns:
        Dictionary containing extracted receipt fields and metadata.
    """
    resolved_path: Path | None = None
    if image_input is not None:
        resolved_path = resolve_local_path(image_input)
        ext = resolved_path.suffix.lower()
        if ext not in IMAGE_EXTENSIONS and ext not in PDF_EXTENSIONS and ext not in TEXT_EXTENSIONS:
            raise ValueError(f"Unsupported receipt file type: {ext}")

    if resolved_path is None and (raw_text is None or not raw_text.strip()):
        raise ValueError("Provide either image_input or non-empty raw_text.")

    active_model = model_name or DEFAULT_GEMINI_MODEL
    gemini_result = _try_gemini_scan(
        resolved_path=resolved_path,
        raw_text=raw_text,
        api_key=api_key,
        model_name=active_model,
    )
    if gemini_result is not None:
        return gemini_result

    parts: list[str] = []
    if raw_text and raw_text.strip():
        parts.append(raw_text.strip())
    if resolved_path is not None and resolved_path.suffix.lower() not in IMAGE_EXTENSIONS:
        parts.append(_extract_text_from_file(resolved_path))

    image_label = (
        resolved_path.name
        if resolved_path is not None and resolved_path.suffix.lower() in IMAGE_EXTENSIONS
        else None
    )
    return _fallback_parse_text("\n".join(parts), image_name=image_label)