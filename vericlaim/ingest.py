import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import pymupdf
from defusedxml.ElementTree import fromstring
from PIL import Image

from .schemas import Role

IMAGE_EXTENSIONS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}
TEXT_EXTENSIONS = {".txt", ".md", ".json"}
MAX_PIXELS = 24_000_000


class InvalidUpload(ValueError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class Attachment:
    name: str
    role: Role
    content: bytes
    sha256: str
    document_id: str
    fixture: bool = False


def prepare(name: str, role: Role, content: bytes, limit: int, *, fixture: bool = False) -> Attachment:
    stem = Path(name).stem
    if (
        name != Path(name).name or re.search(r'[\\/:<>|?*"#\x00-\x1f\x7f]', name)
        or name.startswith(".") or len(name) > 140 or name.endswith((" ", "."))
        or re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", stem, re.I)
    ):
        raise InvalidUpload("invalid_filename")
    if not content or len(content) > limit:
        raise InvalidUpload("invalid_size")
    ext = Path(name).suffix.lower()
    allowed = set(IMAGE_EXTENSIONS) | TEXT_EXTENSIONS | {".pdf"}
    if fixture:
        allowed.add(".svg")
    if ext not in allowed or (role == Role.PHOTO and ext not in {*IMAGE_EXTENSIONS, ".svg"}):
        raise InvalidUpload("unsupported_format")
    if role == Role.FORM and ext != ".json":
        raise InvalidUpload("unsupported_format")
    try:
        if ext in IMAGE_EXTENSIONS:
            with Image.open(io.BytesIO(content)) as image:
                if image.format != IMAGE_EXTENSIONS[ext] or image.width * image.height > MAX_PIXELS:
                    raise ValueError
                image.verify()
            with Image.open(io.BytesIO(content)) as image:
                image.load()
        elif ext == ".svg":
            if fromstring(content).tag != "{http://www.w3.org/2000/svg}svg":
                raise ValueError
        elif ext == ".pdf":
            if not content.startswith(b"%PDF-"):
                raise ValueError
            with pymupdf.open(stream=content, filetype="pdf") as document:
                if document.needs_pass or document.is_repaired or not 1 <= len(document) <= 80:
                    raise ValueError
                for page in document:
                    if page.rect.is_empty or page.rect.width > 4000 or page.rect.height > 4000:
                        raise ValueError
        else:
            decoded = content.decode("utf-8-sig")
            if not decoded.strip() or any(ord(char) < 32 and char not in "\r\n\t" for char in decoded):
                raise ValueError
            if ext == ".json" and not isinstance(json.loads(decoded), dict):
                raise ValueError
    except Exception as exc:
        raise InvalidUpload("corrupt_file") from exc
    return Attachment(name, role, content, hashlib.sha256(content).hexdigest(), uuid4().hex, fixture)
