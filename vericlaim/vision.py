import io
import threading
from functools import lru_cache
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from defusedxml.ElementTree import fromstring
from PIL import ExifTags, Image, ImageOps
from pydantic import BaseModel, Field

from .evidence import observed
from .ingest import Attachment
from .schemas import Confidence, Evidence, Role
from .settings import Settings

VISION_LOCK = threading.Lock()


class Detection(BaseModel):
    label: str
    box: tuple[float, float, float, float]
    confidence: Confidence
    mask: list[tuple[float, float]] | None = None


class ImageResult(BaseModel):
    width: int
    height: int
    sharpness: float = Field(ge=0)
    dhash: str
    exif: dict[str, str]
    detections: list[Detection] = Field(default_factory=list)
    state: Literal["ok", "low_quality", "model_unavailable"]


@lru_cache(maxsize=1)
def model(path: str, mtime_ns: int):
    from ultralytics import YOLO

    return YOLO(path)


def fingerprint(rgb: np.ndarray) -> tuple[str, float]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = small[:, 1:] > small[:, :-1]
    dhash = np.packbits(bits).tobytes().hex()
    width = min(gray.shape[1], 800)
    resized = cv2.resize(gray, (width, max(1, round(gray.shape[0] * width / gray.shape[1]))))
    return dhash, float(cv2.Laplacian(resized, cv2.CV_64F).var())


def inspect_photo(attachment: Attachment, settings: Settings) -> ImageResult:
    with Image.open(io.BytesIO(attachment.content)) as image:
        allowed = {"DateTime", "DateTimeOriginal", "Model", "Make", "Orientation"}
        metadata = dict(image.getexif())
        metadata.update(image.getexif().get_ifd(ExifTags.IFD.Exif))
        exif = {ExifTags.TAGS[key]: str(value)[:160] for key, value in metadata.items() if ExifTags.TAGS.get(key) in allowed}
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    dhash, sharpness = fingerprint(rgb)
    height, width = rgb.shape[:2]
    result = ImageResult(width=width, height=height, dhash=dhash, sharpness=sharpness, exif=exif, state="ok")
    if min(width, height) < 240 or sharpness < 18:
        result.state = "low_quality"
        return result
    weights = settings.vision_weights
    if not weights or not weights.is_file() or weights.suffix.lower() != ".pt":
        result.state = "model_unavailable"
        return result
    with VISION_LOCK:
        prediction = model(str(weights.resolve()), weights.stat().st_mtime_ns).predict(
            rgb[:, :, ::-1].copy(), device=settings.vision_device, conf=0.5, verbose=False
        )[0]
    for index, box in enumerate(prediction.boxes):
        polygon = prediction.masks.xy[index].tolist() if prediction.masks is not None else None
        result.detections.append(Detection(
            label=prediction.names[int(box.cls.item())],
            box=tuple(box.xyxy[0].tolist()), confidence=box.conf.item(), mask=polygon,
        ))
    return result


def fixture_photo(claim_id: str, attachment: Attachment) -> list[Evidence]:
    root = fromstring(attachment.content)
    ns = "{http://www.w3.org/2000/svg}"
    legends = [element.text or "" for element in root.findall(f"{ns}text")]
    evidence = [observed(
        claim_id, "vision", "photo_fingerprint", {"sha256": attachment.sha256, "dhash": None},
        "Empreinte SHA-256 de l’illustration officielle.", attachment=attachment,
    )]
    if len(legends) > 1 and legends[0].startswith("DONNEE SYNTHETIQUE"):
        evidence.append(observed(
            claim_id, "vision", "fixture_legend", legends[1],
            "Légende lue dans l’illustration synthétique officielle.",
            attachment=attachment, location="svg/text[2]", synthetic_annotation=True,
        ))
    return evidence


def vision_agent(claim_id: str, docs: list[Attachment], settings: Settings) -> list[Evidence]:
    evidence = []
    for attachment in docs:
        if attachment.role != Role.PHOTO:
            continue
        if attachment.fixture and Path(attachment.name).suffix.lower() == ".svg":
            evidence.extend(fixture_photo(claim_id, attachment))
            continue
        try:
            result = inspect_photo(attachment, settings)
        except (ImportError, OSError, RuntimeError, ValueError, AttributeError, cv2.error):
            evidence.append(observed(
                claim_id, "vision", "photo_fingerprint", {"sha256": attachment.sha256, "dhash": None},
                "Empreinte SHA-256 du fichier.", attachment=attachment,
            ))
            evidence.append(observed(
                claim_id, "vision", "agent_issue", "extraction_failed",
                "Échec de l’analyse d’image.", attachment=attachment, critical=True,
            ))
            continue
        evidence.append(observed(
            claim_id, "vision", "photo_fingerprint", {"sha256": attachment.sha256, "dhash": result.dhash},
            "Empreintes cryptographique et perceptuelle de l’image.", attachment=attachment,
            width=result.width, height=result.height, sharpness=result.sharpness, exif=result.exif,
        ))
        if result.state != "ok":
            evidence.append(observed(
                claim_id, "vision", "agent_issue", result.state,
                "Poids YOLO indisponibles." if result.state == "model_unavailable" else "Image trop petite ou floue.",
                attachment=attachment, critical=True,
            ))
        elif not result.detections:
            evidence.append(observed(
                claim_id, "vision", "vision_status", "no_detection",
                "Le modèle n’a produit aucune détection au seuil configuré.",
                attachment=attachment,
            ))
        for detection in result.detections:
            evidence.append(observed(
                claim_id, "vision", "damage_detection", detection.model_dump(mode="json"),
                f"Détection du modèle : {detection.label}.", attachment=attachment,
                location="pixels, image orientée", confidence=detection.confidence,
            ))
    return evidence


def annotate(attachment: Attachment, detections: list[dict]) -> bytes:
    with Image.open(io.BytesIO(attachment.content)) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    pixels = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for detection in detections:
        x1, y1, x2, y2 = map(round, detection["box"])
        if detection["mask"]:
            mask = np.asarray(detection["mask"], dtype=np.int32)
            cv2.polylines(pixels, [mask], True, (55, 55, 210), 3)
        cv2.rectangle(pixels, (x1, y1), (x2, y2), (55, 55, 210), 3)
        label = f"{detection['label']} {detection['confidence']:.0%}"
        cv2.putText(pixels, label, (max(x1, 0), max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, .65, (55, 55, 210), 2)
    ok, encoded = cv2.imencode(".jpg", pixels)
    if not ok:
        raise ValueError("annotation_failed")
    return encoded.tobytes()
