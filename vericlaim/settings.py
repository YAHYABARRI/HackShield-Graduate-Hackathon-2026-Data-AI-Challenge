from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr, field_validator

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseModel):
    database: Path = ROOT / "runtime/vericlaim.sqlite3"
    rules_path: Path = ROOT / "configs/rules.json"
    evaluation: Path = ROOT / "results/evaluation.json"
    max_file_bytes: int = Field(12 * 1024 * 1024, ge=1024, le=25 * 1024 * 1024)
    max_documents: int = Field(20, ge=1, le=30)
    agent_timeout: float = Field(45, ge=0.1, le=180)
    agent_retries: int = Field(1, ge=0, le=2)
    vision_weights: Path | None = None
    vision_device: str = "cpu"
    ocr_enabled: bool = False
    ocr_backend: Literal["paddle", "tesseract"] = "paddle"
    tesseract_path: Path | None = None
    tesseract_language: str = Field("eng", pattern=r"^[a-zA-Z0-9_]+(?:\+[a-zA-Z0-9_]+)*$")
    rag_model: Path | None = None
    llm_provider: str = "off"
    llm_model: str = ""
    llm_url: str = "http://127.0.0.1:11434/v1"
    llm_api_key: SecretStr = SecretStr("")
    llm_allow_external: bool = False
    api_token: SecretStr = SecretStr("")
    demo_enabled: bool = False

    @field_validator("llm_provider")
    @classmethod
    def validate_provider(cls, value: str) -> str:
        if value not in {"off", "openai", "gemini", "local"}:
            raise ValueError("Fournisseur LLM inconnu")
        return value

    @classmethod
    def from_env(cls) -> "Settings":
        import os

        load_dotenv(ROOT / ".env")
        values = {}
        for key in cls.model_fields:
            if value := os.getenv(f"VERICLAIM_{key.upper()}"):
                values[key] = value
        return cls.model_validate(values)
