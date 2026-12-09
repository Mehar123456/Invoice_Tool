"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed configuration settings for InvoiceGuard."""

    app_name: str = "InvoiceGuard"
    app_version: str = "1.0.0"
    app_debug: bool = False
    log_level: str = "INFO"

    # Gemini LLM configuration
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    # Embeddings & ChromaDB
    embedding_provider: str = "local"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    gemini_embedding_model: str = "gemini-embedding-001"
    voice_provider: str = "local"
    whisper_model: str = "base"
    chroma_persist_directory: str = "storage/chroma_db"

    # Local storage directories
    upload_directory: str = "storage/uploads"
    extracted_directory: str = "storage/extracted"
    report_directory: str = "storage/reports"
    registry_file: str = "storage/documents_registry.json"

    # Upload & PDF parsing limits
    max_file_size_mb: int = 20
    max_pdf_pages: int = 25
    min_digital_text_chars_per_page: int = 40
    ocr_dpi: int = 200
    tesseract_cmd: str = ""

    # Chunking & retrieval
    chunk_size: int = 1000
    chunk_overlap: int = 150
    retrieval_top_k: int = 5

    # Verification settings
    rounding_tolerance: str = "0.02"
    default_currency: str = "USD"

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("max_file_size_mb", "max_pdf_pages", "retrieval_top_k")
    @classmethod
    def _positive_int(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("Configuration value must be greater than zero.")
        return value

    @field_validator("chunk_size")
    @classmethod
    def _valid_chunk_size(cls, value: int) -> int:
        if value < 100:
            raise ValueError("CHUNK_SIZE must be at least 100 characters.")
        return value

    @field_validator("chunk_overlap")
    @classmethod
    def _valid_chunk_overlap(cls, value: int) -> int:
        if value < 0:
            raise ValueError("CHUNK_OVERLAP cannot be negative.")
        return value

    def resolve_path(self, configured_path: str) -> Path:
        """Resolve a configured relative or absolute path against BASE_DIR."""
        candidate = Path(configured_path)
        return candidate if candidate.is_absolute() else (BASE_DIR / candidate)

    @property
    def upload_dir_path(self) -> Path:
        return self.resolve_path(self.upload_directory)

    @property
    def extracted_dir_path(self) -> Path:
        return self.resolve_path(self.extracted_directory)

    @property
    def report_dir_path(self) -> Path:
        return self.resolve_path(self.report_directory)

    @property
    def chroma_dir_path(self) -> Path:
        return self.resolve_path(self.chroma_persist_directory)

    @property
    def registry_file_path(self) -> Path:
        return self.resolve_path(self.registry_file)

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024


def ensure_storage_directories(settings: Settings) -> None:
    """Ensure all persistent storage directories exist."""
    settings.upload_dir_path.mkdir(parents=True, exist_ok=True)
    settings.extracted_dir_path.mkdir(parents=True, exist_ok=True)
    settings.report_dir_path.mkdir(parents=True, exist_ok=True)
    settings.chroma_dir_path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
