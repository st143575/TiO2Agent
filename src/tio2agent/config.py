"""Application settings, read from environment variables (prefix TIO2_) or a .env file."""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class OcrBackend(StrEnum):
    NONE = "none"                # no OCR service; image regions are reported as warnings
    PADDLEOCR_VL = "paddleocr_vl"  # PaddleOCR-VL pipeline service (POST /layout-parsing)


class EmbeddingBackend(StrEnum):
    NONE = "none"                            # keyword (BM25) search only
    OPENAI_COMPATIBLE = "openai_compatible"  # any /v1/embeddings endpoint


class RerankBackend(StrEnum):
    NONE = "none"                            # results ordered by fusion only
    COHERE_COMPATIBLE = "cohere_compatible"  # {base_url}/rerank, Cohere/Jina style: vLLM, SGLang, hosted APIs
    TEI = "tei"                              # Hugging Face text-embeddings-inference /rerank


class LlmBackend(StrEnum):
    NONE = "none"                            # /agent/chat answers 503
    OPENAI_COMPATIBLE = "openai_compatible"  # any /v1/chat/completions endpoint with tool calling


class ExtractBackend(StrEnum):
    RULES = "rules"    # rule-based patent extractor only (no LLM needed)
    LLM = "llm"        # LLM reads claims and examples; tables are still read from cells
    HYBRID = "hybrid"  # both; facts found by both are merged, the LLM fixes names


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TIO2_", env_file=".env", extra="ignore")

    app_name: str = "TiO2Agent"
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"

    # Storage
    data_dir: Path = Path("data")

    # Upload limits
    max_upload_mb: int = Field(50, gt=0)
    max_pages: int = Field(200, gt=0)
    upload_chunk_size: int = Field(1024 * 1024, gt=0)

    # Background ingestion
    ingest_workers: int = Field(2, ge=1)               # 后台导入 worker 数量

    # OCR for image regions and scanned pages (off by default, so no GPU is needed)
    ocr_backend: OcrBackend = OcrBackend.NONE
    ocr_base_url: str = "http://localhost:8080"
    ocr_timeout_s: float = Field(300.0, gt=0)

    # Chunking and search
    chunk_max_chars: int = Field(600, ge=100)          # 每个块的最大字符数
    search_top_k: int = Field(8, ge=1, le=50)          # 搜索返回的 top k 个结果
    search_rrf_k: int = Field(60, ge=1)                # RRF 算法的平滑常数 k 值

    # Embeddings (optional; without them search is BM25 only)
    embedding_backend: EmbeddingBackend = EmbeddingBackend.NONE
    embedding_base_url: str = "http://localhost:11434/v1"
    embedding_model: str = "bge-m3"                     # embedding 模型名称
    embedding_api_key: str | None = None                # embedding 模型 API key
    embedding_batch_size: int = Field(32, ge=1)         # 每批 embedding 的大小
    embedding_timeout_s: float = Field(60.0, gt=0)      # embedding 模型请求超时时间

    # Reranking (optional; a cross-encoder re-scores the top fused candidates)
    rerank_backend: RerankBackend = RerankBackend.NONE
    rerank_base_url: str = "http://localhost:8001/v1"   # not 8000: that is this app
    rerank_model: str = "BAAI/bge-reranker-v2-m3"       # reranker 模型名称
    rerank_api_key: str | None = None                   # reranker 模型 API key
    rerank_candidates: int = Field(30, ge=2, le=200)    # reranking 候选数量
    rerank_max_chars: int = Field(1500, ge=100)         # reranking 最大字符数
    rerank_timeout_s: float = Field(30.0, gt=0)         # reranking 请求超时时间

    # LLM for the Agent (OpenAI-compatible chat completions with tool calling)
    llm_backend: LlmBackend = LlmBackend.NONE
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "qwen3:8b"                         # LLM 模型名称
    llm_api_key: str | None = None                      # LLM API key
    llm_temperature: float = Field(0.0, ge=0, le=2)     # LLM 温度
    llm_max_tokens: int = Field(2048, ge=64)            # LLM 最大 token 数
    llm_timeout_s: float = Field(120.0, gt=0)           # LLM 请求超时时间

    # Fact extraction. llm / hybrid use the LLM above (TIO2_LLM_*), optionally with
    # another model name; without an LLM they fall back to rules.
    extract_backend: ExtractBackend = ExtractBackend.RULES
    extract_llm_model: str | None = None                  # default: llm_model
    # Sent as "reasoning_effort". "none" turns thinking off on Ollama (qwen3 etc.):
    # extraction is copying, and qwen3 thinking at temperature 0 can repeat itself until
    # max_tokens, which made every request time out. Empty: send nothing (for APIs that
    # reject the field).
    extract_llm_reasoning_effort: str | None = "none"
    extract_llm_temperature: float = Field(0.0, ge=0, le=2)
    extract_llm_max_tokens: int = Field(4096, ge=256)    # room for a reasoning model's thinking
    extract_llm_timeout_s: float = Field(300.0, gt=0)
    # Stop asking the LLM about a document after this many failed requests in a row
    # (the rest is extracted by the rules in hybrid mode).
    extract_llm_max_failures: int = Field(2, ge=1)      # LLM 抽取连续失败容忍次数

    # Agent loop
    agent_max_steps: int = Field(8, ge=1, le=20)        # Agent 执行的最大步数
    agent_history_turns: int = Field(4, ge=0, le=20)    # 历史问答轮数，用于作为上下文
    agent_tool_result_chars: int = Field(6000, ge=500)  # 单个工具结果发送给 LLM 的字符数上限

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def raw_dir(self) -> Path:
        """Original PDFs, stored as {sha256}.pdf."""
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        """Per-document intermediate results, one folder per document id."""
        return self.data_dir / "processed"

    @property
    def tmp_dir(self) -> Path:
        """Uploads in progress, before validation."""
        return self.data_dir / "tmp"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "tio2agent.db"

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.raw_dir, self.processed_dir, self.tmp_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
