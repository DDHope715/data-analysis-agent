from __future__ import annotations
from dataclasses import dataclass
from dotenv import load_dotenv
import os

load_dotenv()


@dataclass(frozen=True)
class Settings:
    dashscope_api_key: str
    dashscope_base_url: str
    model_name: str
    llm_temperature: float
    llm_max_tokens: int
    flask_debug: bool
    flask_port: int


def _load_settings() -> Settings:
    return Settings(
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY", ""),
        dashscope_base_url=os.getenv(
            "DASHSCOPE_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        ),
        model_name=os.getenv("MODEL_NAME", "qwen-max"),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.0")),
        llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "4096")),
        flask_debug=os.getenv("FLASK_DEBUG", "false").lower() == "true",
        flask_port=int(os.getenv("FLASK_PORT", "5000")),
    )


settings = _load_settings()
