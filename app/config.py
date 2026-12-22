from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_RATE_ATTRIBUTES: dict[str, str] = {
    "personal-loans": "loan_interest_rate",
    "personal-car-loans": "loan_interest_rate",
    "home-loans": "loan_interest_rate",
    "personal-credit-cards": "interest_rate_apr",
    "personal-time-deposits": "interest_rate",
    "personal-certificates-of-deposit": "interest_rate",
    "personal-savings-accounts": "interest_rate_savings",
    "personal-current-accounts": "interest_rate_savings",
    "corporate-current-accounts": "interest_rate_savings",
    "business-loans": "interest_rate_business",
    "corporate-credit-cards": "interest_rate_apr_corp",
    "islamic-term-deposits": "islamic_interest_rate",
    "islamic-certificates-of-deposit": "icd_interest_rate",
    "islamic-credit-cards": "cc_interest_rate",
    "islamic-home-banking": "hfin_interest_rate",
    "islamic-current-account": "current_interest_rate",
    "islamic-corporate-credit-card": "cocc_interest_rate",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_host: str = "0.0.0.0"
    app_port: int = 8002
    log_level: str = "INFO"

    internal_token: str = ""

    backend_api_url: str = "http://api.test/api/v1"
    default_tenant: str = "eg"
    catalog_cache_ttl: int = 300
    knowledge_cache_ttl: int = 600
    catalog_snapshot_path: str = ""
    knowledge_snapshot_path: str = ""

    llm_base_url: str = "http://localhost:3001/v1"
    llm_api_key: str = ""
    llm_model: str = "auto:bankihub-chat"
    llm_reasoning_effort: str = "low"
    llm_temperature: float = 0.2
    llm_max_steps: int = 4
    llm_request_timeout: int = 12
    llm_total_timeout: int = 24

    redact_pii: bool = True
    max_results: int = 8


@lru_cache
def get_settings() -> Settings:
    return Settings()
