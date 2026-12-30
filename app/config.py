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

DEFAULT_OTHER_CATEGORIES: dict[str, str] = {
    "Islamic-Account-Banking": "Islamic savings accounts (saving_min_opening_amount, saving_currency, saving_interest_calculation)",
    "islamic-banking": "Islamic personal Murabaha finance (pfin_amount_max, pfin_tenor_max, pfin_min_income)",
    "Islamic-car-loans": "Islamic car Murabaha finance (carf_amount_max, carf_tenor_max, carf_min_income)",
    "islamic-business-finance": "Islamic SME/corporate finance (bizf_amount_max, bizf_tenor_max, bizf_min_income)",
    "islamic-mutual-funds": "Islamic Sharia-compliant mutual funds (imf_fund_type, imf_min_subscription, imf_frequency)",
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
    response_cache_ttl: int = 300
    catalog_snapshot_path: str = ""
    knowledge_snapshot_path: str = ""

    llm_base_url: str = "http://localhost:3001/v1"
    llm_api_key: str = ""
    llm_model: str = "auto:bankihub-chat"
    llm_reasoning_effort: str = "low"
    llm_temperature: float = 0.2
    llm_max_tokens: int = 1800
    llm_max_steps: int = 4
    llm_request_timeout: int = 20
    llm_total_timeout: int = 26

    redact_pii: bool = True
    max_results: int = 8


@lru_cache
def get_settings() -> Settings:
    return Settings()
