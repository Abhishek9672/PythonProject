"""Explicit-import Pydantic v2 request/response schemas for the FastAPI trading & scalping API."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field


class ScalpActionRequest(BaseModel):
    """Validated payload for POST /api/scalp/action."""
    model_config = ConfigDict(extra="allow")

    action: Literal[
        "arm_manual",
        "open",
        "cancel_arm",
        "close",
        "book_half",
        "tighten_trail",
        "toggle_trail",
        "practice_mode",
        "clear_manual",
    ]
    side: Optional[str] = None
    confirm_token: Optional[str] = None
    book: Optional[str] = None
    mode: Optional[str] = None


class PositionActionRequest(BaseModel):
    """Validated payload for POST /api/position (30-minute option advisor paper position)."""
    model_config = ConfigDict(extra="allow")

    action: Literal["open", "close"]
    side: Optional[str] = None
    reason: Optional[str] = None


class TelemetryRequest(BaseModel):
    """Browser-measured SSE wire delivery & frame render latencies (ms)."""
    model_config = ConfigDict(extra="ignore")

    sse_delivery: Optional[Union[List[float], float]] = None
    browser_render: Optional[Union[List[float], float]] = None


class AngelCredentialsRequest(BaseModel):
    """Save and/or test Angel One SmartAPI credentials (API key, Client Code, PIN, TOTP Secret, optional Static IP)."""
    model_config = ConfigDict(extra="ignore")

    api_key: Optional[str] = None
    client_code: Optional[str] = None
    pin: Optional[str] = None
    totp_secret: Optional[str] = None
    static_ip: Optional[str] = None


class ExecutionModeSwitchRequest(BaseModel):
    """Switch live runtime execution mode between `shadow`, `paper`, and `angel_live`."""
    model_config = ConfigDict(extra="ignore")

    mode: Literal["shadow", "paper", "angel_live"]
    live_lots: int = Field(default=1, ge=1, le=10)
    mirror_practice: bool = True
    confirm_live: bool = False
    allow_pilot_override: bool = False


class DayLockSettingsRequest(BaseModel):
    """Day profit lock settings from the dashboard (Rs)."""
    model_config = ConfigDict(extra="ignore")

    enabled: Optional[bool] = None
    target_rs: Optional[float] = Field(default=None, ge=0, le=1_000_000)
    keep_frac_above: Optional[float] = Field(default=None, ge=0, le=1)
    daily_loss_cap_rs: Optional[float] = Field(default=None, ge=0, le=1_000_000)
    trade_after_lock: Optional[bool] = None
    month_loss_cap_rs: Optional[float] = Field(default=None, ge=0, le=1_000_000)
    month_target_rs: Optional[float] = Field(default=None, ge=0, le=10_000_000)
    month_keep_frac: Optional[float] = Field(default=None, ge=0, le=1)
    real_money_mode: Optional[Literal["learning", "strict", "every"]] = None
    lots_until_proven: Optional[int] = Field(default=None, ge=1, le=4)


class WatchdogResumeResponse(BaseModel):
    ok: bool = True
    halted: bool = False
    pid: Optional[int] = None


class BookExposureSchema(BaseModel):
    model_config = ConfigDict(extra="allow")

    execution: bool
    research_only: bool = False
    open_count: int = 0
    open_risk_rs: float = 0.0
    used_rs: float = 0.0
    option_prem_rs: float = 0.0
    realised_today_rs: float = 0.0
    unrealised_rs: float = 0.0
    trades_today: int = 0
    stale_open_pos: bool = False


class PortfolioExposureSchema(BaseModel):
    model_config = ConfigDict(extra="allow")

    capital: float
    lot_size: int
    ledger_ok: bool = True
    ledger_errors: List[str] = Field(default_factory=list)
    stale_open_scalp: bool = False
    reservations_count: int = 0
    reserved_risk_rs: float = 0.0
    reserved_value_rs: float = 0.0
    all_time_realised_rs: float = 0.0
    portfolio_equity_rs: float
    realised_today_rs: float = 0.0
    unrealised_rs: float = 0.0
    net_today_rs: float = 0.0
    open_risk_rs: float = 0.0
    used_rs: float = 0.0
    option_prem_rs: float = 0.0
    net_beta_rs: float = 0.0
    net_beta_pct: float = 0.0
    sector_counts: Dict[str, int] = Field(default_factory=dict)
    sector_used_rs: Dict[str, float] = Field(default_factory=dict)
    call_exposure_count: int = 0
    put_exposure_count: int = 0
    books: Dict[str, BookExposureSchema] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    status: str
    degraded: bool
    market_open: bool
    degraded_reasons: List[str] = Field(default_factory=list)
    config_id: str
    mode: str
    stack: str = "fastapi+pydantic+apscheduler+duckdb+parquet"
    connections: Dict[str, Any] = Field(default_factory=dict)
    feeds: Dict[str, Any] = Field(default_factory=dict)
    feed_errors: Dict[str, Any] = Field(default_factory=dict)
    workers: Dict[str, Any] = Field(default_factory=dict)
    latency_ms: Dict[str, Any] = Field(default_factory=dict)
    drift: Dict[str, Any] = Field(default_factory=dict)
    portfolio: PortfolioExposureSchema
    uptime_s: float
    ts: str


class BarPointSchema(BaseModel):
    """Lightweight Charts compatible OHLC + VWAP/EMA/Regime bar."""
    time: int
    label: str
    session_date: Optional[str] = None
    open: float
    high: float
    low: float
    close: float
    vwap: Optional[float] = None
    ema20: Optional[float] = None
    regime: Optional[str] = None
    day_open: Optional[float] = None
    prev_close: Optional[float] = None


class LakehouseTableStat(BaseModel):
    name: str
    parquet_file: str
    rows: int
    size_kb: float
    updated_at: Optional[str] = None


class LakehouseSummaryResponse(BaseModel):
    ok: bool = True
    engine: str = "duckdb+pyarrow"
    parquet_dir: str
    tables: List[LakehouseTableStat] = Field(default_factory=list)
    regime_attribution: List[Dict[str, Any]] = Field(default_factory=list)
    book_rollup: List[Dict[str, Any]] = Field(default_factory=list)


__all__ = [
    "BarPointSchema",
    "BookExposureSchema",
    "HealthResponse",
    "LakehouseSummaryResponse",
    "LakehouseTableStat",
    "PortfolioExposureSchema",
    "PositionActionRequest",
    "ScalpActionRequest",
    "TelemetryRequest",
    "WatchdogResumeResponse",
]
