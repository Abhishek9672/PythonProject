"""APScheduler job orchestration for 5m readings, supervisor watchdog, and Parquet compaction."""
from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from . import config as _cfg
from .lakehouse import LAKEHOUSE

log = logging.getLogger("niftybot.scheduler")


class TradingScheduler:
    """Wraps APScheduler BackgroundScheduler with coalesced, single-instance market & ops jobs."""

    def __init__(self, telegram_commands: bool = True) -> None:
        # Only one process may poll Telegram commands, or /kill can land in the process that holds no position.
        self._telegram_commands = bool(telegram_commands)
        self.scheduler = BackgroundScheduler(
            timezone=_cfg.IST,
            job_defaults={"coalesce": True, "max_instances": 1, "misfire_grace_time": 15},
        )
        self._started = False

    def configure_dashboard_jobs(
        self,
        step_fn: Callable[[], None],
        watchdog_fn: Callable[[], None],
        save_fn: Callable[[], None],
        enable_parquet_sync: bool = True,
    ) -> None:
        self.scheduler.add_job(
            step_fn,
            trigger=IntervalTrigger(seconds=1.0, timezone=_cfg.IST),
            id="dashboard_5m_step",
            replace_existing=True,
        )
        self.scheduler.add_job(
            watchdog_fn,
            trigger=IntervalTrigger(seconds=5.0, timezone=_cfg.IST),
            id="bot_supervisor_watchdog",
            replace_existing=True,
        )
        if enable_parquet_sync:
            self.scheduler.add_job(
                lambda: LAKEHOUSE.sync_all(force=False),
                trigger=IntervalTrigger(seconds=30.0, timezone=_cfg.IST),
                id="parquet_lakehouse_sync",
                replace_existing=True,
            )
            self.scheduler.add_job(
                lambda: LAKEHOUSE.sync_all(force=True),
                trigger=CronTrigger(day_of_week="mon-fri", hour=15, minute=32, timezone=_cfg.IST),
                id="eod_parquet_compaction",
                replace_existing=True,
            )
        self.scheduler.add_job(
            save_fn,
            trigger=IntervalTrigger(seconds=60.0, timezone=_cfg.IST),
            id="state_snapshot_persist",
            replace_existing=True,
        )
        self.scheduler.add_job(
            self._check_december_holiday_calendar,
            trigger=CronTrigger(month="12", day_of_week="mon-fri", hour=9, minute=10, timezone=_cfg.IST),
            id="december_holiday_calendar_reminder",
            replace_existing=True,
        )
        self.scheduler.add_job(
            self._sync_daily_nse_fii_dii,
            trigger=CronTrigger(day_of_week="mon-fri", hour="9,18,19", minute=20, timezone=_cfg.IST),
            id="daily_nse_fii_dii_sync",
            replace_existing=True,
        )
        self.scheduler.add_job(
            self._rotate_disk_archives,
            trigger=CronTrigger(day_of_week="mon-fri", hour=15, minute=40, timezone=_cfg.IST),
            id="daily_archive_rotation",
            replace_existing=True,
        )
        self.scheduler.add_job(
            self._record_option_candles,
            trigger=CronTrigger(day_of_week="mon-fri", hour=15, minute=45, timezone=_cfg.IST),
            id="daily_option_candle_recorder",
            replace_existing=True,
            misfire_grace_time=3 * 3600,      # a sleeping Mac still records later that evening
        )
        from .mac_guard import TelegramCommandPoller

        self._tg_poller = TelegramCommandPoller()
        if self._tg_poller.enabled and getattr(self, "_telegram_commands", True):
            self.scheduler.add_job(
                self._tg_poller.poll_once,
                trigger=IntervalTrigger(seconds=5.0, timezone=_cfg.IST),
                id="telegram_phone_kill_switch",
                replace_existing=True,
            )

    @staticmethod
    def _record_option_candles() -> None:
        from .history5m import AngelData
        from .option_recorder import record_recent

        if not AngelData.available():
            log.info("Option candle recorder skipped: Angel credentials not configured")
            return
        res = record_recent()
        log.info("Option candle recorder: %s", "; ".join(f"{r['day']} {'ok' if r.get('ok') else r.get('error')}" for r in res))

    @staticmethod
    def _rotate_disk_archives() -> None:
        from .mac_guard import rotate_and_prune_archives

        rotate_and_prune_archives()

    @staticmethod
    def _sync_daily_nse_fii_dii() -> None:
        from .scalp_pipeline import fetch_and_append_nse_fii_dii

        res = fetch_and_append_nse_fii_dii()
        if res.get("ok"):
            log.info(
                "Daily NSE FII/DII sync: %s (+%d added, %d total real rows)",
                res.get("date"), res.get("added", 0), res.get("rows", 0),
            )

    @staticmethod
    def _check_december_holiday_calendar() -> None:
        import nifty50_bot as _nb_mod
        nb: Any = _nb_mod
        warn = nb.december_holiday_rollover_warning()
        if warn:
            nb.Alerter()(warn, "WARNING")

    def start(self) -> None:
        if not self._started:
            self.scheduler.start()
            self._started = True
            log.info("APScheduler started (%d jobs registered)", len(self.scheduler.get_jobs()))

    def shutdown(self) -> None:
        if self._started:
            try:
                self.scheduler.shutdown(wait=False)
            except Exception as exc:
                log.debug("APScheduler shutdown warning: %s", exc)
            self._started = False

    def status(self) -> Dict[str, Any]:
        jobs_info: List[Dict[str, Optional[str]]] = []
        if self._started:
            for j in self.scheduler.get_jobs():
                nxt: Optional[datetime] = getattr(j, "next_run_time", None)
                jobs_info.append({
                    "id": str(j.id),
                    "next_run": nxt.isoformat(timespec="seconds") if nxt else None,
                })
        return {
            "running": self._started,
            "engine": "APScheduler",
            "job_count": len(jobs_info),
            "jobs": jobs_info,
            "ts": round(time.time(), 2),
        }


__all__ = ["TradingScheduler"]
