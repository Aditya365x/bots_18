"""
Account-wide risk guard — the capital-protection layer for ALL bots.

Every bot runs as its own process (one Docker container each) but they all trade
ONE Binance wallet. Per-process risk checks therefore can't see the real danger,
which is the *aggregate*: 18 bots each losing "only" a little can drain the
account together. This guard fixes that by keeping a single shared risk state on
disk (logs/account_risk_state.<env>.json — logs/ is mounted into every
container) and having every bot consult it before each entry.

Controls (all configurable per bot via the YAML `risk:` block; professional
defaults are baked in so protection is ON even with no config):

  * Per-trade risk ceiling   — hard cap on % of equity risked on one trade.
  * Daily loss limit         — halt NEW entries for the rest of the UTC day once
                               the account is down this % from the day's start.
  * Max drawdown halt        — hard stop (needs manual reset) if equity falls
                               this % below the observed peak. Protects capital
                               and banked profit.
  * Consecutive-loss cooldown— after N losses in a row, cool down for M minutes.
  * Max concurrent positions — cap simultaneous open positions across ALL bots.
  * Portfolio heat cap       — sum of open-trade risk must stay under this % of
                               equity (total "money at risk" at any instant).

The state file is shared and updated under a simple cross-platform file lock.
Locking is fail-open: if the lock can't be taken (e.g. a crashed peer left a
stale lock), the guard proceeds rather than freezing trading — a stale lock
older than LOCK_STALE_SECONDS is reclaimed.

To RESET a max-drawdown halt (it is intentionally sticky), delete the state file
or run:  python -m bots.core.risk_guard --reset
"""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass

from .logger import get_logger

log = get_logger("risk_guard")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
_STATE_DIR = os.path.join(_REPO_ROOT, "logs")

LOCK_STALE_SECONDS = 30
LOCK_TIMEOUT_SECONDS = 5.0

ACTIVE = "ACTIVE"
LOCKED_DAY = "LOCKED_DAY"      # resets at the next UTC day
HALTED_DD = "HALTED_DD"        # sticky — needs manual reset


@dataclass
class RiskLimits:
    """Professional defaults. Override any of these in the YAML `risk:` block."""
    enabled: bool = True
    max_risk_per_trade_pct: float = 1.0      # hard ceiling on per-trade risk
    daily_loss_limit_pct: float = 5.0        # stop new entries for the UTC day
    max_drawdown_pct: float = 15.0           # sticky halt below peak
    max_consecutive_losses: int = 6
    cooldown_minutes: int = 120              # cooldown after the loss streak
    max_concurrent_positions: int = 6        # account-wide
    max_portfolio_risk_pct: float = 6.0      # total open risk vs equity
    min_seconds_between_trades: int = 0       # account-wide spacing (0 = off)

    @classmethod
    def from_cfg(cls, risk: dict | None) -> "RiskLimits":
        risk = risk or {}
        out = cls()
        for k in vars(out):
            if k in risk and risk[k] is not None:
                cur = getattr(out, k)
                try:
                    setattr(out, k, type(cur)(risk[k]))
                except (TypeError, ValueError):
                    pass
        return out


def _default_state(equity: float, day: str) -> dict:
    return {
        "day": day,
        "day_start_equity": equity,
        "peak_equity": equity,
        "last_equity": equity,
        "realized_today": 0.0,
        "consecutive_losses": 0,
        "cooldown_until": 0.0,
        "last_trade_ts": 0.0,
        "state": ACTIVE,
        "state_reason": "",
        "open_positions": {},      # symbol -> risk_usdt at open
    }


def _utc_day() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


class RiskGuard:
    """One instance per bot process; coordinates via the shared state file."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.limits = RiskLimits.from_cfg(getattr(cfg, "risk", None))
        env = getattr(cfg, "env_label", "LIVE")
        # Separate simulated (DEMO/TESTNET) from real (LIVE) so a dry-run test
        # never locks out — or unlocks — real trading.
        self.path = os.path.join(_STATE_DIR, f"account_risk_state.{env}.json")
        self.lock_path = self.path + ".lock"
        self._notified: set[str] = set()       # throttle repeat block alerts
        os.makedirs(_STATE_DIR, exist_ok=True)

    # ------------------------------------------------------------ locking #
    @contextmanager
    def _locked(self):
        acquired = False
        fd = None
        deadline = time.time() + LOCK_TIMEOUT_SECONDS
        while time.time() < deadline:
            try:
                fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR)
                os.write(fd, str(os.getpid()).encode())
                acquired = True
                break
            except FileExistsError:
                # reclaim a stale lock left by a crashed peer
                try:
                    age = time.time() - os.path.getmtime(self.lock_path)
                    if age > LOCK_STALE_SECONDS:
                        os.remove(self.lock_path)
                        continue
                except OSError:
                    pass
                time.sleep(0.05)
        try:
            if not acquired:
                log.warning("risk lock timeout — proceeding without lock")
            yield
        finally:
            if acquired and fd is not None:
                try:
                    os.close(fd)
                    os.remove(self.lock_path)
                except OSError:
                    pass

    # --------------------------------------------------------- state I/O #
    def _load(self, equity: float) -> dict:
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                s = json.load(fh)
        except (OSError, ValueError):
            s = _default_state(equity, _utc_day())
        # daily roll-over (keeps the sticky drawdown halt)
        today = _utc_day()
        if s.get("day") != today:
            sticky = s.get("state") == HALTED_DD
            peak = max(float(s.get("peak_equity", equity)), equity)
            s = _default_state(equity, today)
            s["peak_equity"] = peak
            if sticky:
                s["state"] = HALTED_DD
                s["state_reason"] = "max drawdown halt (manual reset required)"
        return s

    def _save(self, s: dict) -> None:
        try:
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(s, fh, indent=2)
            os.replace(tmp, self.path)
        except OSError as exc:
            log.warning("risk state save failed: %s", exc)

    # --------------------------------------------------------- public API #
    def cap_risk_pct(self, configured_pct: float) -> float:
        """Clamp a bot's per-trade risk % to the account ceiling."""
        if not self.limits.enabled:
            return configured_pct
        return min(configured_pct, self.limits.max_risk_per_trade_pct)

    def cap_risk_usdt(self, configured_usdt: float, equity: float) -> float:
        """Clamp an absolute-$ risk to the account ceiling (% of equity)."""
        if not self.limits.enabled or equity <= 0:
            return configured_usdt
        ceiling = equity * (self.limits.max_risk_per_trade_pct / 100.0)
        return min(configured_usdt, ceiling)

    def pretrade_check(self, symbol: str, equity: float,
                       prospective_risk_usdt: float) -> tuple[bool, str]:
        """Return (ok, reason). Call right before opening a trade."""
        if not self.limits.enabled:
            return True, "ok"
        if equity <= 0:
            return True, "ok"  # no equity reading -> don't block on bad data
        lim = self.limits
        with self._locked():
            s = self._load(equity)
            s["last_equity"] = equity
            if equity > s.get("peak_equity", equity):
                s["peak_equity"] = equity

            ok, reason = True, "ok"
            day_start = max(float(s.get("day_start_equity", equity)), 1e-9)
            peak = max(float(s.get("peak_equity", equity)), 1e-9)
            day_dd = (day_start - equity) / day_start
            peak_dd = (peak - equity) / peak
            openp = s.get("open_positions", {})

            if s.get("state") == HALTED_DD:
                ok, reason = False, "account halted (max drawdown — manual reset)"
            elif peak_dd >= lim.max_drawdown_pct / 100.0:
                s["state"] = HALTED_DD
                s["state_reason"] = f"max drawdown {peak_dd:.1%} >= {lim.max_drawdown_pct}%"
                ok, reason = False, s["state_reason"]
            elif day_dd >= lim.daily_loss_limit_pct / 100.0:
                s["state"] = LOCKED_DAY
                s["state_reason"] = f"daily loss {day_dd:.1%} >= {lim.daily_loss_limit_pct}%"
                ok, reason = False, s["state_reason"]
            elif s.get("state") == LOCKED_DAY:
                ok, reason = False, s.get("state_reason", "daily loss limit")
            elif (s.get("consecutive_losses", 0) >= lim.max_consecutive_losses
                  and time.time() < s.get("cooldown_until", 0.0)):
                mins = (s["cooldown_until"] - time.time()) / 60.0
                ok, reason = False, f"{s['consecutive_losses']} losses in a row — cooldown {mins:.0f}m"
            elif (lim.min_seconds_between_trades > 0
                  and time.time() - s.get("last_trade_ts", 0.0) < lim.min_seconds_between_trades):
                ok, reason = False, "trade-spacing cooldown"
            elif symbol not in openp and len(openp) >= lim.max_concurrent_positions:
                ok, reason = False, f"max {lim.max_concurrent_positions} concurrent positions open"
            else:
                heat = sum(float(v) for v in openp.values()) + max(0.0, prospective_risk_usdt)
                if heat / equity > lim.max_portfolio_risk_pct / 100.0:
                    ok, reason = False, (f"portfolio heat {heat/equity:.1%} > "
                                         f"{lim.max_portfolio_risk_pct}% (open risk too high)")

            self._save(s)
            return ok, reason

    def on_open(self, symbol: str, risk_usdt: float) -> None:
        if not self.limits.enabled:
            return
        with self._locked():
            s = self._load(self._last_equity_hint())
            s.setdefault("open_positions", {})[symbol] = round(float(risk_usdt), 4)
            s["last_trade_ts"] = time.time()
            self._save(s)

    def on_close(self, symbol: str, pnl_usdt: float | None, equity: float) -> None:
        if not self.limits.enabled:
            return
        with self._locked():
            s = self._load(equity if equity > 0 else self._last_equity_hint())
            s.get("open_positions", {}).pop(symbol, None)
            if pnl_usdt is not None:
                s["realized_today"] = float(s.get("realized_today", 0.0)) + float(pnl_usdt)
                if pnl_usdt < 0:
                    s["consecutive_losses"] = int(s.get("consecutive_losses", 0)) + 1
                    if s["consecutive_losses"] >= self.limits.max_consecutive_losses:
                        s["cooldown_until"] = time.time() + self.limits.cooldown_minutes * 60
                else:
                    s["consecutive_losses"] = 0
            if equity > 0 and equity > s.get("peak_equity", 0.0):
                s["peak_equity"] = equity
            self._save(s)

    def should_notify(self, reason: str) -> bool:
        """True only the first time a given block reason is seen (anti-spam)."""
        if reason in self._notified:
            return False
        self._notified.add(reason)
        return True

    def clear_notify(self) -> None:
        self._notified.clear()

    def _last_equity_hint(self) -> float:
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                return float(json.load(fh).get("last_equity", 0.0))
        except (OSError, ValueError):
            return 0.0


# ---------------------------------------------------------------------------
# CLI: inspect / reset the shared state
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Account risk guard state tool")
    ap.add_argument("--env", default="LIVE", help="DEMO | TESTNET | LIVE")
    ap.add_argument("--reset", action="store_true", help="delete the state file")
    args = ap.parse_args()

    path = os.path.join(_STATE_DIR, f"account_risk_state.{args.env}.json")
    if args.reset:
        try:
            os.remove(path)
            print(f"reset: removed {path}")
        except FileNotFoundError:
            print(f"nothing to reset: {path} does not exist")
    else:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                print(json.dumps(json.load(fh), indent=2))
        except FileNotFoundError:
            print(f"no state yet: {path}")
