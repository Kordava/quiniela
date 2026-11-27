"""Records shared by draw, odds, settlement and player-share providers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Literal

Sign = Literal["1", "X", "2"]
PlenoCategory = Literal["0", "1", "2", "M"]
PrizeCategory = Literal["p15", "14", "13", "12", "11", "10"]
SettlementTotalsStatus = Literal["verified", "conflict", "missing"]


@dataclass(frozen=True, slots=True)
class DrawRecord:
    """Provider identity, date and provenance for a historical draw."""

    provider: str
    provider_key: str
    draw_date: date
    source_url: str
    published_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class FixtureRecord:
    """Teams, result and optional goal categories at one draw position."""

    position: int
    home_team: str
    away_team: str
    home_goals: int | None
    away_goals: int | None
    sign: Sign | None
    pleno_home: PlenoCategory | None = None
    pleno_away: PlenoCategory | None = None


@dataclass(frozen=True, slots=True)
class ParsedDraw:
    """A provider draw and its ordered fixtures."""

    draw: DrawRecord
    fixtures: list[FixtureRecord]


@dataclass(frozen=True, slots=True)
class PaidPrizeCategory:
    """A prize category with winners and a known positive unit payout."""

    category: PrizeCategory
    winner_count: int
    unit_payout_cents: int
    state: Literal["paid"] = field(init=False, default="paid")


@dataclass(frozen=True, slots=True)
class UnpaidPrizeCategory:
    """A prize category recorded as unpaid."""

    category: PrizeCategory
    winner_count: int
    unit_payout_cents: Literal[0] = field(init=False, default=0)
    state: Literal["unpaid"] = field(init=False, default="unpaid")


@dataclass(frozen=True, slots=True)
class NoWinnersPrizeCategory:
    """A prize category with no winning tickets."""

    category: PrizeCategory
    winner_count: Literal[0] = field(init=False, default=0)
    unit_payout_cents: Literal[0] = field(init=False, default=0)
    state: Literal["no_winners"] = field(init=False, default="no_winners")


@dataclass(frozen=True, slots=True)
class RolloverPrizeCategory:
    """A prize category whose pool carries forward."""

    category: PrizeCategory
    winner_count: Literal[0] = field(init=False, default=0)
    unit_payout_cents: None = field(init=False, default=None)
    state: Literal["rollover"] = field(init=False, default="rollover")


@dataclass(frozen=True, slots=True)
class PendingPrizeCategory:
    """A prize category awaiting a settlement result."""

    category: PrizeCategory
    winner_count: None = field(init=False, default=None)
    unit_payout_cents: None = field(init=False, default=None)
    state: Literal["pending"] = field(init=False, default="pending")


PrizeCategoryResult = (
    PaidPrizeCategory
    | UnpaidPrizeCategory
    | NoWinnersPrizeCategory
    | RolloverPrizeCategory
    | PendingPrizeCategory
)


@dataclass(frozen=True, slots=True)
class ParsedSettlement:
    """Draw-level financial totals and category-level prize records."""

    accepted_bets: int | None
    reported_revenue_cents: int | None
    reported_prize_total_cents: int | None
    totals_status: SettlementTotalsStatus
    categories: tuple[PrizeCategoryResult, ...]


@dataclass(frozen=True, slots=True)
class PlayerShareSnapshotRecord:
    """Provider and publication details for a player-share snapshot."""

    provider: str
    provider_key: str
    season: str
    jornada: int
    draw_date: date
    cutoff_date: date
    source_url: str


@dataclass(frozen=True, slots=True)
class PlayerSharePositionRecord:
    """Public betting shares for one fixture in basis points."""

    position: int
    home_team: str
    away_team: str
    share_1_bp: int
    share_x_bp: int
    share_2_bp: int


@dataclass(frozen=True, slots=True)
class ParsedPlayerShareSnapshot:
    """Snapshot identity and the reported shares at each position."""

    snapshot: PlayerShareSnapshotRecord
    positions: tuple[PlayerSharePositionRecord, ...]


@dataclass(frozen=True, slots=True)
class OddsRecord:
    """Market prices and the observed result for one provider match."""

    provider_key: str
    competition: str
    season: str
    match_date: date
    home_team: str
    away_team: str
    home_goals: int | None
    away_goals: int | None
    result: Sign | None
    odd_home: float
    odd_draw: float
    odd_away: float
    odds_columns: str
    timing: str = "match_closing_proxy"


@dataclass(frozen=True, slots=True)
class MatchCandidate:
    """A potential fixture link with its score, method and date difference."""

    fixture_id: int
    odds_id: int
    score: float
    method: str
    date_distance_days: int
