"""Match-state containers used by the simulator, API and strategy module."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class TeamSheet:
    team: str
    batting_order: list[str]          # player ids in batting order (up to 11)
    bowlers: list[str]                # player ids available to bowl


@dataclass
class InningsState:
    innings_no: int = 1
    runs: int = 0
    wickets: int = 0
    legal_balls: int = 0
    target: int | None = None         # runs required to win (innings 2 only)
    striker: str | None = None
    non_striker: str | None = None
    dismissed: list[str] = field(default_factory=list)
    batter_runs: dict[str, int] = field(default_factory=dict)
    batter_balls: dict[str, int] = field(default_factory=dict)
    partnership_runs: int = 0
    bowler_balls: dict[str, int] = field(default_factory=dict)
    bowler_runs: dict[str, int] = field(default_factory=dict)
    current_bowler: str | None = None     # bowler of an over in progress
    last_over_bowler: str | None = None   # bowler of the previous completed over

    @property
    def overs(self) -> str:
        return f"{self.legal_balls // 6}.{self.legal_balls % 6}"


@dataclass
class MatchContext:
    venue_id: int
    season: int
    batting_first: TeamSheet
    batting_second: TeamSheet
    state: InningsState

    @property
    def batting(self) -> TeamSheet:
        return self.batting_first if self.state.innings_no == 1 else self.batting_second

    @property
    def bowling(self) -> TeamSheet:
        return self.batting_second if self.state.innings_no == 1 else self.batting_first

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> MatchContext:
        return cls(
            venue_id=int(d["venue_id"]),
            season=int(d["season"]),
            batting_first=TeamSheet(**d["batting_first"]),
            batting_second=TeamSheet(**d["batting_second"]),
            state=InningsState(**d["state"]),
        )
