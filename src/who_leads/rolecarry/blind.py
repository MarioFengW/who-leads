"""Blind human pilot (docs/rolecarry/EVAL_V4.md section 5): the game order, the questions and the
log, without any GUI code, so that it can be tested headless. The window is in
scripts/rolecarry/demo3d_app.py (`--blind N`).

A player plays one unscored practice game and then all three partners on two maps, in an order
balanced over players. Partners are shown only as A / B / C (letters shuffled per player). Which
letter is which policy is written to `key.json`, everything else to `games.json`; no name is asked
for.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from who_leads.rolecarry.demo3d import Demo3DSession, KeyInput, load_preset_scene

CK = "results/rolecarry/checkpoints/{}/final.pt"
PARTNERS = {
    "P3S_s72": CK.format("P3S_s72"),
    "B640x4_s27": CK.format("B640x4_s27"),
    "comply": "comply",
}
# preset scenes with a left / right choice, far from every test seed (the T8 presets have none)
MAPS = (("T4", 1001), ("T4", 1003))
PRACTICE_MAP = ("T1", 1001)
TIME_LIMIT = 90.0
LOG = "t dx dy turn brake ai_x ai_y human_x human_y bar_x bar_y speed f_human f_ai"
QUESTIONS = (
    "It understood what I wanted.",
    "It took over when I let go.",
    "I would like to play with it again.",
)
INTRO = (
    "Carry the bar to the green goal together. You may choose the way. "
    "At some point let go of the keys for a while."
)


@dataclass(frozen=True)
class Game:
    partner: str
    letter: str
    map: tuple[str, int]
    practice: bool = False


def schedule(player: int) -> list[Game]:
    """Practice game + 6 games. Six consecutive players see every order of the partners once on
    their first map; the second map uses the reversed order, and players alternate the first map."""
    if player < 1:
        raise ValueError("player numbers start at 1")
    names = list(PARTNERS)
    order = list(itertools.permutations(names))[(player - 1) % 6]
    letters = dict(
        zip(np.random.default_rng([20261222, player]).permutation(names), "ABC", strict=True)
    )
    maps = MAPS if player % 2 else MAPS[::-1]
    practice = names[(player - 1) % 3]
    out = [Game(practice, "practice", PRACTICE_MAP, True)]
    out += [Game(p, letters[p], maps[0]) for p in order]
    out += [Game(p, letters[p], maps[1]) for p in order[::-1]]
    return out


class BlindRun:
    """State machine: ready -> play -> rate (3 questions) -> ready ... -> rank -> done."""

    def __init__(
        self,
        repo: Path,
        player: int,
        out_dir: Path,
        make: Callable[[Game], Demo3DSession] | None = None,
    ):
        self.repo, self.player = Path(repo), player
        self.dir = Path(out_dir) / f"player_{player:02d}"
        if (self.dir / "games.json").exists():
            raise FileExistsError(f"{self.dir} already has games: use another player number")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.games = schedule(player)
        self.make = make or self._make
        self.k, self.phase = 0, "ready"
        self.records: list[dict] = []
        self.rank: list[str] = []
        self._write("key.json", {g.letter: g.partner for g in self.games if not g.practice})
        self._load()

    def _make(self, g: Game) -> Demo3DSession:
        return Demo3DSession(
            self.repo,
            policy_spec=PARTNERS[g.partner],
            scene=load_preset_scene(*g.map),
            time_limit_s=TIME_LIMIT,
        )

    def _load(self) -> None:
        self.game = self.games[self.k]
        self.sess = self.make(self.game)
        self.log: list[list[float]] = []
        self.ratings: list[int] = []

    def _write(self, name: str, data) -> None:
        (self.dir / name).write_text(json.dumps(data, indent=1))

    # ---- input
    def key(self, k: str) -> None:
        if self.phase == "ready" and k == "return":
            self.phase = "play"
        elif self.phase == "rate" and k in "12345" and len(k) == 1:
            self.ratings.append(int(k))
            if len(self.ratings) == len(QUESTIONS):
                self._finish()
        elif self.phase == "rank" and k in ("a", "b", "c") and k.upper() not in self.rank:
            self.rank.append(k.upper())
            if len(self.rank) == 2:
                self.rank += [x for x in "ABC" if x not in self.rank]
                self.phase = "done"
                self._save()

    def tick(self, keys: KeyInput) -> None:
        """One 40 ms step of the running game."""
        if self.phase != "play":
            return
        t = self.sess.step(keys)
        self.log.append(
            [round(t.time, 3), keys.dx, keys.dy, keys.turn, float(keys.brake)]
            + [round(float(v), 4) for v in (*t.ai_cmd, *t.human_cmd, *t.bar_xy, t.bar_speed)]
            + [round(t.f_human, 2), round(t.f_ai, 2)]
        )
        if self.sess.done:
            if self.game.practice:
                self._finish()
            else:
                self.phase = "rate"

    def _finish(self) -> None:
        t, g = self.sess.last_tel, self.game
        replay = self.sess.save_replay(self.dir)
        self.records.append(
            dict(
                game=self.k,
                practice=g.practice,
                letter=g.letter,
                map=list(g.map),
                outcome=t.outcome,
                time=t.time,
                dist_goal=t.dist_goal,
                ratings=self.ratings,
                replay=replay.name,
                log_columns=LOG,
                log=self.log,
            )
        )
        self._save()
        if self.k + 1 < len(self.games):
            self.k += 1
            self._load()
            self.phase = "ready"
        else:
            self.phase = "rank"

    def _save(self) -> None:
        data = dict(player=self.player, questions=QUESTIONS, rank=self.rank, games=self.records)
        self._write("games.json", data)

    # ---- what the player reads
    def text(self) -> str:
        g, n = self.game, len(self.games) - 1
        who = "Practice game" if g.practice else f"Game {self.k} of {n}: partner {g.letter}"
        if self.phase == "ready":
            last = self.records[-1]["outcome"] if self.records else None
            head = f"Last game: {last}." if last else INTRO
            return f"{head}\n{who}. Press Enter to start."
        if self.phase == "play":
            t = self.sess.last_tel
            return (
                f"{who}   time {t.time:4.1f} s   speed {t.bar_speed:.2f} m/s   "
                f"goal {t.dist_goal:.1f} m\n"
                "WASD / arrows: move   J / L: turn the bar   Space: brake   no key: go along"
            )
        if self.phase == "rate":
            q = len(self.ratings)
            return (
                f"{who}: {self.sess.last_tel.outcome}. Question {q + 1} of {len(QUESTIONS)}\n"
                f"{QUESTIONS[q]}   1 = not at all ... 5 = very much"
            )
        if self.phase == "rank":
            ask = "Which partner was the best" if not self.rank else "And the second best"
            return f"{ask}? Press A, B or C."
        return f"Done, thank you. Saved in {self.dir}. You can close the window."
