"""How much listening do the test designs need? A calculation with an imaginary listener, not a measurement of the user.

1. Adoption rules: how often is a change adopted if the user would pick it with probability p in any one vote?
2. Finding a preferred setting on 8 axes: the current engine (PairwiseGP, "which one do you like" only) against answers
   that give a direction ("nearer / farther", "drier / wetter", ...) on three of the axes per listen.

    listening_design.py
"""

from __future__ import annotations

import common  # noqa: F401  (puts src/ on the path)
import numpy as np
from scipy.stats import binom, norm

AXES = 8
CHOICE_NOISE = 0.10  # a utility gap of this size is judged correctly 73 % of the time
DIRECTION_NOISE = 0.12  # on a 0..1 axis: at this distance the direction is named correctly 84 % of the time


def adoption(p: float) -> tuple[float, float, float]:
    """(three wins of three, two or more of three, new rule: at least four of six votes, i.e. a lead of two)."""
    return tuple(float(binom.sf(least - 1, votes, p)) for least, votes in ((3, 3), (2, 3), (4, 6)))


def likes_only(target: np.ndarray, listens: int, rng: np.random.Generator) -> list[float]:
    from mix_automation.v11.preference_bo import PairwiseGP

    def utility(x: np.ndarray) -> float:
        return -float(np.sum((x - target) ** 2))

    pts = [np.full(AXES, 0.5), np.clip(0.5 + rng.normal(0, 0.22, AXES), 0, 1)]
    seen, out, i, j = [], [], 0, 1
    for k in range(listens):
        first = rng.random() < 1 / (1 + np.exp(-(utility(pts[i]) - utility(pts[j])) / CHOICE_NOISE))
        seen.append((i, j, 1.0) if first else (j, i, 1.0))
        gp = PairwiseGP()
        x = np.vstack(pts)
        gp.fit(x, seen)
        best = int(np.argmax(gp.predict(x)[0]))
        out.append(float(np.sqrt(np.mean((pts[best] - target) ** 2))))
        # same proposal scheme as preference_bo.propose_next_pair
        pool = np.vstack([np.clip(pts[best] + rng.normal(0, 0.22, (600, AXES)), 0, 1), rng.uniform(0, 1, (300, AXES))])
        pool = pool[np.linalg.norm(pool - pts[best], axis=1) >= (0.36 if k < 3 else 0.26)]
        mu, sd = gp.predict(pool)
        pts.append(pool[int(np.argmax(mu + (1.6 if k < 7 else 1.0) * sd))])
        i, j = best, len(pts) - 1
    return out


def directions(target: np.ndarray, listens: int, rng: np.random.Generator, per_listen: int = 3) -> list[float]:
    grid = np.linspace(0, 1, 201)
    belief, x, out, k = np.ones((AXES, grid.size)), np.full(AXES, 0.5), [], 0
    for _ in range(listens):
        for _ in range(per_listen):
            i, k = k % AXES, k + 1
            up = rng.random() < norm.cdf((target[i] - x[i]) / DIRECTION_NOISE)
            like = norm.cdf((grid - x[i]) / DIRECTION_NOISE)
            belief[i] *= like if up else 1 - like
            belief[i] /= belief[i].sum()
            x[i] = float(grid @ belief[i])
        out.append(float(np.sqrt(np.mean((x - target) ** 2))))
    return out


def main() -> None:
    print("chance that the change is adopted     3 of 3   2 of 3   4 of 6")
    for p, what in ((0.75, "good change, picked 3 times in 4"), (0.5, "no real difference"), (0.3, "worse, picked 3 times in 10")):
        print(f"  {what:34s}" + "".join(f"{x:8.0%}" for x in adoption(p)))
    print(f"chance of a licence by luck: 8 of 10 {binom.sf(7, 10, 0.5):.1%}, 9 of 10 {binom.sf(8, 10, 0.5):.1%}, one of three candidates {1 - (1 - binom.sf(7, 10, 0.5)) ** 3:.0%}")
    runs = 40
    likes, direct = [], []
    for r in range(runs):
        rng = np.random.default_rng(100 + r)
        target = np.clip(rng.normal(0.5, 0.2, AXES), 0.05, 0.95)
        likes.append(likes_only(target, 48, rng))
        direct.append(directions(target, 48, rng))
    print(f"\nmean distance to the preferred point on {AXES} axes ({runs} imaginary listeners; the start is 0.20)")
    print("  listens   likes only   three directions")
    for n in (12, 24, 48):
        print(f"  {n:7d}{np.mean([a[n - 1] for a in likes]):13.2f}{np.mean([a[n - 1] for a in direct]):19.2f}")


if __name__ == "__main__":
    main()
