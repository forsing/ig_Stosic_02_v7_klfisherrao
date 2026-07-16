from __future__ import annotations

# IG = Information Geometry (informaciona geometrija) 

"""
inspiration / upgrade  <--->  inspiracija / nadogradnja


Dragan Stošić / dva rada LUCES / ESP32 osvetljenje: 

1. Empirijska IG: Fisher metric, Multi-Chart (kad signal padne prelaz chartova), Christoffel / Levi-Civita, Histerezis.
https://zenodo.org/records/20094759
(DOI 10.5281/zenodo.20094759) — Fisher, chartovi, Christoffel, histerezis.

2. Ceo experimentalni sloj (paper + data + PVS) — ovo je „journal-ready“ paket. 
isti Manifold + mikro-ekscitacija + Fisher-preconditioned kontrola (A/B −25% jitter) + PVS dokazi + senzorski CSV.
https://zenodo.org/records/20389804
(novija PDF verzija: https://zenodo.org/records/20393695)
Naslov: Excitation-Dependent Observability Geometry…
Sadrži: paper 15 str, 6 CSV (boot…), serial logovi, PVS dokazi, A/B Boot 291 (GEO −25% jitter).
"""


"""
Fisher metrika na porodici raspodela nad istorijom (npr. frekvencije / uslovne raspodele)
multi-chart kad „observabilnost“ padne (npr. drugačiji režim / era)
natural gradient (Fisher precondition) ako nešto optimizujem 
histerezis putanja kroz vreme
mikro-ekscitacija (loto ne možeš da „probudiš“ kao lampu); PVS dokazi.
"""



"""
KL / Fisher–Rao udaljenost prozora (mera „pomeraja“ režima) → next.

Dva susedna prozora: p_prev, p_now (WINDOW).
  KL(p_now || p_prev) = Σ p_now log(p_now/p_prev)
  FR² ≈ Σ (√p_now − √p_prev)²          (Hellinger≈Fisher–Rao diskretno)

Po koordinati: doprinos d_i = p_now,i log(p_now,i/p_prev,i)
Skor: d_i + blagi excess vs global; ban last; jedna next.
CSV ceo, seed=39.
"""



import csv
from collections import Counter
from pathlib import Path

import numpy as np

SEED = 39
FRONT_N = 39
FRONT_SELECT = 7
WINDOW = 100
CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "loto7_4650_k56.csv"

np.random.seed(SEED)


def load_draws(csv_path: Path = CSV_PATH) -> np.ndarray:
    draws = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if len(row) < FRONT_SELECT:
                continue
            try:
                draw = sorted(int(x.strip()) for x in row[:FRONT_SELECT])
            except ValueError:
                continue
            if len(draw) == FRONT_SELECT and all(1 <= x <= FRONT_N for x in draw):
                if len(set(draw)) == FRONT_SELECT:
                    draws.append(draw)
    if not draws:
        raise ValueError(f"Nema validnih kola u {csv_path}")
    return np.array(draws, dtype=int)


def window_p(draws: np.ndarray, end: int, w: int = WINDOW) -> np.ndarray:
    start = max(0, end - w)
    chunk = draws[start:end]
    cnt = Counter(chunk.reshape(-1).tolist())
    n_slots = max(len(chunk) * FRONT_SELECT, 1)
    p = np.array([cnt.get(i, 0) / n_slots for i in range(1, FRONT_N + 1)], dtype=float)
    p = np.clip(p, 1e-12, None)
    return p / p.sum()


def global_p(draws: np.ndarray) -> np.ndarray:
    cnt = Counter(draws.reshape(-1).tolist())
    n_slots = len(draws) * FRONT_SELECT
    p = np.array([cnt.get(i, 0) / n_slots for i in range(1, FRONT_N + 1)], dtype=float)
    return p


def kl_terms(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Po-broju KL doprinos p_i log(p_i/q_i)."""
    return p * np.log(p / q)


def fisher_rao_sq(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum((np.sqrt(p) - np.sqrt(q)) ** 2))


def number_scores(
    kl_i: np.ndarray,
    p_now: np.ndarray,
    p_glob: np.ndarray,
    ban: set[int],
) -> dict[int, float]:
    out = {}
    for i in range(FRONT_N):
        n = i + 1
        if n in ban:
            out[n] = -1e18
        else:
            # rastući KL doprinos = režim se pomera ka tom broju
            out[n] = float(kl_i[i] + 0.25 * (p_now[i] - p_glob[i]))
    return out


def _combo_fit(
    combo: list[int],
    score: dict[int, float],
    target_sum: float,
    pos_means: list[float],
    target_odd: float,
    ban: set[int],
) -> float:
    nums = sorted(combo)
    if any(x in ban for x in nums):
        return -1e18
    s = sum(score[x] for x in nums)
    s -= 0.08 * abs(sum(nums) - target_sum)
    s -= 0.04 * sum(abs(nums[i] - pos_means[i]) for i in range(FRONT_SELECT))
    odd = sum(1 for x in nums if x % 2)
    s -= 0.3 * abs(odd - target_odd)
    return s


def predict_next(draws: np.ndarray, score: dict[int, float], ban: set[int]) -> list[int]:
    ranked = sorted((n for n in score if n not in ban), key=lambda n: (-score[n], n))
    target_sum = float(draws.sum(axis=1).mean())
    pos_means = [float(draws[:, i].mean()) for i in range(FRONT_SELECT)]
    target_odd = float(np.mean([sum(1 for x in d if x % 2) for d in draws]))

    candidates = [sorted(ranked[:FRONT_SELECT])]
    for start in range(0, min(20, len(ranked) - FRONT_SELECT + 1)):
        candidates.append(sorted(ranked[start : start + FRONT_SELECT]))

    best, best_fit = None, -1e18
    for base in candidates:
        fit = _combo_fit(base, score, target_sum, pos_means, target_odd, ban)
        if fit > best_fit:
            best_fit, best = fit, list(base)
        for i in range(FRONT_SELECT):
            for repl in ranked[:30]:
                cand = sorted(set(base[:i] + base[i + 1 :] + [repl]))
                if len(cand) != FRONT_SELECT:
                    continue
                fit = _combo_fit(cand, score, target_sum, pos_means, target_odd, ban)
                if fit > best_fit:
                    best_fit, best = fit, cand
    return best if best is not None else sorted(ranked[:FRONT_SELECT])


def run_ig_02_v7(csv_path: Path = CSV_PATH) -> None:
    draws = load_draws(csv_path)
    last = draws[-1]
    ban = set(int(x) for x in last.tolist())
    n = len(draws)
    p_prev = window_p(draws, n - 1, WINDOW)
    p_now = window_p(draws, n, WINDOW)
    p_glob = global_p(draws)

    kl_i = kl_terms(p_now, p_prev)
    kl = float(kl_i.sum())
    fr2 = fisher_rao_sq(p_now, p_prev)
    score = number_scores(kl_i, p_now, p_glob, ban)

    print(f"CSV: {csv_path.name}")
    print(f"Kola: {n} | seed={SEED} | WINDOW={WINDOW} | ig_02_v7 KL / Fisher–Rao")
    print(f"last: {last.tolist()}")
    print()

    print("=== udaljenost režima ===")
    print(
        {
            "KL(now||prev)": round(kl, 8),
            "FR2_hellinger": round(fr2, 8),
            "l2(p_now-p_prev)": round(float(np.linalg.norm(p_now - p_prev)), 8),
        }
    )
    print()

    ranked = sorted(
        ((n_, float(kl_i[n_ - 1]), float(score[n_])) for n_ in range(1, FRONT_N + 1) if n_ not in ban),
        key=lambda t: (-t[2], t[0]),
    )
    print("=== top12 skor (KL_i + excess, ban last) ===")
    print([(n_, round(k, 8), round(sc, 6)) for n_, k, sc in ranked[:12]])
    print()

    combo = predict_next(draws, score, ban)
    print("=== next (ig_02_v7 KL / Fisher–Rao) ===")
    print("next:", combo)
    print("overlap last:", sorted(set(combo) & ban))


if __name__ == "__main__":
    run_ig_02_v7()



"""
CSV: loto7_4650_k56.csv
Kola: 4650 | seed=39 | WINDOW=100 | ig_02_v7 KL / Fisher–Rao
last: [4, 5, 6, 11, 12, 18, 28]

=== udaljenost režima ===
{'KL(now||prev)': 0.00041268, 'FR2_hellinger': 0.00020639, 'l2(p_now-p_prev)': 0.00451754}

=== top12 skor (KL_i + excess, ban last) ===
[(1, 0.0, 0.003537), (29, 0.0, 0.002369), (14, 0.0, 0.001978), (27, 0.0, 0.001774), (16, 0.0, 0.001755), (24, 0.0, 0.00174), (8, 0.0, 0.001544), (38, 0.0, 0.00101), (34, 0.0, 0.000415), (9, 0.0, 0.000288), (7, 0.0, 0.000257), (3, 0.0, 3.8e-05)]

=== next (ig_02_v7 KL / Fisher–Rao) ===
next: [3, 13, 17, 20, 22, 30, 35]
overlap last: []
"""
