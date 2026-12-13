"""Times the naive O(n * w) and the fast O(n) rolling features and checks the results match.

Run: python bench.py
"""
import time

import numpy as np

from features import rolling_stats_fast, rolling_stats_naive


def timed(function, *args):
    start = time.perf_counter()
    result = function(*args)
    return result, time.perf_counter() - start


def main():
    rng = np.random.default_rng(0)
    w = 48
    print(f"window = {w} hours\n{'n':>8}{'naive (s)':>12}{'fast (s)':>12}{'speed-up':>10}  same result")
    for n in (2_000, 8_000, 32_000):
        x = rng.normal(size=n).cumsum()
        slow, t_slow = timed(rolling_stats_naive, x, w)
        fast, t_fast = timed(rolling_stats_fast, x, w)
        same = all(np.allclose(a[w - 1:], b[w - 1:], atol=1e-6) for a, b in zip(slow, fast))
        print(f"{n:>8}{t_slow:>12.3f}{t_fast:>12.4f}{t_slow / t_fast:>9.0f}x  {same}")
    print("\nNaive time grows with n * w; the cumulative-sum version grows with n only.")


if __name__ == "__main__":
    main()
