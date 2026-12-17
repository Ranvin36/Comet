import csv
from pathlib import Path

import numpy as np

from ends import ends_3d, ends_2d, streak_rows

REPO_ROOT = Path(__file__).resolve().parents[1]
TRUST_TABLE = REPO_ROOT / "outputs" / "trust_table.csv"


def load_trust_table(path=TRUST_TABLE):
    table = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            key = (row["end"], row["length_bin"])
            table[key] = (float(row["sigma_along_px"]), float(row["sigma_across_px"]))
    return table


def length_bin(half_length):
    # Same bins as detection/evaluate_ends.py
    if half_length <= 4:
        return "<=4"
    if half_length <= 10:
        return "4-10"
    return ">10"


def add_end_errors(start_px, finish_px, table, rng):
    start_px = np.asarray(start_px, dtype=float)
    finish_px = np.asarray(finish_px, dtype=float)
    noisy_start = start_px.copy()
    noisy_finish = finish_px.copy()

    for i in range(len(start_px)):
        # Compute how far away the streak ends from its start in (u,v)
        streak = finish_px[i] - start_px[i]
        # Computer the length of the streak in pythagoras theorem
        length = np.linalg.norm(streak)
        if length == 0:
            continue

        # Compute the direction in pixels
        along_dir = streak / length                        
        # Compute the direction across the streak
        across_dir = np.array([-along_dir[1], along_dir[0]]) 
        bin_name = length_bin(length / 2)

        # Add a small random position error to each streak end.
        for end, point, out in (("start", start_px[i], noisy_start), ("finish", finish_px[i], noisy_finish)):
            # Look up the average error in pixels along and across the streak for this streak length bin
            sigma_along, sigma_across = table[(end, bin_name)]
            # Add a random error(based on the bell-shaped distribution) in pixels along and across the streak
            along = rng.normal(0, sigma_along)
            across = rng.normal(0, sigma_across)
            # Add the random error to the streak end position in pixels
            out[i] = point + along * along_dir + across * across_dir

    return noisy_start, noisy_finish


# Measured on real footage (detection/evaluate_ends.py, 79 videos)
MISS_RATE = 471 / (10817 + 64 + 471)     # ball visible but not detected: 4.1%
WRONG_BLOB_RATE = 64 / (10817 + 64)      # detection landed on something else: 0.6%


def add_misses(detected, rate, rng):
    # Each visible frame has a `rate` chance of being lost.
    detected = np.asarray(detected, dtype=bool)
    missed = detected & (rng.random(len(detected)) < rate)
    return detected & ~missed


def add_wrong_blobs(start_px, finish_px, detected, rate, width, height, rng):
    # Each detected frame has a `rate` chance of the streak being moved to a random spot in the image.
    start_px = np.asarray(start_px, dtype=float).copy()
    finish_px = np.asarray(finish_px, dtype=float).copy()
    wrong = np.asarray(detected, dtype=bool) & (rng.random(len(start_px)) < rate)

    for i in np.flatnonzero(wrong):
        streak = finish_px[i] - start_px[i]
        centre = np.array([rng.uniform(0, width), rng.uniform(0, height)])
        start_px[i] = centre - streak / 2
        finish_px[i] = centre + streak / 2
    return start_px, finish_px, wrong


def apply_noise(frames, start_px, finish_px, detected, width, height, rng,
                end_errors=True, misses=True, wrong_blobs=True, table=None):
    # Turn perfect streaks into detector-like rows. Each switch turns one kind of error on or off.
    if end_errors:
        table = table or load_trust_table()
        start_px, finish_px = add_end_errors(start_px, finish_px, table, rng)
    if misses:
        detected = add_misses(detected, MISS_RATE, rng)
    wrong = np.zeros(len(frames), dtype=bool)
    if wrong_blobs:
        start_px, finish_px, wrong = add_wrong_blobs(start_px, finish_px, detected, WRONG_BLOB_RATE, width, height, rng)
    return streak_rows(frames, start_px, finish_px, detected), wrong


if __name__ == "__main__":
    table = load_trust_table()
    for key, (along, across) in table.items():
        print(f"{key}: sigma along {along:.2f}, sigma across {across:.2f}")

    for half_length in [2.5, 6.67, 15]:
        bin_name = length_bin(half_length)
        print(f"half_length {half_length} -> bin {bin_name} -> start sigmas {table[('start', bin_name)]}")

    # one frame-1 streak from ends.py, repeated 10000 times
    rng = np.random.default_rng(0)
    start = np.tile([904.4, 541.8], (10000, 1))
    finish = np.tile([917.8, 542.3], (10000, 1))
    noisy_start, noisy_finish = add_end_errors(start, finish, table, rng)
    print("first noisy start:", np.round(noisy_start[0], 2))

    # measure the errors back the same way the trust table did
    along_dir = (finish[0] - start[0]) / np.linalg.norm(finish[0] - start[0])
    across_dir = np.array([-along_dir[1], along_dir[0]])
    error = noisy_start - start
    print(f"start sigma along  {np.std(error @ along_dir):.2f} (table 1.47)")
    print(f"start sigma across {np.std(error @ across_dir):.2f} (table 0.71)")

    # miss and wrong-blob rates over 100000 visible frames
    detected = np.ones(100000, dtype=bool)
    kept = add_misses(detected, MISS_RATE, rng)
    print(f"misses: {1 - kept.mean():.3f} (target {MISS_RATE:.3f})")
    big_start = np.tile([904.4, 541.8], (100000, 1))
    big_finish = np.tile([917.8, 542.3], (100000, 1))
    _, _, wrong = add_wrong_blobs(big_start, big_finish, detected, WRONG_BLOB_RATE, 1920, 1080, rng)
    print(f"wrong blobs: {wrong.mean():.4f} (target {WRONG_BLOB_RATE:.4f})")

    # one flight, perfect vs noisy
    frames, starts, finishes = ends_3d((0, 0, 1), (10, 0, 0), 4, 30, 0.004, drag_constant=0)
    start_px, finish_px, seen = ends_2d(starts, finishes, (0.5, -3, 1), (0.5, 0, 1), 1000, 1920, 1080)
    perfect = streak_rows(frames, start_px, finish_px, seen)
    noisy, wrong = apply_noise(frames, start_px, finish_px, seen, 1920, 1080, np.random.default_rng(1))
    for p, n in zip(perfect, noisy):
        if n["detected"]:
            print(f"frame {p['frame']}: perfect centre ({p['cx']:.1f}, {p['cy']:.1f}) "
                  f"-> noisy ({n['cx']:.1f}, {n['cy']:.1f}), half_length {p['half_length']:.2f} -> {n['half_length']:.2f}")
        else:
            print(f"frame {p['frame']}: missed")
