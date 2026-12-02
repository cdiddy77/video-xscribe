"""Hashing and change metrics. Pure array maths - no ffmpeg involved."""
from __future__ import annotations

import numpy as np
import pytest

from xscribe import media


def test_hamming_counts_differing_bits():
    assert media.hamming(0b1011, 0b1001) == 1
    assert media.hamming(0, 0) == 0
    assert media.hamming(0, (1 << 64) - 1) == 64


def test_dhash_of_a_flat_frame_is_zero():
    # no pixel exceeds its left neighbour, so every bit is 0
    assert media.dhash(np.full((32, 32), 128, dtype=np.uint8)) == 0


def test_dhash_of_a_horizontal_ramp_is_all_ones():
    ramp = np.tile(np.linspace(0, 255, 32).astype(np.uint8), (32, 1))
    assert media.dhash(ramp) == (1 << 64) - 1


def test_hamming_array_matches_the_scalar_version():
    hashes = np.array([0, 1, 0xFF, 0xDEADBEEF, (1 << 64) - 1], dtype=np.uint64)
    ref = 0x0F0F0F0F
    got = media.hamming_array(hashes, ref)
    want = [media.hamming(int(h), ref) for h in hashes]
    assert list(got) == want


# --- block_absdiff ---------------------------------------------------------

def _dropdown_pair():
    """A light panel of dark text drawn over a light background.

    Proportions are chosen so the cell's *mean intensity is unchanged*: 15 dark
    pixels at 30 and 85 panel pixels at 230 average to exactly 200, the
    background value. This is the case the README calls out - a signed
    difference-of-means cancels to nothing here.
    """
    prev = np.full((90, 160), 200, dtype=np.uint8)
    cur = prev.copy()
    cur[0:10, 0:10] = 230       # the panel
    cur[0, 0:10] = 30           # 10 dark pixels
    cur[1, 0:5] = 30            # 5 more -> 15 of 100
    return prev, cur


def test_difference_of_means_would_miss_the_dropdown():
    prev, cur = _dropdown_pair()
    assert cur[0:10, 0:10].mean() == prev[0:10, 0:10].mean() == 200.0


def test_block_absdiff_sees_the_dropdown():
    prev, cur = _dropdown_pair()
    grid = media.block_absdiff(prev, cur)
    # (15*|30-200| + 85*|230-200|) / 100
    assert grid[0, 0] == 51.0


def test_block_absdiff_is_zero_away_from_the_change():
    prev, cur = _dropdown_pair()
    grid = media.block_absdiff(prev, cur)
    assert grid.shape == (9, 16)
    untouched = np.delete(grid.reshape(-1), 0)
    assert untouched.max() == 0.0


def test_block_absdiff_is_symmetric():
    prev, cur = _dropdown_pair()
    assert np.array_equal(media.block_absdiff(prev, cur),
                          media.block_absdiff(cur, prev))


# --- topk_mean -------------------------------------------------------------

def _blocks(values):
    b = np.zeros((1, 9, 16), dtype=np.float32)
    b[0, 0, :len(values)] = values
    return b


def test_topk_mean_averages_the_largest_cells():
    assert media.topk_mean(_blocks([1, 2, 3, 4, 5]), 4)[0] == 3.5


def test_topk_mean_of_one_is_the_max():
    assert media.topk_mean(_blocks([1, 2, 3, 4, 5]), 1)[0] == 5.0


def test_topk_above_one_damps_a_single_hot_cell():
    """A cursor lights one cell; a panel lights several adjacent ones."""
    cursor = media.topk_mean(_blocks([20, 0, 0, 0, 0]), 4)[0]
    panel = media.topk_mean(_blocks([20, 18, 17, 15, 0]), 4)[0]
    assert cursor < panel
    assert cursor == 5.0        # 20 spread over 4 cells


def test_topk_is_clamped_to_the_available_cells():
    b = _blocks([1, 2, 3, 4, 5])
    assert media.topk_mean(b, 10_000)[0] == pytest.approx(b.sum() / 144)
    assert media.topk_mean(b, 0)[0] == 5.0      # clamps up to 1


def test_topk_mean_returns_one_value_per_frame():
    assert media.topk_mean(np.zeros((7, 9, 16), dtype=np.float16), 4).shape == (7,)


# --- scan size ---------------------------------------------------------------

def test_scan_size_follows_the_aspect_ratio():
    assert media.auto_scan_size(1920, 1080) == (160, 90)
    assert media.auto_scan_size(1440, 1080) == (160, 120)      # 4:3
    assert media.auto_scan_size(1080, 1920) == (160, 284)      # portrait


def test_scan_size_doubles_above_1080p():
    assert media.auto_scan_size(3840, 2160) == (320, 180)


def test_explicit_scan_size_wins_and_tiny_values_are_clamped():
    assert media.auto_scan_size(1920, 1080, 240, 100) == (240, 100)
    assert media.auto_scan_size(1920, 1080, 8, 4) == (16, 9)
