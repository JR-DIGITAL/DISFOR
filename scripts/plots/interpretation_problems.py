"""Plot NDMI time series of samples illustrating common interpretation problems.

Same layout as example_timeseries.py, but instead of one chip per label
segment, N_CHIPS random chips spread over the time series are shown. The time
series is split into N_CHIPS equally long parts (by observation count) and one
chip is drawn from each part, preferring fully clear leaf-on chips.

Usage (from the repository root):
    python scripts/plots/interpretation_problems.py [sample_id ...]
"""

import sys

import numpy as np

from plotting import (
    FIGURE_HOME,
    chip_preference_group,
    first_valid_chip,
    multi_sample_figure,
)

DEFAULT_SAMPLE_IDS = [3345, 1182, 2834]
N_CHIPS = 4
SEED = 42


def random_chips(sample, tiff_path):
    """N_CHIPS random chips, one from each of N_CHIPS parts of the time series"""
    # Seeded per sample, so a row doesn't change when other samples are added
    rng = np.random.default_rng([SEED, sample.sample_id])
    chips = []
    for part in np.array_split(np.arange(len(sample.dates)), N_CHIPS):
        group = chip_preference_group(sample, part)
        # Random order within the fully clear groups, clearest first otherwise
        order = np.lexsort((rng.random(len(part)), -sample.clear[part], group))
        chips.append(first_valid_chip(sample, part[order], tiff_path))
    return chips


if __name__ == "__main__":
    sample_ids = [int(s) for s in sys.argv[1:]] or DEFAULT_SAMPLE_IDS
    fig = multi_sample_figure(sample_ids, pick_chips=random_chips)
    fig.write_image(FIGURE_HOME / "interpretation_problems.pdf", scale=3)
    fig.write_image(FIGURE_HOME / "interpretation_problems.png", scale=3)
