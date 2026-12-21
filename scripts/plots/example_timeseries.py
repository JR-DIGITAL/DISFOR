"""Plot NDMI time series of several samples with one image chip per label segment.

Usage (from the repository root):
    python scripts/plots/example_timeseries.py [sample_id ...]
"""

import sys

from plotting import FIGURE_HOME, multi_sample_figure, segment_chips

# Clear cut, thinning with canopy closure, bark beetle without salvage, gypsy moth,
# windthrow with salvage, wildfire
DEFAULT_SAMPLE_IDS = [2739, 3087, 862, 564, 3540, 172]


if __name__ == "__main__":
    sample_ids = [int(s) for s in sys.argv[1:]] or DEFAULT_SAMPLE_IDS
    fig = multi_sample_figure(sample_ids, pick_chips=segment_chips)
    fig.write_image(FIGURE_HOME / "f03_multi.pdf", scale=3)
    fig.write_image(FIGURE_HOME / "f03_multi.png", scale=3)
