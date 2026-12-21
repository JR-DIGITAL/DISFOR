"""Shared code for the NDMI time series figures with example image chips.

A sample's NDMI time series shows label segments as shaded boxes and events
(see EVENT_LABELS) as dashed vertical bars. The image chips shown next to it
are numbered, and the observations they were taken from are marked with the
same numbers in the time series.

Two layouts are available:
    multi_sample_figure: one row per sample, time series left, chips right
    single_sample_figure: one sample, chips on top, time series below

Which chips are shown is decided by a pick_chips(sample, tiff_path) function
returning a list of Chip, e.g. segment_chips (one chip per label segment).
"""

import importlib.util
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import tifffile
from plotly.subplots import make_subplots

import disfor

SCRIPTS_DIR = Path(__file__).parent.parent
DATA_DIR = SCRIPTS_DIR.parent / "data"
FIGURE_HOME = (
    Path.home()
    / "Documents"
    / "Projects"
    / "2026"
    / "DISFOR"
    / "DISFOR-Paper"
    / "figures"
)

# scripts/utils.py is loaded by path, since notebooks/utils.py shadows it when
# this module is imported from a notebook
_spec = importlib.util.spec_from_file_location(
    "scripts_utils", SCRIPTS_DIR / "utils.py"
)
_scripts_utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_scripts_utils)
EVENT_LABELS = _scripts_utils.EVENT_LABELS

# Number of observations into a segment from which the example chip is taken
CHIP_OFFSET = 5
# Months from which example chips are preferably taken
LEAF_ON_MONTHS = range(5, 10)
# Row and column of the interpreted pixel within the chip
SAMPLE_PIXEL = 16
# Segment labels which end at their label's end date rather than lasting until
# the next label starts
END_AT_LABEL_END = {110}

PALETTE = px.colors.qualitative.T10
NDMI_COLOR = "grey"
CHIP_MARKER_COLOR = "black"
PIXEL_MARKER_COLOR = "yellow"


class Sample(NamedTuple):
    sample_id: int
    dates: list
    labels: np.ndarray
    ndmi: np.ndarray
    clear: np.ndarray
    # Index of the first and last observation of each label segment
    starts: np.ndarray
    ends: np.ndarray


class Chip(NamedTuple):
    # Index of the observation in the sample's time series
    idx: int
    # RGB image scaled to 0-1, None if no valid chip was found
    img: np.ndarray | None


# --- Data ---


def get_rgb_array(sample_id, timestamp, data_path):
    """RGB chip scaled to 0-1, or None if it contains invalid (0 or 65535) values"""
    raw = tifffile.imread(f"{data_path}/{sample_id}/{timestamp}.tif")[:, :, [2, 1, 0]]
    if np.isin(raw, [0, 65535]).any():
        return None
    gain = 5
    # Gamma < 1 brightens dark areas (forest) more than bright ones (clearings)
    gamma = 0.8
    return np.clip(raw / 10000 * gain, 0, 1) ** gamma


def load_class_names():
    """Mapping of label to short class name, e.g. 211: 'Clear Cut (211)'"""
    with open(DATA_DIR / "classes.json", "r") as fp:
        class_mapping = json.load(fp)
    return {int(k): f"{v.split(' (')[0]} ({k})" for k, v in class_mapping.items()}


def load_samples(sample_ids):
    pixel_data = pl.read_parquet(DATA_DIR / "pixel_data.parquet")
    labels_df = pl.read_parquet(DATA_DIR / "labels.parquet")
    return [load_sample(pixel_data, labels_df, sample_id) for sample_id in sample_ids]


def load_sample(pixel_data, labels_df, sample_id):
    # Start date of the label each observation belongs to. Segments are split on
    # this rather than on label changes, so that consecutive labels of the same
    # class (e.g. sequential clear cuts) stay separate.
    label_starts = (
        labels_df.filter(sample_id=sample_id)
        .select(label_start=pl.col.start.dt.date(), label_end=pl.col.end.dt.date())
        .sort("label_start")
    )
    sample = (
        pixel_data.filter(pl.col.percent_clear_8x8 > 90, sample_id=sample_id)
        .sort("timestamps")
        .join_asof(label_starts, left_on="timestamps", right_on="label_start")
        .select(
            "timestamps",
            "percent_clear_32x32",
            # Observations before the first label belong to its segment
            pl.col.label_start.fill_null(strategy="backward"),
            pl.col.label_end.fill_null(strategy="backward"),
            label=pl.col.label.fill_null(110).cast(pl.Int32),
            NDMI=(pl.col.B08.cast(pl.Int32) - pl.col.B11) / (pl.col.B08 + pl.col.B11),
        )
        .sort("timestamps")
    )
    dates = sample["timestamps"].to_list()
    labels = sample["label"].to_numpy()

    new_segment = (
        sample.select(
            pl.col.label_start.ne_missing(pl.col.label_start.shift())
            | pl.col.label.ne_missing(pl.col.label.shift())
        )
        .to_series()
        .to_numpy()
    )
    new_segment[0] = True
    starts = np.where(new_segment)[0]
    ends = np.append(starts[1:] - 1, len(labels) - 1)

    # Cut off observations after the label's end date
    label_ends = sample["label_end"].to_list()
    for i, (start, end) in enumerate(zip(starts, ends)):
        if labels[start] in END_AT_LABEL_END and label_ends[start] is not None:
            while end > start and dates[end] > label_ends[start]:
                end -= 1
            ends[i] = end

    return Sample(
        sample_id=sample_id,
        dates=dates,
        labels=labels,
        ndmi=sample["NDMI"].to_numpy(),
        clear=sample["percent_clear_32x32"].to_numpy(),
        starts=starts,
        ends=ends,
    )


# --- Chip selection ---


def chip_preference_group(sample, idx):
    """0 for fully clear leaf-on chips, 1 for other fully clear chips, 2 otherwise"""
    fully_clear = sample.clear[idx] == 100
    leaf_on = np.array([sample.dates[i].month in LEAF_ON_MONTHS for i in idx])
    return np.where(fully_clear & leaf_on, 0, np.where(fully_clear, 1, 2))


def first_valid_chip(sample, candidates, tiff_path):
    """First candidate index without invalid pixel values, as a Chip"""
    for idx in candidates:
        img = get_rgb_array(
            sample.sample_id, f"{sample.dates[idx]:%Y-%m-%d}", tiff_path
        )
        if img is not None:
            return Chip(int(idx), img)
    return Chip(int(idx), None)


def segment_chips(sample, tiff_path):
    """One chip per label segment.

    Prefers fully clear chips from leaf-on months, then fully clear chips from
    any month, then the clearest chips. Within each group, chips closer to
    CHIP_OFFSET observations into the segment come first.
    """
    chips = []
    for start, end in zip(sample.starts, sample.ends):
        idx = np.arange(start, end + 1)
        target = min(start + CHIP_OFFSET, end)
        group = chip_preference_group(sample, idx)
        order = np.lexsort((np.abs(idx - target), -sample.clear[idx], group))
        chips.append(first_valid_chip(sample, idx[order], tiff_path))
    return chips


# --- Drawing ---


def make_color_map(samples):
    """Consistent colors for each label across all samples"""
    all_labels = np.unique(np.concatenate([s.labels for s in samples]))
    return {lbl: PALETTE[i % len(PALETTE)] for i, lbl in enumerate(all_labels)}


def chip_title(number, sample, chip):
    return f"<b>{number}</b>: {sample.labels[chip.idx]}<br>{sample.dates[chip.idx]:%Y-%m-%d}"


def add_timeseries(
    fig, sample, chips, color_map, class_names, shown_labels, row, col, show_legend
):
    """NDMI time series with label segments, events and numbered chip dates.

    shown_labels is the set of labels already in the legend; it is updated.
    show_legend controls the legend entries of the NDMI and chip markers.
    """
    dates, labels, ndmi = sample.dates, sample.labels, sample.ndmi
    y_min, y_max = np.nanmin(ndmi), np.nanmax(ndmi)
    for start, end in zip(sample.starts, sample.ends):
        lbl = labels[start]
        if lbl in EVENT_LABELS:
            x = [dates[start]] * 2
            y = [y_min, y_max]
            style = dict(
                mode="lines",
                line=dict(color=color_map[lbl], width=2, dash="dash"),
            )
        else:
            x0, x1 = dates[start], dates[end]
            x = [x0, x1, x1, x0, x0]
            y = [y_min, y_min, y_max, y_max, y_min]
            style = dict(
                mode="lines",
                fill="toself",
                fillcolor=color_map[lbl],
                opacity=0.2,
                line=dict(width=0),
            )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                name=class_names.get(lbl, str(lbl)),
                legendgroup=str(lbl),
                showlegend=lbl not in shown_labels,
                hoverinfo="skip",
                **style,
            ),
            row=row,
            col=col,
        )
        shown_labels.add(lbl)

    # NDMI points on top of the boxes and bars
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=ndmi,
            mode="markers",
            name="NDMI",
            legendgroup="NDMI",
            showlegend=show_legend,
            marker=dict(color=NDMI_COLOR, size=4),
        ),
        row=row,
        col=col,
    )

    # Observations the chips were taken from, numbered like the chip titles
    idx = [chip.idx for chip in chips]
    fig.add_trace(
        go.Scatter(
            x=[dates[i] for i in idx],
            y=ndmi[idx],
            mode="markers+text",
            text=[str(n) for n in range(1, len(chips) + 1)],
            textposition="top center",
            textfont=dict(size=9, color=CHIP_MARKER_COLOR),
            cliponaxis=False,
            name="Image chip",
            legendgroup="chip",
            showlegend=show_legend,
            marker=dict(
                symbol="circle-open",
                size=9,
                color=CHIP_MARKER_COLOR,
                line=dict(width=1.5),
            ),
        ),
        row=row,
        col=col,
    )


def add_chip(fig, chip, row, col):
    """Image chip with the interpreted pixel marked, axes hidden"""
    fig.update_xaxes(visible=False, row=row, col=col)
    fig.update_yaxes(visible=False, row=row, col=col)
    if chip is None or chip.img is None:
        return
    fig.add_trace(go.Image(z=(chip.img * 255).astype(np.uint8)), row=row, col=col)
    fig.add_shape(
        type="rect",
        x0=SAMPLE_PIXEL - 0.5,
        x1=SAMPLE_PIXEL + 0.5,
        y0=SAMPLE_PIXEL - 0.5,
        y1=SAMPLE_PIXEL + 0.5,
        line=dict(color=PIXEL_MARKER_COLOR, width=1.5),
        row=row,
        col=col,
    )


def legend_below(y):
    return dict(
        orientation="h",
        yanchor="top",
        y=y,
        xanchor="center",
        x=0.5,
        title_text="Labels",
    )


# --- Layouts ---


def multi_sample_figure(sample_ids, pick_chips=segment_chips):
    """One row per sample: NDMI time series on the left, image chips on the right"""
    class_names = load_class_names()
    samples = load_samples(sample_ids)
    # If the S2 sample data hasn't been downloaded before, this will take a while
    tiff_path = disfor.get("tiffs")
    color_map = make_color_map(samples)
    chips = [pick_chips(sample, tiff_path) for sample in samples]

    n_rows = len(samples)
    n_chips = max(len(row_chips) for row_chips in chips)

    # Subplot titles in grid order, empty for the time series and missing chips
    titles = []
    for sample, row_chips in zip(samples, chips):
        titles.append("")
        titles.extend(chip_title(n, sample, c) for n, c in enumerate(row_chips, 1))
        titles.extend([""] * (n_chips - len(row_chips)))

    fig = make_subplots(
        rows=n_rows,
        cols=1 + n_chips,
        column_widths=[0.45] + [0.55 / n_chips] * n_chips,
        horizontal_spacing=0.01,
        vertical_spacing=0.06,
        subplot_titles=titles,
    )

    shown_labels = set()
    date_min = min(s.dates[0] for s in samples)
    date_max = max(s.dates[-1] for s in samples)

    for row, (sample, row_chips) in enumerate(zip(samples, chips), start=1):
        add_timeseries(
            fig,
            sample,
            row_chips,
            color_map,
            class_names,
            shown_labels,
            row=row,
            col=1,
            show_legend=row == 1,
        )
        fig.update_xaxes(
            range=[date_min, date_max], showticklabels=row == n_rows, row=row, col=1
        )
        fig.update_yaxes(
            title_text=f"Sample {sample.sample_id}<br>NDMI", row=row, col=1
        )

        for col in range(2, 2 + n_chips):
            chip = row_chips[col - 2] if col - 2 < len(row_chips) else None
            add_chip(fig, chip, row=row, col=col)

    fig.update_layout(
        height=200 * n_rows + 80,
        width=1100,
        margin=dict(l=0, r=0, t=30, b=0),
        legend=legend_below(-0.04),
    )
    # Make subplot titles smaller
    fig.update_annotations(font_size=9)

    # Panel labels (a), (b), ... at the top left of each row
    for row in range(1, n_rows + 1):
        subplot = fig.get_subplot(row, 1)
        fig.add_annotation(
            text=f"<b>({chr(ord('a') + row - 1)})</b>",
            x=0,
            y=subplot.yaxis.domain[1],
            xref="paper",
            yref="paper",
            xanchor="left",
            yanchor="bottom",
            showarrow=False,
            font_size=14,
        )
    return fig


def single_sample_figure(sample_id, pick_chips=segment_chips):
    """One sample: image chips on top, NDMI time series below"""
    class_names = load_class_names()
    (sample,) = load_samples([sample_id])
    # If the S2 sample data hasn't been downloaded before, this will take a while
    tiff_path = disfor.get("tiffs")
    color_map = make_color_map([sample])
    chips = pick_chips(sample, tiff_path)
    n_chips = len(chips)

    fig = make_subplots(
        rows=2,
        cols=n_chips,
        specs=[
            [{"type": "xy"}] * n_chips,
            [{"colspan": n_chips}, *[None] * (n_chips - 1)],
        ],
        vertical_spacing=0.02,
        horizontal_spacing=0.01,
        row_heights=[0.3, 0.7],
        subplot_titles=[chip_title(n, sample, c) for n, c in enumerate(chips, 1)],
    )

    for col, chip in enumerate(chips, start=1):
        add_chip(fig, chip, row=1, col=col)

    add_timeseries(
        fig,
        sample,
        chips,
        color_map,
        class_names,
        set(),
        row=2,
        col=1,
        show_legend=True,
    )
    fig.update_yaxes(title_text="NDMI", row=2, col=1)

    fig.update_layout(
        height=500,
        width=650,
        margin=dict(l=0, r=0, t=40, b=0),
        legend=legend_below(-0.08),
    )
    # Make subplot titles smaller
    fig.update_annotations(font_size=10)
    return fig
