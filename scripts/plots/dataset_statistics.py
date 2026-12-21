"""Quantitative summary of the dataset: labels per sample, class counts by
confidence tier and, per campaign, how many labels go beyond the reference data.

Writes tables (CSV and Markdown) and figures (PDF and PNG) to
FIGURE_HOME / "dataset_statistics" and prints the tables.

Usage (from the repository root):
    python scripts/plots/dataset_statistics.py

Terms used in the tables:
    label         one row of labels.parquet
    event         a label in EVENT_LABELS (single date, e.g. clear cut, windthrow)
    segment       any other label, a period of a condition (e.g. undisturbed
                  forest, revegetation, bark beetle dieback)
    disturbance   a label of class 2xx (events plus biotic/drought segments)

Campaigns 1 and 3 sampled known disturbances from reference data. A label is
counted as "Reference agent" if it is the agent the reference data reports,
"Salvage after reference" if it is a salvage label (220-222) in those
campaigns, and "Additional disturbance" for any other disturbance the
interpreters found in the time series. Campaign 2 was sampled from the
Sentinel-2 time series alone, so its disturbances have no reference.
"""

import json

import geopandas as gpd
import pandas as pd
import polars as pl
from plotnine import (
    aes,
    coord_flip,
    element_blank,
    element_text,
    facet_grid,
    geom_col,
    geom_text,
    geom_tile,
    ggplot,
    labs,
    position_dodge,
    position_fill,
    scale_fill_gradient,
    scale_color_manual,
    scale_fill_manual,
    scale_x_discrete,
    scale_y_continuous,
    scale_y_discrete,
    theme,
    theme_minimal,
)

from plotting import DATA_DIR, EVENT_LABELS, FIGURE_HOME

OUT_DIR = FIGURE_HOME / "dataset_statistics"

# Campaign 1 is split by source, as its two sources report different agents
CAMPAIGNS = {
    (1, "EFFIS"): "1: EFFIS",
    (1, "Regional Forestry Departments"): "1: Forestry depts.",
    (2, "Sentinel 2 Time-series"): "2: S2 time series",
    (3, "FORWIND + Copernicus Emergency Service"): "3: FORWIND/CEMS",
}
CAMPAIGN_ORDER = list(CAMPAIGNS.values())
CONFIDENCE_ORDER = ["high", "medium", "low"]

# Disturbance agents reported by the reference data of each campaign
REFERENCE_AGENTS = {
    "1: EFFIS": {242},
    "1: Forestry depts.": {230, 231, 232, 240, 241, 243},
    "3: FORWIND/CEMS": {243},
}
SALVAGE_LABELS = {220, 221, 222}
CATEGORY_ORDER = [
    "Undisturbed forest",
    "Revegetation",
    "Reference agent",
    "Salvage after reference",
    "Additional disturbance",
    "Disturbance (no reference)",
]
# Categorical slots 1-6 of the reference palette (dataviz skill), fixed order
CATEGORY_COLORS = dict(
    zip(
        CATEGORY_ORDER,
        ["#257de0", "#00b894", "#f47230", "#f2a600", "#6a4ce2", "#ee7fac"],
    )
)
CONFIDENCE_COLORS = {"high": "#257de0", "medium": "#f47230"}

BASE_THEME = theme_minimal() + theme(
    panel_grid_major_y=element_blank(),
    panel_grid_minor=element_blank(),
    strip_text_y=element_text(angle=0),
)


def load():
    samples = pl.from_pandas(
        gpd.read_parquet(DATA_DIR / "samples.parquet").drop(columns="geometry")
    ).with_columns(
        campaign=pl.struct("dataset", "source").map_elements(
            lambda r: CAMPAIGNS[(r["dataset"], r["source"])], return_dtype=pl.String
        ),
    )
    samples = samples.with_columns(
        pl.col.campaign.cast(pl.Enum(CAMPAIGN_ORDER)),
        pl.col.confidence.cast(pl.Enum(CONFIDENCE_ORDER)),
    )

    labels = pl.read_parquet(DATA_DIR / "labels.parquet").join(
        samples.select("sample_id", "campaign", "confidence"), on="sample_id"
    )
    labels = labels.with_columns(
        is_event=pl.col.label.is_in(EVENT_LABELS),
        is_disturbance=(pl.col.label // 100) == 2,
        category=pl.struct("campaign", "label").map_elements(
            lambda r: label_category(r["campaign"], r["label"]),
            return_dtype=pl.String,
        ),
    ).with_columns(pl.col.category.cast(pl.Enum(CATEGORY_ORDER)))

    observations = (
        pl.scan_parquet(DATA_DIR / "pixel_data.parquet")
        .group_by("sample_id")
        .agg(n_obs=pl.len(), n_clear=pl.col.clear.sum())
        .collect()
    )

    with open(DATA_DIR / "classes.json") as fp:
        class_names = {int(k): v.split(" (")[0] for k, v in json.load(fp).items()}
    return samples, labels, observations, class_names


def label_category(campaign, label):
    if label == 110:
        return "Undisturbed forest"
    if label // 10 == 12:
        return "Revegetation"
    if campaign not in REFERENCE_AGENTS:
        return "Disturbance (no reference)"
    if label in REFERENCE_AGENTS[campaign]:
        return "Reference agent"
    if label in SALVAGE_LABELS:
        return "Salvage after reference"
    # Other disturbances and land use change (900)
    return "Additional disturbance"


def per_sample(samples, labels, observations):
    counts = labels.group_by("sample_id").agg(
        n_labels=pl.len(),
        n_segments=(~pl.col.is_event).sum(),
        n_events=pl.col.is_event.sum(),
        n_disturbances=pl.col.is_disturbance.sum(),
        n_disturbance_classes=pl.col.label.filter(pl.col.is_disturbance).n_unique(),
        n_additional=(pl.col.category == "Additional disturbance").sum(),
    )
    return (
        samples.select("sample_id", "campaign", "confidence")
        .join(counts, on="sample_id", how="left")
        .join(observations, on="sample_id", how="left")
    )


def summary_table(per_sample_df):
    """Mean (and SD) counts per sample, by campaign and confidence."""

    def agg(df, campaign, confidence):
        return df.select(
            pl.lit(campaign).alias("campaign"),
            pl.lit(confidence).alias("confidence"),
            pl.len().alias("samples"),
            pl.col.n_labels.sum().alias("labels"),
            *[
                pl.format(
                    "{} ± {}",
                    pl.col(c).mean().round(2),
                    pl.col(c).std().round(2),
                ).alias(name)
                for c, name in [
                    ("n_labels", "labels/sample"),
                    ("n_segments", "segments/sample"),
                    ("n_events", "events/sample"),
                    ("n_disturbances", "disturbances/sample"),
                ]
            ],
            (pl.col.n_disturbances >= 2)
            .mean()
            .mul(100)
            .round(1)
            .alias("% ≥2 disturbances"),
            pl.col.n_clear.mean().round(0).cast(pl.Int64).alias("clear obs/sample"),
        )

    rows = []
    for campaign in [*CAMPAIGN_ORDER, "All"]:
        sub = (
            per_sample_df
            if campaign == "All"
            else per_sample_df.filter(campaign=campaign)
        )
        for confidence in [*CONFIDENCE_ORDER, "All"]:
            part = sub if confidence == "All" else sub.filter(confidence=confidence)
            if part.height:
                rows.append(agg(part, campaign, confidence))
    return pl.concat(rows)


def class_table(labels, class_names):
    """Samples containing each class, by campaign and by confidence tier.

    Counts unique (sample, class) pairs, as in the class count figure (f05).
    """
    unique = labels.unique(["sample_id", "label"])
    by_campaign = unique.pivot(
        "campaign", index="label", values="sample_id", aggregate_function="len"
    )
    by_confidence = unique.pivot(
        "confidence", index="label", values="sample_id", aggregate_function="len"
    )
    instances = labels.group_by("label").agg(label_instances=pl.len())
    table = (
        by_campaign.join(by_confidence, on="label")
        .join(instances, on="label")
        .fill_null(0)
        .with_columns(
            samples=pl.sum_horizontal(CONFIDENCE_ORDER),
            class_name=pl.col.label.replace_strict(class_names),
        )
        .with_columns(
            (pl.col.high / pl.col.samples * 100).round(1).alias("% high"),
        )
        .sort("label")
    )
    return table.select(
        "label",
        "class_name",
        "samples",
        "label_instances",
        *CONFIDENCE_ORDER,
        "% high",
        *[c for c in CAMPAIGN_ORDER if c in table.columns],
    )


def reference_table(labels, per_sample_df):
    """Per campaign: share of labels in each category, and share of samples
    with labels beyond the reference agent."""
    label_shares = (
        labels.group_by("campaign", "category")
        .agg(n=pl.len())
        .with_columns(pct=(pl.col.n / pl.col.n.sum().over("campaign") * 100).round(1))
        .with_columns(value=pl.format("{} ({}%)", "n", "pct"))
        .pivot("category", index="campaign", values="value")
        .sort("campaign")
    )
    disturbance_shares = (
        labels.filter(pl.col.is_disturbance)
        .group_by("campaign")
        .agg(
            (pl.col.category == "Reference agent")
            .mean()
            .mul(100)
            .round(1)
            .alias("% of disturbance labels: reference"),
            (pl.col.category == "Salvage after reference")
            .mean()
            .mul(100)
            .round(1)
            .alias("% of disturbance labels: salvage"),
            (pl.col.category == "Additional disturbance")
            .mean()
            .mul(100)
            .round(1)
            .alias("% of disturbance labels: additional"),
        )
    )
    sample_shares = (
        labels.group_by("campaign", "sample_id")
        .agg(
            has_salvage=(pl.col.category == "Salvage after reference").any(),
            has_additional=(pl.col.category == "Additional disturbance").any(),
        )
        .group_by("campaign")
        .agg(
            pl.col.has_salvage.mean().mul(100).round(1).alias("% samples with salvage"),
            pl.col.has_additional.mean()
            .mul(100)
            .round(1)
            .alias("% samples with additional disturbance"),
        )
    )
    table = (
        label_shares.join(disturbance_shares, on="campaign")
        .join(sample_shares, on="campaign")
        .filter(pl.col.campaign.is_in(REFERENCE_AGENTS.keys()))
        .sort("campaign")
    )
    categories = [c for c in CATEGORY_ORDER if c != "Disturbance (no reference)"]
    rest = [c for c in table.columns if c not in CATEGORY_ORDER and c != "campaign"]
    return table.select("campaign", *categories, *rest)


def labels_per_sample_figure(per_sample_df):
    """Distribution of labels and disturbances per sample, by campaign and tier."""
    long = (
        per_sample_df.filter(pl.col.confidence != "low")
        .unpivot(
            ["n_labels", "n_disturbances"],
            index=["sample_id", "campaign", "confidence"],
            variable_name="metric",
            value_name="count",
        )
        .with_columns(
            pl.col.metric.replace_strict(
                {"n_labels": "All labels", "n_disturbances": "Disturbance labels"}
            )
        )
        .group_by("campaign", "confidence", "metric", "count")
        .agg(n=pl.len())
        .with_columns(
            share=pl.col.n / pl.col.n.sum().over("campaign", "confidence", "metric")
        )
        .with_columns(pl.col.confidence.cast(pl.String))
        .to_pandas()
    )
    return (
        ggplot(long, aes("factor(count)", "share", fill="confidence"))
        + geom_col(position=position_dodge(width=0.8), width=0.75)
        + facet_grid(rows="metric", cols="campaign")
        + scale_fill_manual(values=CONFIDENCE_COLORS)
        + scale_y_continuous(labels=lambda v: [f"{x:.0%}" for x in v])
        + labs(x="Labels per sample", y="Share of samples", fill="Confidence")
        + BASE_THEME
        + theme(figure_size=(10, 5), legend_position="top")
    )


def class_confidence_figure(labels, class_names):
    """Heatmap: samples containing each class, by campaign and confidence."""
    unique = labels.unique(["sample_id", "label"]).filter(pl.col.confidence != "low")
    counts = (
        pl.concat(
            [
                unique.group_by("label", "campaign", "confidence").agg(n=pl.len()),
                unique.group_by("label", "confidence")
                .agg(n=pl.len())
                .with_columns(campaign=pl.lit("All")),
            ],
            how="diagonal_relaxed",
        )
        .with_columns(
            class_str=pl.format(
                "{} ({})", pl.col.label.replace_strict(class_names), "label"
            ),
            confidence=pl.col.confidence.cast(pl.String),
            campaign=pl.col.campaign.cast(pl.String),
        )
        .sort("label")
        .to_pandas()
    )
    order = list(dict.fromkeys(counts["class_str"]))
    return (
        ggplot(counts, aes("confidence", "class_str", fill="n"))
        + geom_tile(color="white", size=0.5)
        + geom_text(
            aes(label="n", color="n > 300"),
            size=7,
            show_legend=False,
        )
        + scale_fill_gradient(low="#e6f0fb", high="#0b3d78", trans="log10")
        + scale_color_manual(values={True: "white", False: "#191919"})
        + scale_x_discrete(limits=["high", "medium"])
        + scale_y_discrete(limits=order[::-1])
        + facet_grid(cols="campaign")
        + labs(x="Confidence", y="Class name (class ID)", fill="Samples")
        + theme_minimal()
        + theme(
            figure_size=(10, 6.5),
            panel_grid=element_blank(),
            legend_position="none",
        )
    )


def reference_figure(labels):
    """Composition of labels by category, per campaign."""
    shares = (
        labels.group_by("campaign", "category")
        .agg(n=pl.len())
        .with_columns(
            share=pl.col.n / pl.col.n.sum().over("campaign"),
            campaign=pl.col.campaign.cast(pl.String),
            category=pl.col.category.cast(pl.String),
        )
        .with_columns(
            text=pl.when(pl.col.share >= 0.04)
            .then(pl.format("{}%", (pl.col.share * 100).round(0).cast(pl.Int64)))
            .otherwise(pl.lit(""))
        )
        .to_pandas()
    )
    shares["category"] = pd.Categorical(
        shares["category"], categories=CATEGORY_ORDER[::-1], ordered=True
    )
    return (
        ggplot(shares, aes("campaign", "share", fill="category"))
        + geom_col(position=position_fill(), width=0.7, color="white", size=0.5)
        + geom_text(
            aes(label="text"),
            position=position_fill(vjust=0.5),
            size=8,
            color="#191919",
        )
        + coord_flip()
        + scale_x_discrete(limits=CAMPAIGN_ORDER[::-1])
        + scale_fill_manual(values=CATEGORY_COLORS, breaks=CATEGORY_ORDER)
        + scale_y_continuous(labels=lambda v: [f"{x:.0%}" for x in v])
        + labs(x="Campaign", y="Share of labels", fill="")
        + BASE_THEME
        + theme(figure_size=(10, 3.5), legend_position="bottom")
    )


def write_table(table, name):
    table.write_csv(OUT_DIR / f"{name}.csv")
    with pl.Config(
        tbl_formatting="MARKDOWN",
        tbl_hide_column_data_types=True,
        tbl_hide_dataframe_shape=True,
        tbl_rows=-1,
        tbl_cols=-1,
        tbl_width_chars=1000,
        fmt_str_lengths=100,
    ):
        text = str(table)
    (OUT_DIR / f"{name}.md").write_text(text + "\n", encoding="utf-8")
    print(f"\n## {name}\n\n{text}")


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.save(OUT_DIR / f"{name}.{ext}", dpi=300, verbose=False)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    samples, labels, observations, class_names = load()
    per_sample_df = per_sample(samples, labels, observations)

    write_table(summary_table(per_sample_df), "summary_by_campaign_confidence")
    write_table(class_table(labels, class_names), "class_counts")
    write_table(reference_table(labels, per_sample_df), "reference_vs_additional")

    save(labels_per_sample_figure(per_sample_df), "labels_per_sample")
    save(class_confidence_figure(labels, class_names), "class_counts_confidence")
    save(reference_figure(labels), "reference_vs_additional")
    print(f"\nWritten to {OUT_DIR}")
