"""
End-to-end data pipeline.

Usage:
    python -m pipeline.pipeline                    # real listings (default)
    python -m pipeline.pipeline --source synthetic # synthetic test data

Real:      data/raw/metro_housing/*.csv → data/processed/listings_processed.csv
Synthetic: data/raw/synthetic_listings.csv → data/processed/synthetic_processed.csv
"""

import logging
import sys
from pathlib import Path

import pandas as pd

from pipeline.cleaner import clean_dataframe
from pipeline.imputer import impute_missing
from pipeline.feature_engineer import engineer_features

logger = logging.getLogger(__name__)


def run_real_pipeline(
    output_path: str | Path = "data/processed/listings_processed.csv",
) -> pd.DataFrame:
    """Real listings: load → clean → features → save. Needs the geocode cache."""
    from scrapers.metro_housing import load_metro_housing
    from pipeline.real_pipeline import clean_real, add_features, EXCLUDED_CITIES
    from pipeline.geocode import load_cache, CACHE_PATH

    df = load_metro_housing()
    logger.info("Loaded %d real listings (after exact-duplicate removal).", len(df))
    df = df[~df["city"].isin(EXCLUDED_CITIES)].reset_index(drop=True)
    logger.info("Excluded %s (unreliable source data): %d listings remain.",
                ", ".join(sorted(EXCLUDED_CITIES)), len(df))
    df = clean_real(df)
    coords = load_cache()
    if coords.empty:
        logger.warning("No geocode cache at %s — run `python -m pipeline.geocode` first. "
                       "Using city-centre coordinates for every listing.", CACHE_PATH)
    df = add_features(df, coords)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\n✅ Real-data pipeline complete: {len(df)} rows, {len(df.columns)} cols → {output_path}")
    print(f"   Geocoded listings: {df['geo_known'].mean():.0%}")
    return df


def run_pipeline(
    input_path: str | Path = "data/raw/synthetic_listings.csv",
    output_path: str | Path = "data/processed/synthetic_processed.csv",
) -> pd.DataFrame:
    """
    Run the synthetic-data pipeline and save the result.

    Parameters
    ----------
    input_path : path to raw CSV
    output_path : path where processed CSV will be written

    Returns
    -------
    pd.DataFrame — the processed DataFrame.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- Load ------------------------------------------------------------ #
    logger.info("Loading raw data from %s …", input_path)
    df = pd.read_csv(input_path)
    logger.info("  Loaded %d rows, %d columns.", len(df), len(df.columns))

    # ---- Clean ----------------------------------------------------------- #
    logger.info("Step 1/3: Cleaning …")
    df = clean_dataframe(df)
    logger.info("  After cleaning: %d rows, %d columns.", len(df), len(df.columns))

    # ---- Impute ---------------------------------------------------------- #
    logger.info("Step 2/3: Imputing missing values …")
    df = impute_missing(df)
    logger.info("  After imputation: %d rows, %d columns.", len(df), len(df.columns))

    # ---- Feature Engineering --------------------------------------------- #
    logger.info("Step 3/3: Engineering features …")
    df = engineer_features(df)
    logger.info("  After feature engineering: %d rows, %d columns.", len(df), len(df.columns))

    # Stable row key (listing URLs aren't unique) used to match listings
    # with their cross-fitted predictions in models/artifacts/crossfit.pkl.
    df.insert(0, "listing_id", range(len(df)))
    df["locality_key"] = df["city"] + "|" + df["locality"]

    # ---- Save ------------------------------------------------------------ #
    df.to_csv(output_path, index=False)
    logger.info("✅ Pipeline complete — saved to %s", output_path)
    print(f"\n✅ Pipeline complete!")
    print(f"   Rows : {len(df)}")
    print(f"   Cols : {len(df.columns)}")
    print(f"   File : {output_path}")
    print(f"   Columns: {list(df.columns)}")

    return df


# --------------------------------------------------------------------- #
# CLI entry-point
# --------------------------------------------------------------------- #
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(name)-28s  %(levelname)-8s  %(message)s",
    )
    if "--source" in sys.argv and sys.argv[sys.argv.index("--source") + 1] == "synthetic":
        run_pipeline()
    else:
        run_real_pipeline()
