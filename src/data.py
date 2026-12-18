from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

DATA_DIR = Path("data")
FREQ_PATH = DATA_DIR / "freq.parquet"
SEV_PATH = DATA_DIR / "sev.parquet"


def load_raw(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Downloads freMTPL2freq and freMTPL2sev from OpenML (with local cache)."""
    if FREQ_PATH.exists() and SEV_PATH.exists() and not force:
        return pd.read_parquet(FREQ_PATH), pd.read_parquet(SEV_PATH)

    DATA_DIR.mkdir(exist_ok=True)
    freq = fetch_openml(data_id=41214, as_frame=True, parser="auto").frame
    sev = fetch_openml(data_id=41215, as_frame=True, parser="auto").frame

    freq["IDpol"] = freq["IDpol"].astype(int)
    sev["IDpol"] = sev["IDpol"].astype(int)

    freq.to_parquet(FREQ_PATH)
    sev.to_parquet(SEV_PATH)
    return freq, sev


if __name__ == "__main__":
    freq, sev = load_raw()
    print(freq.shape, sev.shape)
    print(freq.head())