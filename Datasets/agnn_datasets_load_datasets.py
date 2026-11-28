import numpy as np
import pandas as pd


def load_agnn_dataset(name, base_dir="agnn_datasets", as_dataframe=False):
    """Load a benchmark dataset (two_spirals_32d, iris_4d, breast_cancer_30d, wine_13d, uci_digits_64d)."""
    npz_path = f"{base_dir}/{name}.npz"
    data = np.load(npz_path, allow_pickle=True)
    X, y = data["X"], data["y"]
    if as_dataframe:
        cols = list(data["feature_names"])
        df = pd.DataFrame(X, columns=cols)
        df["target"] = y
        return df
    return X, y
