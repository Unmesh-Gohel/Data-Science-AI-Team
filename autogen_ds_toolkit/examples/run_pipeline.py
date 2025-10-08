from __future__ import annotations

import numpy as np
import pandas as pd

from autogen_ds_toolkit import ProjectManagerAgent


def main() -> None:
    np.random.seed(42)
    n_samples = 1000

    X1 = np.random.randn(n_samples)
    X2 = np.random.randn(n_samples)
    X3 = np.random.randn(n_samples)
    y = 2 * X1 + 3 * X2 - 1.5 * X3 + np.random.randn(n_samples) * 0.5

    df = pd.DataFrame({
        "feature1": X1,
        "feature2": X2,
        "feature3": X3,
        "target": y,
    })

    pm = ProjectManagerAgent()
    result = pm.execute(
        data_source=df,
        target_column="target",
        model_configs=[
            {"hidden_dims": [64, 32], "lr": 0.001, "epochs": 50},
            {"hidden_dims": [128, 64], "lr": 0.0005, "epochs": 75},
        ],
    )

    if result.status.name == "COMPLETED":
        print(pm.project_results["analysis"].data["report"])  # type: ignore[index]
    else:
        print("Pipeline failed:", result.message)


if __name__ == "__main__":
    main()


