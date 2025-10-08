from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from .base import AgentOutput, BaseAgent, TaskStatus


class DataEngineerAgent(BaseAgent):
    """Agent responsible for data ingestion, cleaning, and preparation."""

    def __init__(self) -> None:
        super().__init__("Data Engineer")
        self.processed_data: Optional[Dict[str, Any]] = None
        self.data_stats: Dict[str, Any] = {}

    def load_data(self, data_source: Any) -> pd.DataFrame:
        """Load data from various sources.

        Accepts: CSV path, pandas DataFrame, or numpy ndarray.
        """

        if isinstance(data_source, str):
            df = pd.read_csv(data_source)
        elif isinstance(data_source, pd.DataFrame):
            df = data_source.copy()
        elif isinstance(data_source, np.ndarray):
            df = pd.DataFrame(data_source)
        else:
            raise ValueError("Unsupported data source type")

        return df

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess data: deduplicate and impute missing values."""

        df = df.drop_duplicates()

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

        categorical_cols = df.select_dtypes(include=["object"]).columns
        if len(categorical_cols) > 0:
            mode_df = df[categorical_cols].mode()
            mode_values = mode_df.iloc[0] if len(mode_df) > 0 else None
            if mode_values is not None:
                df[categorical_cols] = df[categorical_cols].fillna(mode_values)
            else:
                df[categorical_cols] = df[categorical_cols].fillna("Unknown")

        return df

    def prepare_features(self, df: pd.DataFrame, target_column: Optional[str] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """One-hot encode categoricals and return tensors for features/target."""

        df_encoded = pd.get_dummies(df, drop_first=True)

        if target_column and target_column in df_encoded.columns:
            X = df_encoded.drop(columns=[target_column])
            y = df_encoded[target_column]
            X_tensor = torch.tensor(X.values, dtype=torch.float32)
            y_tensor = torch.tensor(y.values, dtype=torch.float32)
            return X_tensor, y_tensor

        X_tensor = torch.tensor(df_encoded.values, dtype=torch.float32)
        return X_tensor, None

    def execute(self, data_source: Any, target_column: Optional[str] = None) -> AgentOutput:
        """Execute data engineering pipeline: load -> clean -> stats -> features."""

        try:
            df = self.load_data(data_source)
            initial_shape = df.shape

            df_clean = self.clean_data(df)

            self.data_stats = {
                "initial_shape": initial_shape,
                "cleaned_shape": df_clean.shape,
                "columns": list(df_clean.columns),
                "dtypes": df_clean.dtypes.astype(str).to_dict(),
                "missing_values": df_clean.isnull().sum().to_dict(),
                "numeric_summary": df_clean.describe().to_dict(),
            }

            X, y = self.prepare_features(df_clean, target_column)

            feature_names: List[str] = [col for col in df_clean.columns if col != target_column]
            self.processed_data = {
                "X": X,
                "y": y,
                "dataframe": df_clean,
                "feature_names": feature_names,
            }

            return self.log_output(
                status=TaskStatus.COMPLETED,
                data=self.processed_data,
                metadata=self.data_stats,
                message=f"Data engineering completed. Shape: {df_clean.shape}",
            )

        except Exception as e:  # noqa: BLE001 - clear surfacing to caller
            return self.log_output(
                status=TaskStatus.FAILED,
                data=None,
                metadata={"error": str(e)},
                message=f"Data engineering failed: {str(e)}",
            )


