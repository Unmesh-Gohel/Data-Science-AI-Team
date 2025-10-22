from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .base import AgentOutput, BaseAgent, TaskStatus

logger = logging.getLogger(__name__)


class DataEngineerAgent(BaseAgent):
    """Agent responsible for data ingestion, cleaning, and preparation."""

    def __init__(self) -> None:
        super().__init__("Data Engineer")
        self.processed_data: Optional[Dict[str, Any]] = None
        self.data_stats: Dict[str, Any] = {}
        self.scaler: Optional[StandardScaler] = None

    def load_data(self, data_source: Any) -> pd.DataFrame:
        """Load data from various sources.

        Accepts: CSV path, pandas DataFrame, or numpy ndarray.

        Args:
            data_source: Data source (file path, DataFrame, or ndarray)

        Returns:
            Loaded DataFrame

        Raises:
            ValueError: If data source type is unsupported
            FileNotFoundError: If CSV file path doesn't exist
        """
        if isinstance(data_source, str):
            try:
                df = pd.read_csv(data_source)
                logger.info(f"Loaded data from CSV: {data_source}")
            except FileNotFoundError:
                logger.error(f"CSV file not found: {data_source}")
                raise
        elif isinstance(data_source, pd.DataFrame):
            df = data_source.copy()
            logger.info("Loaded data from pandas DataFrame")
        elif isinstance(data_source, np.ndarray):
            df = pd.DataFrame(data_source)
            logger.info("Loaded data from numpy ndarray")
        else:
            error_msg = f"Unsupported data source type: {type(data_source)}"
            logger.error(error_msg)
            raise ValueError(error_msg)

        # Validate minimum data requirements
        if df.empty:
            raise ValueError("Dataset is empty")
        if len(df) < 10:
            logger.warning(f"Dataset has only {len(df)} rows - results may be unreliable")

        return df

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess data: deduplicate and impute missing values.

        Args:
            df: Input DataFrame

        Returns:
            Cleaned DataFrame
        """
        initial_rows = len(df)
        df = df.drop_duplicates()
        duplicates_removed = initial_rows - len(df)
        if duplicates_removed > 0:
            logger.info(f"Removed {duplicates_removed} duplicate rows")

        # Handle numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            missing_numeric = df[numeric_cols].isnull().sum().sum()
            if missing_numeric > 0:
                df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
                logger.info(f"Imputed {missing_numeric} missing numeric values with mean")

        # Handle categorical columns
        categorical_cols = df.select_dtypes(include=["object"]).columns
        if len(categorical_cols) > 0:
            missing_categorical = df[categorical_cols].isnull().sum().sum()
            if missing_categorical > 0:
                mode_df = df[categorical_cols].mode()
                mode_values = mode_df.iloc[0] if len(mode_df) > 0 else None
                if mode_values is not None:
                    df[categorical_cols] = df[categorical_cols].fillna(mode_values)
                else:
                    df[categorical_cols] = df[categorical_cols].fillna("Unknown")
                logger.info(f"Imputed {missing_categorical} missing categorical values with mode/Unknown")

        return df

    def prepare_features(
        self,
        df: pd.DataFrame,
        target_column: Optional[str] = None,
        scale_features: bool = True,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Dict[str, Any]:
        """One-hot encode categoricals, scale features, split data, and return tensors.

        Args:
            df: Input DataFrame
            target_column: Name of target column
            scale_features: Whether to scale features using StandardScaler
            test_size: Proportion of data for testing
            random_state: Random seed for reproducibility

        Returns:
            Dictionary containing train/test tensors, feature names, and scaler

        Raises:
            ValueError: If target column doesn't exist or data has issues
        """
        # Validate target column
        if target_column and target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataframe. Available columns: {list(df.columns)}")

        # Separate features and target before encoding
        if target_column:
            X_df = df.drop(columns=[target_column])
            y = df[target_column]
        else:
            X_df = df.copy()
            y = None

        # One-hot encode categorical features
        X_encoded = pd.get_dummies(X_df, drop_first=True)
        feature_names = list(X_encoded.columns)
        logger.info(f"Features after encoding: {len(feature_names)} features")

        # Validate we have features
        if len(feature_names) == 0:
            raise ValueError("No features available after encoding")

        # Convert to numpy
        X_array = X_encoded.values.astype(np.float32)
        y_array = y.values.astype(np.float32) if y is not None else None

        # Train/test split
        if y_array is not None and len(X_array) >= 20:  # Only split if we have enough data
            X_train, X_test, y_train, y_test = train_test_split(
                X_array, y_array, test_size=test_size, random_state=random_state
            )
            logger.info(f"Split data: {len(X_train)} train, {len(X_test)} test samples")
        else:
            X_train, X_test = X_array, X_array
            y_train = y_array
            y_test = y_array if y_array is not None else None
            logger.warning("Dataset too small for train/test split - using full dataset for both")

        # Feature scaling
        if scale_features:
            self.scaler = StandardScaler()
            X_train = self.scaler.fit_transform(X_train)
            X_test = self.scaler.transform(X_test)
            logger.info("Applied StandardScaler to features")

        # Convert to PyTorch tensors
        result = {
            "X_train": torch.tensor(X_train, dtype=torch.float32),
            "X_test": torch.tensor(X_test, dtype=torch.float32),
            "y_train": torch.tensor(y_train, dtype=torch.float32) if y_train is not None else None,
            "y_test": torch.tensor(y_test, dtype=torch.float32) if y_test is not None else None,
            "feature_names": feature_names,
            "scaler": self.scaler,
        }

        return result

    def execute(
        self,
        data_source: Any,
        target_column: Optional[str] = None,
        scale_features: bool = True,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> AgentOutput:
        """Execute data engineering pipeline: load -> clean -> stats -> features.

        Args:
            data_source: Data source (file path, DataFrame, or ndarray)
            target_column: Name of target column for supervised learning
            scale_features: Whether to apply feature scaling
            test_size: Proportion of data for testing
            random_state: Random seed for reproducibility

        Returns:
            AgentOutput with processed data and statistics
        """
        try:
            logger.info("Starting data engineering pipeline")

            # Load data
            df = self.load_data(data_source)
            initial_shape = df.shape

            # Clean data
            df_clean = self.clean_data(df)

            # Gather statistics
            self.data_stats = {
                "initial_shape": initial_shape,
                "cleaned_shape": df_clean.shape,
                "columns": list(df_clean.columns),
                "dtypes": df_clean.dtypes.astype(str).to_dict(),
                "missing_values": df_clean.isnull().sum().to_dict(),
                "numeric_summary": df_clean.describe().to_dict(),
            }

            # Prepare features (with train/test split)
            prepared_data = self.prepare_features(
                df_clean,
                target_column,
                scale_features=scale_features,
                test_size=test_size,
                random_state=random_state
            )

            # Combine data
            self.processed_data = {
                **prepared_data,
                "dataframe": df_clean,
            }

            logger.info(f"Data engineering completed successfully. Train shape: {prepared_data['X_train'].shape}")

            return self.log_output(
                status=TaskStatus.COMPLETED,
                data=self.processed_data,
                metadata=self.data_stats,
                message=f"Data engineering completed. Train: {prepared_data['X_train'].shape}, Test: {prepared_data['X_test'].shape}",
            )

        except ValueError as e:
            # Validation errors
            logger.error(f"Validation error: {str(e)}")
            return self.log_output(
                status=TaskStatus.FAILED,
                data=None,
                metadata={"error": str(e), "error_type": "ValidationError"},
                message=f"Data validation failed: {str(e)}",
            )
        except Exception as e:
            # Unexpected errors
            logger.exception("Unexpected error in data engineering")
            return self.log_output(
                status=TaskStatus.FAILED,
                data=None,
                metadata={"error": str(e), "error_type": type(e).__name__},
                message=f"Data engineering failed: {str(e)}",
            )


