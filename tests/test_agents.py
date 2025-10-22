"""
Unit tests for autogen_ds_toolkit agents.
Run with: pytest tests/
"""
import numpy as np
import pandas as pd
import pytest
import torch

from autogen_ds_toolkit import (
    DataEngineerAgent,
    MLEngineerAgent,
    DataAnalystAgent,
    ProjectManagerAgent,
    TaskStatus,
)


class TestDataEngineerAgent:
    """Tests for DataEngineerAgent."""

    def test_load_data_from_dataframe(self):
        """Test loading data from pandas DataFrame."""
        agent = DataEngineerAgent()
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        loaded_df = agent.load_data(df)
        assert loaded_df.equals(df)

    def test_load_data_from_numpy(self):
        """Test loading data from numpy array."""
        agent = DataEngineerAgent()
        arr = np.array([[1, 2], [3, 4]])
        loaded_df = agent.load_data(arr)
        assert isinstance(loaded_df, pd.DataFrame)
        assert loaded_df.shape == (2, 2)

    def test_load_data_invalid_source(self):
        """Test that invalid data source raises ValueError."""
        agent = DataEngineerAgent()
        with pytest.raises(ValueError, match="Unsupported data source type"):
            agent.load_data([1, 2, 3])

    def test_load_data_empty_raises_error(self):
        """Test that empty dataset raises ValueError."""
        agent = DataEngineerAgent()
        empty_df = pd.DataFrame()
        with pytest.raises(ValueError, match="Dataset is empty"):
            agent.load_data(empty_df)

    def test_clean_data_removes_duplicates(self):
        """Test that clean_data removes duplicate rows."""
        agent = DataEngineerAgent()
        df = pd.DataFrame({"a": [1, 1, 2], "b": [3, 3, 4]})
        cleaned = agent.clean_data(df)
        assert len(cleaned) == 2

    def test_clean_data_imputes_missing_values(self):
        """Test that clean_data imputes missing values."""
        agent = DataEngineerAgent()
        df = pd.DataFrame({"a": [1, 2, np.nan], "b": [4, np.nan, 6]})
        cleaned = agent.clean_data(df)
        assert cleaned.isnull().sum().sum() == 0

    def test_prepare_features_with_target(self):
        """Test feature preparation with target column."""
        agent = DataEngineerAgent()
        df = pd.DataFrame({"x1": [1, 2, 3, 4, 5] * 10, "x2": [2, 3, 4, 5, 6] * 10, "y": [1, 0, 1, 0, 1] * 10})
        result = agent.prepare_features(df, target_column="y")

        assert "X_train" in result
        assert "X_test" in result
        assert "y_train" in result
        assert "y_test" in result
        assert isinstance(result["X_train"], torch.Tensor)
        assert len(result["feature_names"]) == 2  # x1, x2

    def test_prepare_features_invalid_target(self):
        """Test that invalid target column raises ValueError."""
        agent = DataEngineerAgent()
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        with pytest.raises(ValueError, match="Target column 'invalid' not found"):
            agent.prepare_features(df, target_column="invalid")

    def test_execute_success(self):
        """Test successful execution of data engineering pipeline."""
        agent = DataEngineerAgent()
        df = pd.DataFrame({
            "feature1": np.random.randn(100),
            "feature2": np.random.randn(100),
            "target": np.random.randn(100),
        })

        result = agent.execute(df, target_column="target")
        assert result.status == TaskStatus.COMPLETED
        assert "X_train" in result.data
        assert "X_test" in result.data


class TestMLEngineerAgent:
    """Tests for MLEngineerAgent."""

    def test_create_neural_network(self):
        """Test neural network creation."""
        agent = MLEngineerAgent(device="cpu")
        model = agent.create_neural_network(
            input_dim=10, hidden_dims=[64, 32], output_dim=1
        )
        assert isinstance(model, torch.nn.Module)

    def test_validate_config_valid(self):
        """Test config validation with valid config."""
        agent = MLEngineerAgent(device="cpu")
        config = {"hidden_dims": [64, 32], "lr": 0.001, "epochs": 100}
        # Should not raise
        agent._validate_config(config)

    def test_validate_config_missing_key(self):
        """Test config validation with missing required key."""
        agent = MLEngineerAgent(device="cpu")
        config = {"lr": 0.001}  # Missing hidden_dims
        with pytest.raises(ValueError, match="missing required key"):
            agent._validate_config(config)

    def test_validate_config_invalid_hidden_dims(self):
        """Test config validation with invalid hidden_dims."""
        agent = MLEngineerAgent(device="cpu")
        config = {"hidden_dims": [64, -32]}  # Negative dimension
        with pytest.raises(ValueError, match="must be positive"):
            agent._validate_config(config)

    def test_train_model(self):
        """Test model training."""
        agent = MLEngineerAgent(device="cpu")
        model = agent.create_neural_network(10, [32], 1)

        X_train = torch.randn(100, 10)
        y_train = torch.randn(100)

        result = agent.train_model(model, X_train, y_train, epochs=10)
        assert "final_loss" in result
        assert "loss_history" in result
        assert len(result["loss_history"]) == 10

    def test_evaluate_model(self):
        """Test model evaluation."""
        agent = MLEngineerAgent(device="cpu")
        model = agent.create_neural_network(10, [32], 1)

        X = torch.randn(50, 10)
        y = torch.randn(50)

        metrics = agent.evaluate_model(model, X, y)
        assert "mse" in metrics
        assert "mae" in metrics
        assert "r2_score" in metrics

    def test_execute_success(self):
        """Test successful ML pipeline execution."""
        agent = MLEngineerAgent(device="cpu")

        data = {
            "X_train": torch.randn(80, 5),
            "X_test": torch.randn(20, 5),
            "y_train": torch.randn(80),
            "y_test": torch.randn(20),
        }

        configs = [{"hidden_dims": [32], "lr": 0.001, "epochs": 10}]
        result = agent.execute(data, model_configs=configs)

        assert result.status == TaskStatus.COMPLETED
        assert "models" in result.data
        assert "best_model" in result.data

    def test_execute_no_target(self):
        """Test that missing target returns failed status."""
        agent = MLEngineerAgent(device="cpu")

        data = {
            "X_train": torch.randn(80, 5),
            "X_test": torch.randn(20, 5),
            "y_train": None,
            "y_test": None,
        }

        result = agent.execute(data)
        assert result.status == TaskStatus.FAILED


class TestDataAnalystAgent:
    """Tests for DataAnalystAgent."""

    def test_generate_report(self):
        """Test report generation."""
        agent = DataAnalystAgent()

        analysis = {
            "data_insights": {
                "total_samples": 100,
                "total_features": 5,
                "data_quality": "Good",
                "missing_values_total": 0,
            },
            "model_comparison": {
                "model_1": {
                    "test_r2_score": 0.85,
                    "test_mse": 0.15,
                    "test_mae": 0.3,
                    "train_r2_score": 0.88,
                    "epochs_trained": 50,
                    "overfitting": 0.03,
                }
            },
            "best_model_details": {
                "name": "model_1",
                "test_metrics": {"r2_score": 0.85, "mse": 0.15, "mae": 0.3},
                "train_metrics": {"r2_score": 0.88, "mse": 0.12, "mae": 0.28},
                "config": {"hidden_dims": [64, 32], "lr": 0.001, "dropout": 0.2},
                "training_info": {"epochs_trained": 50},
            },
        }

        report = agent.generate_report(analysis)
        assert "DATA SCIENCE PROJECT REPORT" in report
        assert "model_1" in report
        assert "0.85" in report  # R2 score


class TestProjectManagerAgent:
    """Tests for ProjectManagerAgent."""

    def test_execute_full_pipeline(self):
        """Test full end-to-end pipeline execution."""
        pm = ProjectManagerAgent()

        # Create synthetic data
        np.random.seed(42)
        df = pd.DataFrame({
            "x1": np.random.randn(100),
            "x2": np.random.randn(100),
            "x3": np.random.randn(100),
            "target": np.random.randn(100),
        })

        # Run pipeline with minimal epochs for speed
        configs = [{"hidden_dims": [16], "lr": 0.01, "epochs": 5}]
        result = pm.execute(df, target_column="target", model_configs=configs)

        assert result.status == TaskStatus.COMPLETED
        assert "data_engineering" in result.data
        assert "ml_engineering" in result.data
        assert "analysis" in result.data

    def test_execute_invalid_target(self):
        """Test pipeline with invalid target column."""
        pm = ProjectManagerAgent()

        df = pd.DataFrame({
            "x1": [1, 2, 3],
            "x2": [4, 5, 6],
        })

        result = pm.execute(df, target_column="invalid")
        assert result.status == TaskStatus.FAILED
