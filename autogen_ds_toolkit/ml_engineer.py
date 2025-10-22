from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from .base import AgentOutput, BaseAgent, TaskStatus

logger = logging.getLogger(__name__)


class MLEngineerAgent(BaseAgent):
    """Agent responsible for selecting and building ML models."""

    def __init__(self, device: Optional[str] = None) -> None:
        """Initialize ML Engineer agent.

        Args:
            device: PyTorch device ('cuda', 'cpu', or None for auto-detect)
        """
        super().__init__("ML Engineer")
        self.models: Dict[str, nn.Module] = {}
        self.best_model: Optional[str] = None
        self.results: Dict[str, Any] = {}

        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        logger.info(f"ML Engineer using device: {self.device}")

    def create_neural_network(
        self,
        input_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        dropout: float = 0.2
    ) -> nn.Module:
        """Create a simple feed-forward neural network with ReLU and Dropout.

        Args:
            input_dim: Number of input features
            hidden_dims: List of hidden layer dimensions
            output_dim: Number of output neurons
            dropout: Dropout probability (default: 0.2)

        Returns:
            PyTorch neural network module
        """
        layers: List[nn.Module] = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        model = nn.Sequential(*layers)
        return model.to(self.device)

    def train_model(
        self,
        model: nn.Module,
        X_train: torch.Tensor,
        y_train: torch.Tensor,
        X_val: Optional[torch.Tensor] = None,
        y_val: Optional[torch.Tensor] = None,
        epochs: int = 100,
        lr: float = 0.001,
        early_stopping_patience: int = 10,
        min_delta: float = 1e-4
    ) -> Dict[str, Any]:
        """Train a PyTorch regression model with early stopping.

        Args:
            model: Neural network to train
            X_train: Training features
            y_train: Training targets
            X_val: Validation features (optional)
            y_val: Validation targets (optional)
            epochs: Maximum number of epochs
            lr: Learning rate
            early_stopping_patience: Epochs to wait for improvement before stopping
            min_delta: Minimum change to qualify as improvement

        Returns:
            Dictionary with training history and metadata
        """
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.MSELoss()

        # Move data to device
        X_train = X_train.to(self.device)
        y_train = y_train.to(self.device)
        if X_val is not None and y_val is not None:
            X_val = X_val.to(self.device)
            y_val = y_val.to(self.device)

        train_losses: List[float] = []
        val_losses: List[float] = []
        best_val_loss = float('inf')
        patience_counter = 0
        best_epoch = 0

        for epoch in range(epochs):
            # Training step
            model.train()
            optimizer.zero_grad()
            predictions = model(X_train).squeeze()
            loss = criterion(predictions, y_train)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

            # Validation step
            if X_val is not None and y_val is not None:
                model.eval()
                with torch.no_grad():
                    val_predictions = model(X_val).squeeze()
                    val_loss = criterion(val_predictions, y_val).item()
                    val_losses.append(val_loss)

                # Early stopping check
                if val_loss < best_val_loss - min_delta:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_epoch = epoch
                else:
                    patience_counter += 1

                if patience_counter >= early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch + 1}/{epochs}")
                    break

        result = {
            "final_loss": train_losses[-1],
            "loss_history": train_losses,
            "val_loss_history": val_losses,
            "epochs_trained": len(train_losses),
            "early_stopped": patience_counter >= early_stopping_patience,
            "best_epoch": best_epoch if val_losses else len(train_losses) - 1,
        }

        return result

    def evaluate_model(self, model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
        """Evaluate model performance using MSE, MAE, and R² score.

        Args:
            model: Trained neural network
            X: Features
            y: True targets

        Returns:
            Dictionary with evaluation metrics
        """
        model.eval()

        # Move data to device
        X = X.to(self.device)
        y = y.to(self.device)

        with torch.no_grad():
            predictions = model(X).squeeze()
            mse = nn.MSELoss()(predictions, y).item()
            mae = torch.mean(torch.abs(predictions - y)).item()
            ss_res = torch.sum((y - predictions) ** 2)
            ss_tot = torch.sum((y - torch.mean(y)) ** 2)
            r2 = 1 - (ss_res / ss_tot)

        return {"mse": mse, "mae": mae, "r2_score": float(r2.item())}

    def _validate_config(self, config: Dict[str, Any]) -> None:
        """Validate model configuration.

        Args:
            config: Model configuration dictionary

        Raises:
            ValueError: If configuration is invalid
        """
        required_keys = ["hidden_dims"]
        for key in required_keys:
            if key not in config:
                raise ValueError(f"Model config missing required key: {key}")

        if not isinstance(config["hidden_dims"], list) or len(config["hidden_dims"]) == 0:
            raise ValueError("hidden_dims must be a non-empty list")

        if any(dim <= 0 for dim in config["hidden_dims"]):
            raise ValueError("All hidden dimensions must be positive")

        if "lr" in config and config["lr"] <= 0:
            raise ValueError("Learning rate must be positive")

        if "epochs" in config and config["epochs"] <= 0:
            raise ValueError("Epochs must be positive")

    def execute(self, data: Dict[str, Any], model_configs: Optional[List[Dict[str, Any]]] = None) -> AgentOutput:
        """Execute ML model building, training, and evaluation across configs.

        Args:
            data: Dictionary with X_train, X_test, y_train, y_test tensors
            model_configs: List of model configurations

        Returns:
            AgentOutput with trained models and evaluation results
        """
        try:
            logger.info("Starting ML engineering pipeline")

            # Extract data
            X_train = data.get("X_train")
            X_test = data.get("X_test")
            y_train = data.get("y_train")
            y_test = data.get("y_test")

            # Validate data
            if y_train is None:
                return self.log_output(
                    status=TaskStatus.FAILED,
                    data=None,
                    metadata={},
                    message="No target variable provided for supervised learning",
                )

            if X_train is None or X_test is None:
                return self.log_output(
                    status=TaskStatus.FAILED,
                    data=None,
                    metadata={},
                    message="Missing training or test data",
                )

            # Default configurations
            if model_configs is None:
                model_configs = [
                    {"hidden_dims": [64, 32], "lr": 0.001, "epochs": 100, "dropout": 0.2},
                    {"hidden_dims": [128, 64, 32], "lr": 0.0005, "epochs": 150, "dropout": 0.3},
                    {"hidden_dims": [32, 16], "lr": 0.002, "epochs": 100, "dropout": 0.1},
                ]
                logger.info("Using default model configurations")

            # Validate all configs
            for idx, config in enumerate(model_configs):
                try:
                    self._validate_config(config)
                except ValueError as e:
                    logger.error(f"Invalid config at index {idx}: {e}")
                    raise

            input_dim = int(X_train.shape[1])
            output_dim = 1

            best_test_score = float("-inf")
            logger.info(f"Training {len(model_configs)} model configurations")

            for idx, config in enumerate(model_configs):
                model_name = f"model_{idx + 1}"
                logger.info(f"Training {model_name} with config: {config}")

                # Create model
                model = self.create_neural_network(
                    input_dim=input_dim,
                    hidden_dims=config["hidden_dims"],
                    output_dim=output_dim,
                    dropout=float(config.get("dropout", 0.2)),
                )

                # Train model with validation on test set
                training = self.train_model(
                    model,
                    X_train,
                    y_train,
                    X_val=X_test,
                    y_val=y_test,
                    epochs=int(config.get("epochs", 100)),
                    lr=float(config.get("lr", 0.001)),
                    early_stopping_patience=int(config.get("early_stopping_patience", 10)),
                )

                # Evaluate on test set
                test_eval = self.evaluate_model(model, X_test, y_test)
                # Also get train metrics
                train_eval = self.evaluate_model(model, X_train, y_train)

                self.models[model_name] = model
                self.results[model_name] = {
                    "config": config,
                    "training": training,
                    "evaluation": test_eval,
                    "train_metrics": train_eval,
                }

                logger.info(
                    f"{model_name} - Train R²: {train_eval['r2_score']:.4f}, "
                    f"Test R²: {test_eval['r2_score']:.4f}"
                )

                # Select best model based on test R²
                if test_eval["r2_score"] > best_test_score:
                    best_test_score = test_eval["r2_score"]
                    self.best_model = model_name

            logger.info(f"ML training completed. Best model: {self.best_model}")

            return self.log_output(
                status=TaskStatus.COMPLETED,
                data={"models": self.models, "results": self.results, "best_model": self.best_model},
                metadata={
                    "num_models": len(self.models),
                    "best_model": self.best_model,
                    "best_r2": best_test_score,
                    "device": str(self.device),
                },
                message=f"ML training completed. Best model: {self.best_model} with Test R²: {best_test_score:.4f}",
            )

        except ValueError as e:
            logger.error(f"Validation error: {str(e)}")
            return self.log_output(
                status=TaskStatus.FAILED,
                data=None,
                metadata={"error": str(e), "error_type": "ValidationError"},
                message=f"ML validation failed: {str(e)}",
            )
        except Exception as e:
            logger.exception("Unexpected error in ML engineering")
            return self.log_output(
                status=TaskStatus.FAILED,
                data=None,
                metadata={"error": str(e), "error_type": type(e).__name__},
                message=f"ML training failed: {str(e)}",
            )


