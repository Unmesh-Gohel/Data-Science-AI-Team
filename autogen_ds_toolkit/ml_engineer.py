from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from .base import AgentOutput, BaseAgent, TaskStatus


class MLEngineerAgent(BaseAgent):
    """Agent responsible for selecting and building ML models."""

    def __init__(self) -> None:
        super().__init__("ML Engineer")
        self.models: Dict[str, nn.Module] = {}
        self.best_model: Optional[str] = None
        self.results: Dict[str, Any] = {}

    def create_neural_network(self, input_dim: int, hidden_dims: List[int], output_dim: int) -> nn.Module:
        """Create a simple feed-forward neural network with ReLU and Dropout."""

        layers: List[nn.Module] = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        return nn.Sequential(*layers)

    def train_model(self, model: nn.Module, X: torch.Tensor, y: torch.Tensor, epochs: int = 100, lr: float = 0.001) -> Dict[str, Any]:
        """Train a PyTorch regression model using MSE loss and Adam optimizer."""

        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.MSELoss()
        losses: List[float] = []

        for epoch in range(epochs):
            optimizer.zero_grad()
            predictions = model(X).squeeze()
            loss = criterion(predictions, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        return {"final_loss": losses[-1], "loss_history": losses, "epochs": epochs}

    def evaluate_model(self, model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
        """Evaluate model performance using MSE, MAE, and R² score."""

        model.eval()
        with torch.no_grad():
            predictions = model(X).squeeze()
            mse = nn.MSELoss()(predictions, y).item()
            mae = torch.mean(torch.abs(predictions - y)).item()
            ss_res = torch.sum((y - predictions) ** 2)
            ss_tot = torch.sum((y - torch.mean(y)) ** 2)
            r2 = 1 - (ss_res / ss_tot)

        return {"mse": mse, "mae": mae, "r2_score": float(r2.item())}

    def execute(self, data: Dict[str, Any], model_configs: Optional[List[Dict[str, Any]]] = None) -> AgentOutput:
        """Execute ML model building, training, and evaluation across configs."""

        try:
            X = data["X"]
            y = data["y"]
            if y is None:
                return self.log_output(
                    status=TaskStatus.FAILED,
                    data=None,
                    metadata={},
                    message="No target variable provided for supervised learning",
                )

            if model_configs is None:
                model_configs = [
                    {"hidden_dims": [64, 32], "lr": 0.001, "epochs": 100},
                    {"hidden_dims": [128, 64, 32], "lr": 0.0005, "epochs": 150},
                    {"hidden_dims": [32, 16], "lr": 0.002, "epochs": 100},
                ]

            input_dim = int(X.shape[1])
            output_dim = 1

            best_score = float("-inf")
            for idx, config in enumerate(model_configs):
                model_name = f"model_{idx + 1}"
                model = self.create_neural_network(
                    input_dim=input_dim,
                    hidden_dims=config["hidden_dims"],
                    output_dim=output_dim,
                )

                training = self.train_model(
                    model,
                    X,
                    y,
                    epochs=int(config.get("epochs", 100)),
                    lr=float(config.get("lr", 0.001)),
                )
                evaluation = self.evaluate_model(model, X, y)

                self.models[model_name] = model
                self.results[model_name] = {"config": config, "training": training, "evaluation": evaluation}

                if evaluation["r2_score"] > best_score:
                    best_score = evaluation["r2_score"]
                    self.best_model = model_name

            return self.log_output(
                status=TaskStatus.COMPLETED,
                data={"models": self.models, "results": self.results, "best_model": self.best_model},
                metadata={"num_models": len(self.models), "best_model": self.best_model, "best_r2": best_score},
                message=f"ML training completed. Best model: {self.best_model} with R²: {best_score:.4f}",
            )

        except Exception as e:  # noqa: BLE001 - clear surfacing to caller
            return self.log_output(
                status=TaskStatus.FAILED,
                data=None,
                metadata={"error": str(e)},
                message=f"ML training failed: {str(e)}",
            )


