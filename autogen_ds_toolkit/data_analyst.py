from __future__ import annotations

import logging
from typing import Any, Dict

from .base import AgentOutput, BaseAgent, TaskStatus

logger = logging.getLogger(__name__)


class DataAnalystAgent(BaseAgent):
    """Agent responsible for analyzing ML results and creating reports."""

    def __init__(self) -> None:
        super().__init__("Data Analyst")
        self.analysis: Dict[str, Any] = {}

    def analyze_results(self, ml_results: Dict[str, Any], data_stats: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze ML results and data statistics.

        Args:
            ml_results: Dictionary with model results
            data_stats: Dictionary with data statistics

        Returns:
            Analysis dictionary with insights and comparisons
        """
        logger.info("Analyzing ML results and generating insights")

        analysis: Dict[str, Any] = {
            "model_comparison": {},
            "best_model_details": {},
            "data_insights": {},
        }

        # Analyze each model
        for model_name, results in ml_results["results"].items():
            test_metrics = results["evaluation"]
            train_metrics = results.get("train_metrics", {})
            training_info = results["training"]

            analysis["model_comparison"][model_name] = {
                # Test metrics
                "test_r2_score": test_metrics["r2_score"],
                "test_mse": test_metrics["mse"],
                "test_mae": test_metrics["mae"],
                # Train metrics
                "train_r2_score": train_metrics.get("r2_score", 0.0),
                "train_mse": train_metrics.get("mse", 0.0),
                "train_mae": train_metrics.get("mae", 0.0),
                # Training info
                "final_loss": training_info["final_loss"],
                "epochs_trained": training_info.get("epochs_trained", len(training_info.get("loss_history", []))),
                "early_stopped": training_info.get("early_stopped", False),
                # Overfitting check
                "overfitting": train_metrics.get("r2_score", 0) - test_metrics["r2_score"] if train_metrics else 0,
            }

        # Best model details
        best_model = ml_results["best_model"]
        best_results = ml_results["results"][best_model]

        analysis["best_model_details"] = {
            "name": best_model,
            "test_metrics": best_results["evaluation"],
            "train_metrics": best_results.get("train_metrics", {}),
            "config": best_results["config"],
            "training_info": best_results["training"],
        }

        # Data insights
        analysis["data_insights"] = {
            "total_samples": int(data_stats["cleaned_shape"][0]),
            "total_features": int(data_stats["cleaned_shape"][1]),
            "data_quality": "Good" if sum(data_stats["missing_values"].values()) == 0 else "Fair",
            "missing_values_total": sum(data_stats["missing_values"].values()),
        }

        logger.info(f"Analysis complete. Best model: {best_model}")
        return analysis

    def generate_report(self, analysis: Dict[str, Any]) -> str:
        """Generate comprehensive analysis report.

        Args:
            analysis: Analysis dictionary

        Returns:
            Formatted report string
        """
        report_lines = []
        report_lines.append("=" * 70)
        report_lines.append("DATA SCIENCE PROJECT REPORT")
        report_lines.append("=" * 70)

        # 1. Data Insights
        report_lines.append("\n1. DATA INSIGHTS")
        report_lines.append("-" * 70)
        insights = analysis["data_insights"]
        report_lines.append(f"Total Samples: {insights['total_samples']}")
        report_lines.append(f"Total Features: {insights['total_features']}")
        report_lines.append(f"Data Quality: {insights['data_quality']}")
        if insights.get('missing_values_total', 0) > 0:
            report_lines.append(f"Missing Values Imputed: {insights['missing_values_total']}")

        # 2. Model Comparison
        report_lines.append("\n2. MODEL COMPARISON (Test Set Performance)")
        report_lines.append("-" * 70)
        for model_name, metrics in analysis["model_comparison"].items():
            report_lines.append(f"\n{model_name}:")
            report_lines.append(f"  Test R2 Score:  {metrics['test_r2_score']:>8.4f}")
            report_lines.append(f"  Test MSE:       {metrics['test_mse']:>8.4f}")
            report_lines.append(f"  Test MAE:       {metrics['test_mae']:>8.4f}")
            if metrics.get('train_r2_score', 0) > 0:
                report_lines.append(f"  Train R2 Score: {metrics['train_r2_score']:>8.4f}")
            report_lines.append(f"  Epochs Trained: {metrics['epochs_trained']}")

            overfitting_gap = metrics.get('overfitting', 0)
            if overfitting_gap > 0.1:
                report_lines.append(f"  ! Overfitting detected (gap: {overfitting_gap:.4f})")
            elif metrics.get('early_stopped'):
                report_lines.append(f"  * Early stopping triggered")

        # 3. Best Model Details
        report_lines.append("\n3. BEST MODEL")
        report_lines.append("-" * 70)
        best = analysis["best_model_details"]
        report_lines.append(f"Model: {best['name']}")
        report_lines.append(f"\nTest Performance:")
        report_lines.append(f"  R2 Score: {best['test_metrics']['r2_score']:.4f}")
        report_lines.append(f"  MSE:      {best['test_metrics']['mse']:.4f}")
        report_lines.append(f"  MAE:      {best['test_metrics']['mae']:.4f}")

        if best.get('train_metrics') and best['train_metrics'].get('r2_score', 0) > 0:
            report_lines.append(f"\nTrain Performance:")
            report_lines.append(f"  R2 Score: {best['train_metrics']['r2_score']:.4f}")
            report_lines.append(f"  MSE:      {best['train_metrics']['mse']:.4f}")
            report_lines.append(f"  MAE:      {best['train_metrics']['mae']:.4f}")

        report_lines.append(f"\nConfiguration:")
        report_lines.append(f"  Hidden Layers: {best['config']['hidden_dims']}")
        report_lines.append(f"  Learning Rate: {best['config']['lr']}")
        report_lines.append(f"  Dropout:       {best['config'].get('dropout', 0.2)}")
        report_lines.append(f"  Epochs:        {best['training_info']['epochs_trained']}")

        # 4. Recommendations
        report_lines.append("\n4. RECOMMENDATIONS")
        report_lines.append("-" * 70)
        test_r2 = float(best["test_metrics"]["r2_score"])
        train_r2 = float(best.get("train_metrics", {}).get("r2_score", 0))
        overfitting = train_r2 - test_r2 if train_r2 > 0 else 0

        if test_r2 > 0.9:
            report_lines.append("+ Excellent model performance!")
        elif test_r2 > 0.7:
            report_lines.append("+ Good model performance")
        elif test_r2 > 0.5:
            report_lines.append("* Moderate performance - consider hyperparameter tuning")
        else:
            report_lines.append("* Model needs improvement - try feature engineering")

        if overfitting > 0.2:
            report_lines.append("! Significant overfitting detected - consider:")
            report_lines.append("  - Increasing dropout rate")
            report_lines.append("  - Adding more training data")
            report_lines.append("  - Simplifying model architecture")
        elif overfitting > 0.1:
            report_lines.append("* Mild overfitting - model may benefit from regularization")

        if insights.get('total_samples', 0) < 100:
            report_lines.append("! Small dataset - results may not generalize well")

        report_lines.append("\n" + "=" * 70)
        return "\n".join(report_lines)

    def execute(self, ml_output: AgentOutput, data_output: AgentOutput) -> AgentOutput:
        """Execute analysis and report generation.

        Args:
            ml_output: ML engineering results
            data_output: Data engineering results

        Returns:
            AgentOutput with analysis and report
        """
        try:
            logger.info("Starting data analysis")

            analysis = self.analyze_results(ml_output.data, data_output.metadata)
            report = self.generate_report(analysis)
            self.analysis = analysis

            logger.info("Analysis and reporting completed successfully")

            return self.log_output(
                status=TaskStatus.COMPLETED,
                data={"analysis": analysis, "report": report},
                metadata={"num_models_analyzed": len(analysis["model_comparison"])},
                message="Analysis and reporting completed successfully",
            )
        except KeyError as e:
            logger.error(f"Missing key in results: {str(e)}")
            return self.log_output(
                status=TaskStatus.FAILED,
                data=None,
                metadata={"error": str(e), "error_type": "KeyError"},
                message=f"Analysis failed - missing data: {str(e)}",
            )
        except Exception as e:
            logger.exception("Unexpected error in data analysis")
            return self.log_output(
                status=TaskStatus.FAILED,
                data=None,
                metadata={"error": str(e), "error_type": type(e).__name__},
                message=f"Analysis failed: {str(e)}",
            )


