from __future__ import annotations

from typing import Any, Dict

from .base import AgentOutput, BaseAgent, TaskStatus


class DataAnalystAgent(BaseAgent):
    """Agent responsible for analyzing ML results and creating reports."""

    def __init__(self) -> None:
        super().__init__("Data Analyst")
        self.analysis: Dict[str, Any] = {}

    def analyze_results(self, ml_results: Dict[str, Any], data_stats: Dict[str, Any]) -> Dict[str, Any]:
        analysis: Dict[str, Any] = {
            "model_comparison": {},
            "best_model_details": {},
            "data_insights": {},
        }

        for model_name, results in ml_results["results"].items():
            analysis["model_comparison"][model_name] = {
                "r2_score": results["evaluation"]["r2_score"],
                "mse": results["evaluation"]["mse"],
                "mae": results["evaluation"]["mae"],
                "final_loss": results["training"]["final_loss"],
            }

        best_model = ml_results["best_model"]
        analysis["best_model_details"] = {
            "name": best_model,
            "metrics": ml_results["results"][best_model]["evaluation"],
            "config": ml_results["results"][best_model]["config"],
        }

        analysis["data_insights"] = {
            "total_samples": int(data_stats["cleaned_shape"][0]),
            "total_features": int(data_stats["cleaned_shape"][1]),
            "data_quality": "Good" if sum(data_stats["missing_values"].values()) == 0 else "Fair",
        }

        return analysis

    def generate_report(self, analysis: Dict[str, Any]) -> str:
        report_lines = []
        report_lines.append("=" * 60)
        report_lines.append("DATA SCIENCE PROJECT REPORT")
        report_lines.append("=" * 60)

        report_lines.append("\n1. DATA INSIGHTS")
        report_lines.append("-" * 60)
        insights = analysis["data_insights"]
        report_lines.append(f"Total Samples: {insights['total_samples']}")
        report_lines.append(f"Total Features: {insights['total_features']}")
        report_lines.append(f"Data Quality: {insights['data_quality']}")

        report_lines.append("\n2. MODEL COMPARISON")
        report_lines.append("-" * 60)
        for model_name, metrics in analysis["model_comparison"].items():
            report_lines.append(f"\n{model_name}:")
            report_lines.append(f"  R\u00b2 Score: {metrics['r2_score']:.4f}")
            report_lines.append(f"  MSE: {metrics['mse']:.4f}")
            report_lines.append(f"  MAE: {metrics['mae']:.4f}")

        report_lines.append("\n3. BEST MODEL")
        report_lines.append("-" * 60)
        best = analysis["best_model_details"]
        report_lines.append(f"Model: {best['name']}")
        report_lines.append(f"R\u00b2 Score: {best['metrics']['r2_score']:.4f}")
        report_lines.append(f"MSE: {best['metrics']['mse']:.4f}")
        report_lines.append(f"MAE: {best['metrics']['mae']:.4f}")
        report_lines.append("\nConfiguration:")
        report_lines.append(f"  Hidden Layers: {best['config']['hidden_dims']}")
        report_lines.append(f"  Learning Rate: {best['config']['lr']}")
        report_lines.append(f"  Epochs: {best['config']['epochs']}")

        report_lines.append("\n4. RECOMMENDATIONS")
        report_lines.append("-" * 60)
        r2 = float(best["metrics"]["r2_score"])  # ensure float for comparisons
        if r2 > 0.8:
            report_lines.append("\u2713 Excellent model performance")
        elif r2 > 0.6:
            report_lines.append("\u2022 Good model performance - consider hyperparameter tuning")
        else:
            report_lines.append("\u2022 Model needs improvement - try feature engineering")

        report_lines.append("\n" + "=" * 60)
        return "\n".join(report_lines)

    def execute(self, ml_output: AgentOutput, data_output: AgentOutput) -> AgentOutput:
        try:
            analysis = self.analyze_results(ml_output.data, data_output.metadata)
            report = self.generate_report(analysis)
            self.analysis = analysis

            return self.log_output(
                status=TaskStatus.COMPLETED,
                data={"analysis": analysis, "report": report},
                metadata={"num_models_analyzed": len(analysis["model_comparison"])},
                message="Analysis and reporting completed successfully",
            )
        except Exception as e:  # noqa: BLE001 - clear surfacing to caller
            return self.log_output(
                status=TaskStatus.FAILED,
                data=None,
                metadata={"error": str(e)},
                message=f"Analysis failed: {str(e)}",
            )


