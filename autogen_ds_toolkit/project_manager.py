from __future__ import annotations

from typing import Any, Dict, Optional

from .base import AgentOutput, BaseAgent, TaskStatus
from .data_analyst import DataAnalystAgent
from .data_engineer import DataEngineerAgent
from .ml_engineer import MLEngineerAgent


class ProjectManagerAgent(BaseAgent):
    """Agent that orchestrates the end-to-end data science workflow."""

    def __init__(self) -> None:
        super().__init__("Project Manager")
        self.data_engineer = DataEngineerAgent()
        self.ml_engineer = MLEngineerAgent()
        self.data_analyst = DataAnalystAgent()
        self.project_results: Dict[str, AgentOutput] = {}

    def execute(self, data_source: Any, target_column: str, model_configs: Optional[list[dict]] = None) -> AgentOutput:
        try:
            # Step 1: Data Engineering
            data_output = self.data_engineer.execute(data_source, target_column)
            if data_output.status != TaskStatus.COMPLETED:
                return self.log_output(
                    status=TaskStatus.FAILED,
                    data=None,
                    metadata={"failed_at": "data_engineering"},
                    message="Project failed at data engineering stage",
                )

            # Step 2: ML Engineering
            ml_output = self.ml_engineer.execute(data_output.data, model_configs)
            if ml_output.status != TaskStatus.COMPLETED:
                return self.log_output(
                    status=TaskStatus.FAILED,
                    data=None,
                    metadata={"failed_at": "ml_engineering"},
                    message="Project failed at ML engineering stage",
                )

            # Step 3: Data Analysis
            analyst_output = self.data_analyst.execute(ml_output, data_output)
            if analyst_output.status != TaskStatus.COMPLETED:
                return self.log_output(
                    status=TaskStatus.FAILED,
                    data=None,
                    metadata={"failed_at": "analysis"},
                    message="Project failed at analysis stage",
                )

            self.project_results = {
                "data_engineering": data_output,
                "ml_engineering": ml_output,
                "analysis": analyst_output,
            }

            return self.log_output(
                status=TaskStatus.COMPLETED,
                data=self.project_results,
                metadata={
                    "stages_completed": 3,
                    "best_model": ml_output.metadata.get("best_model"),
                    "best_r2": ml_output.metadata.get("best_r2"),
                },
                message="Data science project completed successfully",
            )
        except Exception as e:  # noqa: BLE001 - clear surfacing to caller
            return self.log_output(
                status=TaskStatus.FAILED,
                data=None,
                metadata={"error": str(e)},
                message=f"Project management failed: {str(e)}",
            )


