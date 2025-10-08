from __future__ import annotations

from typing import Any, Dict, Optional

try:
    # Lazy import to make toolkit usable without AutoGen installed
    from autogen import AssistantAgent, UserProxyAgent  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    AssistantAgent = object  # type: ignore[assignment]
    UserProxyAgent = object  # type: ignore[assignment]

from .data_engineer import DataEngineerAgent
from .ml_engineer import MLEngineerAgent
from .data_analyst import DataAnalystAgent
from .project_manager import ProjectManagerAgent


def build_autogen_team(llm_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build an AutoGen-style multi-agent team wired to toolkit agents.

    Returns dict with AutoGen agents and callable tools exposed as functions.
    """

    # Fallback minimal config
    llm_config = llm_config or {"model": "gpt-4o-mini", "temperature": 0}

    # Define AutoGen agents if library is available; otherwise return toolkit only.
    team: Dict[str, Any] = {}

    # Toolkit agents
    data_engineer = DataEngineerAgent()
    ml_engineer = MLEngineerAgent()
    data_analyst = DataAnalystAgent()
    project_manager = ProjectManagerAgent()

    team.update(
        {
            "data_engineer": data_engineer,
            "ml_engineer": ml_engineer,
            "data_analyst": data_analyst,
            "project_manager": project_manager,
        }
    )

    # If AutoGen is present, register simple wrapper tools
    if AssistantAgent is not object:  # type: ignore[comparison-overlap]
        pm_agent = AssistantAgent(name="pm", llm_config=llm_config)
        de_agent = AssistantAgent(name="de", llm_config=llm_config)
        ml_agent = AssistantAgent(name="ml", llm_config=llm_config)
        da_agent = AssistantAgent(name="da", llm_config=llm_config)
        user = UserProxyAgent(name="user")

        # Register tools via Python function bindings
        def run_pipeline(data_source: Any, target_column: str, model_configs: Optional[list[dict]] = None) -> str:
            result = project_manager.execute(data_source=data_source, target_column=target_column, model_configs=model_configs)
            if result.status.name == "COMPLETED":
                return project_manager.project_results["analysis"].data["report"]  # type: ignore[index]
            return f"Pipeline failed: {result.message}"

        def ingest_clean(data_source: Any, target_column: Optional[str] = None) -> Dict[str, Any]:
            return data_engineer.execute(data_source, target_column).data  # type: ignore[return-value]

        def train_models(processed: Dict[str, Any], model_configs: Optional[list[dict]] = None) -> Dict[str, Any]:
            return ml_engineer.execute(processed, model_configs).data  # type: ignore[return-value]

        def analyze(ml_output: Dict[str, Any], data_stats: Dict[str, Any]) -> str:
            tmp_ml = type("Tmp", (), {"data": ml_output})()
            tmp_de = type("Tmp", (), {"metadata": data_stats})()
            return data_analyst.execute(tmp_ml, tmp_de).data["report"]  # type: ignore[index]

        team.update(
            {
                "autogen": {
                    "pm_agent": pm_agent,
                    "de_agent": de_agent,
                    "ml_agent": ml_agent,
                    "da_agent": da_agent,
                    "user": user,
                    "tools": {
                        "run_pipeline": run_pipeline,
                        "ingest_clean": ingest_clean,
                        "train_models": train_models,
                        "analyze": analyze,
                    },
                }
            }
        )

    return team


