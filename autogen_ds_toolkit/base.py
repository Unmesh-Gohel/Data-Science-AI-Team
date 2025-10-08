from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List


class TaskStatus(Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class AgentOutput:
    """Standard output format for all agents."""

    agent_name: str
    status: TaskStatus
    data: Any
    metadata: Dict[str, Any]
    timestamp: str
    message: str


class BaseAgent:
    """Base class for all AI agents."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.history: List[AgentOutput] = []

    def log_output(self, status: TaskStatus, data: Any, metadata: Dict[str, Any], message: str) -> AgentOutput:
        """Log agent output to history and return the record."""

        output = AgentOutput(
            agent_name=self.name,
            status=status,
            data=data,
            metadata=metadata,
            timestamp=datetime.now().isoformat(),
            message=message,
        )
        self.history.append(output)
        return output

    def execute(self, *args: Any, **kwargs: Any) -> AgentOutput:
        """Execute agent task - to be overridden by subclasses."""

        raise NotImplementedError


