"""The slice of the interview agent's interface that the retrieval adapter speaks.

In the team project these models live in a shared contracts package together with the planner,
question-agent and scoring models. Only the five retrieval types are restated here, so that this
repository runs on its own.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

CONTRACT_VERSION = "2.0"


class Competency(str, Enum):
    TECHNICAL_DEPTH = "technical_depth"
    OWNERSHIP = "ownership"
    DECISION_MAKING = "decision_making"
    DEBUGGING = "debugging"
    EVALUATION = "evaluation"
    ADAPTABILITY = "adaptability"


class RetrievalSource(str, Enum):
    CANDIDATE = "candidate"
    TECHNICAL = "technical"
    QUESTION = "question"
    JOB = "job"


class RetrievalRequest(BaseModel):
    contract_version: str = CONTRACT_VERSION
    request_id: str
    interview_id: str
    source: RetrievalSource
    intent: str
    competency: Competency | None = None
    difficulty: int = Field(ge=1, le=5)
    candidate_id: str | None = None
    project_id: str | None = None
    topic: str | None = None
    domain: str | None = None
    query: str
    top_k: int = Field(default=5, ge=1, le=20)


class RetrievedChunk(BaseModel):
    contract_version: str = CONTRACT_VERSION
    chunk_id: str
    source: RetrievalSource
    title: str | None = None
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    retrieval_score: float | None = None


class RetrievalResponse(BaseModel):
    contract_version: str = CONTRACT_VERSION
    request_id: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    latency_ms: int | None = Field(default=None, ge=0)
    partial: bool = False
