from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from uuid import UUID, uuid4

class AgentSchema(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    name: str
    age: int
    profession: str
    political_lean: float = Field(..., ge=-1.0, le=1.0)
    emotion_bias: Literal["anxious", "optimistic", "skeptical", "neutral", "contrarian"]
    culture: Literal["Tamil Nadu", "Maharashtra", "Delhi", "Bengal", "Punjab", "Telangana", "Kerala", "Gujarat"]
    influence_score: float = Field(..., ge=0.1, le=1.0)
    initial_stance: str

class InteractionSchema(BaseModel):
    round: int
    action: str
    content: str
    target_agent_id: Optional[str] = None
    timestamp: str

class ActionResponse(BaseModel):
    action: Literal["post", "repost", "reply", "ignore"]
    content: str = ""
    confidence: float
    reasoning: str
