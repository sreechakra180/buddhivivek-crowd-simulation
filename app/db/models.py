from sqlalchemy import Column, String, Integer, Float, DateTime, ForeignKey, JSON, Text
from sqlalchemy.orm import relationship, declarative_base
from sqlalchemy.dialects.postgresql import UUID
import uuid
from datetime import datetime

Base = declarative_base()

class Agent(Base):
    __tablename__ = "agents"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    simulation_id = Column(UUID(as_uuid=True), ForeignKey("simulations.id"))
    name = Column(String, nullable=False)
    age = Column(Integer)
    profession = Column(String)
    political_lean = Column(Float)  # -1.0 to 1.0
    emotion_bias = Column(String)   # anxious | optimistic | skeptical | neutral
    culture = Column(String)        # country/region code
    influence_score = Column(Float, default=0.0)
    last_action = Column(String)
    
    simulation = relationship("Simulation", back_populates="agents")

class Simulation(Base):
    __tablename__ = "simulations"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    input_document = Column(Text)
    domain = Column(String)  # finance | politics | sports | general
    agent_count = Column(Integer)
    status = Column(String, default="running")  # running | complete | failed
    rounds = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    agents = relationship("Agent", back_populates="simulation")
    prediction = relationship("Prediction", back_populates="simulation", uselist=False)

class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    simulation_id = Column(UUID(as_uuid=True), ForeignKey("simulations.id"), unique=True)
    summary = Column(Text)
    confidence = Column(Float)
    key_narratives = Column(JSON)  # list of strings
    dissenting_views = Column(JSON) # list of strings
    predicted_outcome = Column(Text)
    actual_outcome = Column(Text)
    accuracy_score = Column(Float)
    resolve_at = Column(DateTime)
    
    simulation = relationship("Simulation", back_populates="prediction")
