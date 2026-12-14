from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, JSON, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import os

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./xai_pricing.db")

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {}
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class PricingEvent(Base):
    __tablename__ = "pricing_events"
    id = Column(Integer, primary_key=True, index=True)
    product_id = Column(String, index=True)
    product_name = Column(String)
    timestamp = Column(DateTime, default=datetime.utcnow)
    original_price = Column(Float)
    recommended_price = Column(Float)
    action_taken = Column(Integer)
    action_label = Column(String)
    reward = Column(Float)
    revenue = Column(Float)
    profit = Column(Float)
    conversion_rate = Column(Float)
    confidence_score = Column(Float)
    algorithm_used = Column(String)
    explanation = Column(String)
    shap_values = Column(JSON)
    market_features = Column(JSON)


class BanditState(Base):
    __tablename__ = "bandit_states"
    id = Column(Integer, primary_key=True, index=True)
    algorithm = Column(String)
    product_id = Column(String)
    step = Column(Integer)
    cumulative_reward = Column(Float)
    exploration_rate = Column(Float)
    exploitation_rate = Column(Float)
    alpha_values = Column(JSON)
    beta_values = Column(JSON)
    action_counts = Column(JSON)
    action_rewards = Column(JSON)
    timestamp = Column(DateTime, default=datetime.utcnow)


class ProductMetrics(Base):
    __tablename__ = "product_metrics"
    id = Column(Integer, primary_key=True, index=True)
    product_id = Column(String, unique=True, index=True)
    product_name = Column(String)
    category = Column(String)
    base_price = Column(Float)
    current_price = Column(Float)
    cost_price = Column(Float)
    total_revenue = Column(Float, default=0)
    total_profit = Column(Float, default=0)
    total_conversions = Column(Integer, default=0)
    total_steps = Column(Integer, default=0)
    avg_reward = Column(Float, default=0)
    best_action = Column(Integer, default=3)
    updated_at = Column(DateTime, default=datetime.utcnow)


class SimulationRun(Base):
    __tablename__ = "simulation_runs"
    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(String, unique=True, index=True)
    algorithm = Column(String)
    total_steps = Column(Integer)
    total_revenue = Column(Float)
    total_profit = Column(Float)
    avg_reward = Column(Float)
    final_exploration_rate = Column(Float)
    regret = Column(Float)
    config = Column(JSON)
    results = Column(JSON)
    started_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime)
    is_active = Column(Boolean, default=True)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    Base.metadata.create_all(bind=engine)
