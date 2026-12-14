from fastapi import FastAPI, HTTPException, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel
from typing import Optional, Dict, List
import os, sys, uvicorn, json, numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from database.db import init_db
from services.pricing_service import get_pricing_service
from utils.serializer import to_python

# Custom JSON encoder for numpy types
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super().default(obj)

app = FastAPI(
    title="XAI Dynamic Pricing Intelligence Platform",
    description="Explainable AI-based Adaptive Pricing Optimization using Multi-Armed Bandit Learning",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def safe_response(data):
    """Ensure all data is JSON-serializable (no numpy types)."""
    return JSONResponse(content=json.loads(json.dumps(to_python(data), cls=NumpyEncoder)))


# ─── Pydantic Models ─────────────────────────────────────────────────────────

class SimulationRequest(BaseModel):
    n_steps: int = 50
    product_id: str = "P001"
    algorithm: str = "thompson_sampling"

class RewardWeightRequest(BaseModel):
    revenue: float = 0.35
    profit: float = 0.35
    conversion: float = 0.20
    churn_penalty: float = 0.05
    overpricing_penalty: float = 0.05

class StepRequest(BaseModel):
    product_id: str = "P001"
    algorithm: str = "thompson_sampling"


# ─── Startup ─────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup_event():
    init_db()
    svc = get_pricing_service()
    # Warm up with 20 steps so charts have initial data
    for _ in range(20):
        svc.run_step("P001", "thompson_sampling")
    print(f"[XAI Platform v2] Ready. Products: {len(svc.environments)}, Steps: {svc.current_step}")


# ─── Health ──────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"message": "XAI Dynamic Pricing Intelligence Platform", "status": "running", "version": "2.0.0"}

@app.get("/health")
def health():
    svc = get_pricing_service()
    return safe_response({
        "status": "healthy",
        "initialized": svc.is_initialized,
        "total_steps": svc.current_step,
        "total_revenue": round(svc.total_revenue, 2),
        "products": list(svc.environments.keys()),
    })


# ─── Simulation ──────────────────────────────────────────────────────────────

@app.post("/api/simulation/step")
def run_single_step(req: StepRequest):
    svc = get_pricing_service()
    result = svc.run_step(req.product_id, req.algorithm)
    return safe_response(result)

@app.post("/api/simulation/run")
def run_simulation(req: SimulationRequest):
    svc = get_pricing_service()
    n = min(req.n_steps, 500)
    result = svc.run_simulation(n, req.product_id, req.algorithm)
    return safe_response({
        "success": True,
        "n_steps": n,
        "summary": result["summary"],
        "last_step": result["steps"][-1] if result["steps"] else {},
    })

@app.post("/api/simulation/compare")
def run_comparison(
    n_steps: int = Query(default=100, le=300),
    product_id: str = Query(default="P001"),
):
    svc = get_pricing_service()
    result = svc.run_comparison_simulation(n_steps, product_id)
    return safe_response(result)

@app.post("/api/simulation/reset")
def reset_simulation(product_id: Optional[str] = None):
    svc = get_pricing_service()
    svc.reset_simulation(product_id)
    return {"success": True, "message": "Simulation reset"}


# ─── Dashboard ───────────────────────────────────────────────────────────────

@app.get("/api/dashboard")
def get_dashboard():
    svc = get_pricing_service()
    return safe_response(svc.get_dashboard_data())

@app.get("/api/dashboard/product/{product_id}")
def get_product_dashboard(product_id: str):
    svc = get_pricing_service()
    return safe_response(svc.get_product_dashboard(product_id))

@app.get("/api/dashboard/executive")
def get_executive_summary():
    svc = get_pricing_service()
    data = svc.get_dashboard_data()
    return safe_response(data["executive"])

@app.get("/api/dashboard/rl-metrics")
def get_rl_metrics():
    svc = get_pricing_service()
    data = svc.get_dashboard_data()
    # Add recent_results for reward curve building in frontend
    return safe_response({
        "bandit_stats": data["bandit_stats"],
        "comparison": data["comparison"],
        "regret": data["regret"],
        "revenue_trend": data["revenue_trend"],
        "action_distribution": data["action_distribution"],
        "recent_results": data["recent_results"],  # <-- was missing
    })

@app.get("/api/dashboard/explainability")
def get_explainability():
    svc = get_pricing_service()
    data = svc.get_dashboard_data()
    recent = data.get("recent_results", [])
    latest = recent[-1] if recent else {}
    return safe_response({
        "global_feature_importance": data["global_feature_importance"],
        "latest_shap": latest.get("shap_values", {}),
        "latest_feature_importance": latest.get("feature_importance", {}),
        "latest_explanation": latest.get("explanation", "No data yet. Run simulation steps."),
        "latest_recommendation": latest.get("business_recommendation", ""),
        "key_drivers": latest.get("key_drivers", []),
        "risk_level": latest.get("risk_level", "Unknown"),
        "confidence": latest.get("confidence", 0),
        "action_label": latest.get("action_label", ""),
        "recent_explanations": [
            {
                "step": r.get("step"),
                "action_label": r.get("action_label"),
                "explanation": r.get("explanation", ""),
                "risk_level": r.get("risk_level"),
                "confidence": r.get("confidence"),
                "shap_values": r.get("shap_values", {}),
            }
            for r in recent[-10:]
        ],
    })

@app.get("/api/dashboard/uncertainty")
def get_uncertainty():
    svc = get_pricing_service()
    ts = svc.primary_bandit
    stats = to_python(ts.get_stats())
    recent = svc.simulation_results[-30:] if svc.simulation_results else []
    return safe_response({
        "posterior_means": stats.get("posterior_means", []),
        "posterior_stds": stats.get("posterior_stds", []),
        "uncertainty_scores": stats.get("uncertainty_scores", []),
        "confidence": stats.get("confidence", 0),
        "exploration_rate": stats.get("exploration_rate", 0),
        "exploitation_rate": stats.get("exploitation_rate", 0),
        "recent_confidence": [r.get("confidence", 0) for r in recent],
        "recent_uncertainty": [r.get("uncertainty_score", 0) for r in recent],
        "alpha": stats.get("alpha", [1]*7),
        "beta": stats.get("beta", [1]*7),
        "action_counts": stats.get("action_counts", [0]*7),
    })

@app.get("/api/dashboard/market")
def get_market_intelligence():
    svc = get_pricing_service()
    recent = svc.simulation_results[-50:] if svc.simulation_results else []
    market_feats = [r.get("market_features", {}) for r in recent]
    return safe_response({
        "competitor_price_trend": [float(m.get("competitor_price", 0)) for m in market_feats],
        "seasonal_demand": [float(m.get("seasonal_demand_factor", 0)) for m in market_feats],
        "market_trend": [float(m.get("market_trend_index", 0)) for m in market_feats],
        "customer_sensitivity": [float(m.get("customer_price_sensitivity", 0)) for m in market_feats],
        "inventory_pressure": [float(m.get("inventory_pressure_score", 0)) for m in market_feats],
        "promotion_impact": [float(m.get("promotion_impact_score", 0)) for m in market_feats],
        "historical_demand": [float(m.get("historical_demand", 0)) for m in market_feats],
        "steps": list(range(len(recent))),
    })


# ─── Products ────────────────────────────────────────────────────────────────

@app.get("/api/products")
def get_products():
    svc = get_pricing_service()
    from simulation.data_generator import get_product_catalog
    catalog = get_product_catalog()
    result = []
    for p in catalog:
        env = svc.environments.get(p["id"])
        result.append({
            **p,
            "current_price": round(float(env.current_price), 2) if env else float(p["base_price"]),
            "margin": round((p["base_price"] - p["cost"]) / p["base_price"] * 100, 1),
        })
    return safe_response(result)

@app.get("/api/products/{product_id}/history")
def get_product_history(product_id: str, limit: int = 50):
    svc = get_pricing_service()
    history = [r for r in svc.simulation_results if r.get("product_id") == product_id]
    return safe_response({"product_id": product_id, "history": history[-limit:], "total": len(history)})


# ─── Bandits ─────────────────────────────────────────────────────────────────

@app.get("/api/bandits/stats")
def get_bandit_stats():
    svc = get_pricing_service()
    return safe_response(svc.bandit_comparison.get_comparison_stats())

@app.get("/api/bandits/thompson/posterior")
def get_thompson_posterior():
    svc = get_pricing_service()
    ts = svc.primary_bandit
    means = ts.get_posterior_means()
    stds = ts.get_posterior_stds()
    best = int(means.argmax())
    action_labels = ["−15%","−10%","−5%","0%","+5%","+10%","+15%"]
    return safe_response({
        "action_labels": action_labels,
        "alpha": ts.alpha.tolist(),
        "beta": ts.beta.tolist(),
        "posterior_means": [round(float(m), 4) for m in means],
        "posterior_stds": [round(float(s), 4) for s in stds],
        "best_action": best,
        "best_action_label": action_labels[best],
        "action_counts": ts.action_counts.tolist(),
        "cumulative_reward": round(float(ts.cumulative_reward), 4),
        "total_steps": int(ts.total_steps),
    })


# ─── Analytics ───────────────────────────────────────────────────────────────

@app.get("/api/analytics/revenue-trend")
def get_revenue_trend(limit: int = 100):
    svc = get_pricing_service()
    results = svc.simulation_results[-limit:]
    cum_r, cum_p = 0.0, 0.0
    out = []
    for r in results:
        cum_r += float(r["revenue"])
        cum_p += float(r["profit"])
        out.append({
            "step": r["step"],
            "revenue": round(float(r["revenue"]), 2),
            "profit": round(float(r["profit"]), 2),
            "reward": round(float(r["reward"]), 4),
            "cumulative_reward": r.get("cumulative_reward", 0),
            "cumulative_revenue": round(cum_r, 2),
            "cumulative_profit": round(cum_p, 2),
        })
    return safe_response({
        "steps": [r["step"] for r in results],
        "revenue": [round(float(r["revenue"]), 2) for r in results],
        "profit": [round(float(r["profit"]), 2) for r in results],
        "cumulative_revenue": [r["cumulative_revenue"] for r in out],
        "cumulative_profit": [r["cumulative_profit"] for r in out],
        "reward": [round(float(r["reward"]), 4) for r in results],
        "trend_data": out,
    })

@app.get("/api/analytics/price-history")
def get_price_history(product_id: str = "P001", limit: int = 50):
    svc = get_pricing_service()
    results = [r for r in svc.simulation_results if r.get("product_id") == product_id][-limit:]
    return safe_response({
        "steps": [r["step"] for r in results],
        "prices": [round(float(r["current_price"]), 2) for r in results],
        "actions": [r["action_label"] for r in results],
        "rewards": [round(float(r["reward"]), 4) for r in results],
        "revenues": [round(float(r["revenue"]), 2) for r in results],
        "cumulative_rewards": [r.get("cumulative_reward", 0) for r in results],
    })

@app.get("/api/analytics/model-metrics")
def get_model_metrics():
    svc = get_pricing_service()
    return safe_response(svc.ml_ensemble.get_model_metrics())


# ─── Settings ────────────────────────────────────────────────────────────────

@app.put("/api/settings/reward-weights")
def update_reward_weights(weights: RewardWeightRequest):
    svc = get_pricing_service()
    updated = svc.update_reward_weights(weights.dict())
    return safe_response({"success": True, "weights": updated})

@app.get("/api/settings/reward-weights")
def get_reward_weights():
    svc = get_pricing_service()
    return safe_response(svc.reward_weights)


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
