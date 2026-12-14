import React, { useState, useEffect } from 'react'
import { Lightbulb, RefreshCw, Zap, ChevronDown, ChevronUp } from 'lucide-react'
import { SectionHeader, LoadingSpinner, ErrorCard, FeatureImportanceBar, SHAPChart, RiskBadge } from '../components/Charts'
import { apiService } from '../utils/api'

function safeNum(v, d = 2) { const n = parseFloat(v); return isNaN(n) ? 0 : parseFloat(n.toFixed(d)) }

export default function ExplainabilityPage() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [runningStep, setRunningStep] = useState(false)
  const [latestStep, setLatestStep] = useState(null)
  const [expanded, setExpanded] = useState(null)

  useEffect(() => { load() }, [])

  const load = async () => {
    setLoading(true)
    try {
      const d = await apiService.getExplainability()
      setData(d)
      setError(null)
    } catch (e) {
      setError('Failed to load explainability data.')
    } finally { setLoading(false) }
  }

  const handleStep = async () => {
    setRunningStep(true)
    try {
      const result = await apiService.runStep('P001', 'thompson_sampling')
      setLatestStep(result)
      await load()
    } finally { setRunningStep(false) }
  }

  if (loading) return <LoadingSpinner text="Loading XAI explanations..." />
  if (error) return <ErrorCard message={error} />

  // Use latest_shap first, then latest_feature_importance
  const shap = data?.latest_shap || {}
  const fi = Object.keys(data?.global_feature_importance || {}).length > 0
    ? data.global_feature_importance
    : data?.latest_feature_importance || {}
  const explanation = data?.latest_explanation || 'No decisions yet. Click "Run Step + Explain" to generate.'
  const recommendation = data?.latest_recommendation || ''
  const keyDrivers = data?.key_drivers || []
  const riskLevel = data?.risk_level || 'Unknown'
  const recentExplanations = data?.recent_explanations || []

  const FEAT_LABELS = {
    competitor_price: 'Competitor Price', customer_price_sensitivity: 'Customer Sensitivity',
    demand_elasticity: 'Demand Elasticity', seasonal_demand_factor: 'Seasonal Demand',
    market_trend_index: 'Market Trend', product_popularity_score: 'Product Popularity',
    economic_influence_score: 'Economic Conditions', inventory_pressure_score: 'Inventory Pressure',
    promotion_impact_score: 'Promotion Impact', historical_demand: 'Historical Demand',
  }

  const hasShap = Object.keys(shap).length > 0
  const hasFI = Object.keys(fi).length > 0

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <SectionHeader
          title="Explainability Dashboard"
          subtitle="SHAP attribution values, feature importance, and decision transparency"
          icon={Lightbulb} color="#ffa500"
        />
        <div className="flex gap-2">
          <button onClick={handleStep} disabled={runningStep} className="btn-primary text-xs flex items-center gap-1">
            <Zap size={12} />{runningStep ? 'Running...' : 'Run Step + Explain'}
          </button>
          <button onClick={load} className="btn-cyber text-xs"><RefreshCw size={12} /></button>
        </div>
      </div>

      {/* Latest Explanation Card */}
      <div className="glass-card p-5" style={{ borderColor: 'rgba(255,165,0,0.3)' }}>
        <div className="flex items-start gap-3">
          <div className="p-2 rounded-lg flex-shrink-0" style={{ background: 'rgba(255,165,0,0.1)', border: '1px solid rgba(255,165,0,0.3)' }}>
            <Lightbulb size={20} color="#ffa500" />
          </div>
          <div className="flex-1">
            <div className="flex items-center gap-3 mb-2">
              <div className="text-sm font-semibold text-white">Latest Decision Explanation</div>
              {data?.action_label && (
                <span className="text-xs px-2 py-0.5 rounded" style={{ background: 'rgba(0,212,255,0.1)', color: '#00d4ff', border: '1px solid rgba(0,212,255,0.2)' }}>
                  {data.action_label}
                </span>
              )}
              {data?.confidence > 0 && (
                <span className="text-xs text-green-400">Conf: {safeNum(data.confidence * 100, 0)}%</span>
              )}
            </div>
            <div className="text-sm text-gray-300 leading-relaxed">{explanation}</div>
            {recommendation && (
              <div className="mt-3 p-3 rounded-lg" style={{ background: 'rgba(0,255,136,0.05)', border: '1px solid rgba(0,255,136,0.2)' }}>
                <div className="text-xs text-green-400 font-semibold mb-1">💡 Business Recommendation</div>
                <div className="text-sm text-gray-300">{recommendation}</div>
              </div>
            )}
          </div>
        </div>

        <div className="flex items-center gap-4 mt-4 flex-wrap">
          <div className="flex items-center gap-2">
            <span className="text-xs text-gray-500">Risk Level:</span>
            <RiskBadge risk={riskLevel} />
          </div>
          {keyDrivers.length > 0 && (
            <div className="flex items-center gap-2 flex-wrap">
              <span className="text-xs text-gray-500">Key Drivers:</span>
              {keyDrivers.map((d, i) => (
                <span key={i} className="text-xs px-2 py-0.5 rounded"
                  style={{ background: 'rgba(0,212,255,0.1)', border: '1px solid rgba(0,212,255,0.2)', color: '#00d4ff' }}>
                  {d}
                </span>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Latest step details */}
      {latestStep && (
        <div className="glass-card p-4" style={{ borderColor: 'rgba(0,212,255,0.2)' }}>
          <div className="text-xs font-semibold text-gray-400 mb-3">Fresh Step Details</div>
          <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
            {[
              { label: 'Action', value: latestStep.action_label, color: '#00d4ff' },
              { label: 'Price', value: `$${safeNum(latestStep.current_price)}`, color: '#00ff88' },
              { label: 'Revenue', value: `$${safeNum(latestStep.revenue)}`, color: '#7c3aed' },
              { label: 'Reward', value: safeNum(latestStep.reward, 4), color: '#ffa500' },
              { label: 'Confidence', value: `${safeNum(latestStep.confidence * 100, 0)}%`, color: '#00ff88' },
            ].map(({ label, value, color }, i) => (
              <div key={i} className="text-center p-2 rounded-lg" style={{ background: `${color}08`, border: `1px solid ${color}20` }}>
                <div className="text-xs text-gray-500 mb-1">{label}</div>
                <div className="text-sm font-bold" style={{ color }}>{value}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* SHAP Values */}
        <div className="glass-card p-5">
          <div className="text-sm font-semibold text-gray-300 mb-1">SHAP Values — Local Explanation</div>
          <div className="text-xs text-gray-600 mb-4">Feature attributions for the latest pricing decision</div>
          {hasShap ? (
            <>
              <SHAPChart shapValues={shap} height={280} />
              <div className="text-xs text-gray-600 text-center mt-2">
                🟢 Green = pushes action · 🔴 Red = opposes action
              </div>
            </>
          ) : (
            <div className="flex items-center justify-center h-48 text-gray-500 text-sm">
              Run steps to generate SHAP explanations
            </div>
          )}
        </div>

        {/* Feature Importance */}
        <div className="glass-card p-5">
          <div className="text-sm font-semibold text-gray-300 mb-1">Feature Importance</div>
          <div className="text-xs text-gray-600 mb-4">
            {Object.keys(data?.global_feature_importance || {}).length > 0
              ? 'Global importance across all decisions'
              : 'Local importance for latest decision'}
          </div>
          {hasFI ? (
            <FeatureImportanceBar features={fi} />
          ) : (
            <div className="flex items-center justify-center h-48 text-gray-500 text-sm">
              Run multiple steps to build importance
            </div>
          )}
        </div>
      </div>

      {/* SHAP Detail Table */}
      {hasShap && (
        <div className="glass-card p-5">
          <div className="text-sm font-semibold text-gray-300 mb-4">SHAP Attribution — Full Breakdown</div>
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-white/5">
                {['Feature','SHAP Value','Direction','Relative Impact','Interpretation'].map(h => (
                  <th key={h} className="text-left py-2 px-3 text-gray-500">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {Object.entries(shap)
                .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
                .map(([feat, val], i) => {
                  const abs = Math.abs(val)
                  const max = Math.max(...Object.values(shap).map(Math.abs)) || 1
                  const pct = (abs / max * 100).toFixed(0)
                  const isPos = val >= 0
                  return (
                    <tr key={i} className="border-b border-white/3 hover:bg-white/2">
                      <td className="py-2 px-3 text-gray-300">{FEAT_LABELS[feat] || feat.replace(/_/g,' ')}</td>
                      <td className="py-2 px-3 font-mono" style={{ color: isPos ? '#00ff88' : '#ff006e' }}>
                        {val >= 0 ? '+' : ''}{safeNum(val, 4)}
                      </td>
                      <td className="py-2 px-3" style={{ color: isPos ? '#00ff88' : '#ff006e' }}>
                        {isPos ? '▲ Positive' : '▼ Negative'}
                      </td>
                      <td className="py-2 px-3">
                        <div className="flex items-center gap-2">
                          <div className="h-1.5 rounded-full" style={{ width: '60px', background: 'rgba(255,255,255,0.05)' }}>
                            <div className="h-full rounded-full" style={{ width: `${pct}%`, background: isPos ? '#00ff88' : '#ff006e' }} />
                          </div>
                          <span className="text-gray-500">{pct}%</span>
                        </div>
                      </td>
                      <td className="py-2 px-3 text-gray-500">
                        {isPos ? 'Favors this action' : 'Against this action'}
                      </td>
                    </tr>
                  )
                })}
            </tbody>
          </table>
        </div>
      )}

      {/* Recent Explanation History */}
      {recentExplanations.length > 1 && (
        <div className="glass-card p-5">
          <div className="text-sm font-semibold text-gray-300 mb-4">Recent Decision History ({recentExplanations.length} decisions)</div>
          <div className="space-y-2">
            {[...recentExplanations].reverse().map((e, i) => (
              <div key={i} className="rounded-lg overflow-hidden" style={{ border: '1px solid rgba(255,255,255,0.06)' }}>
                <button
                  className="w-full flex items-center justify-between p-3 text-left hover:bg-white/3 transition-colors"
                  onClick={() => setExpanded(expanded === i ? null : i)}
                >
                  <div className="flex items-center gap-3 text-xs">
                    <span className="text-gray-500">#{e.step}</span>
                    <span style={{ color: '#00d4ff' }}>{e.action_label}</span>
                    <RiskBadge risk={e.risk_level} />
                    <span className="text-gray-500">Conf: {safeNum(e.confidence * 100, 0)}%</span>
                  </div>
                  {expanded === i ? <ChevronUp size={14} color="#64748b" /> : <ChevronDown size={14} color="#64748b" />}
                </button>
                {expanded === i && (
                  <div className="px-3 pb-3 text-xs text-gray-400 border-t border-white/5 pt-2">
                    {e.explanation}
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* XAI Methodology */}
      <div className="glass-card p-5">
        <div className="text-sm font-semibold text-gray-300 mb-3">XAI Methodology</div>
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 text-xs text-gray-400">
          {[
            { title: '🔍 Local Explanations (SHAP)', color: '#ffa500',
              text: 'Perturbation-based Shapley values explain why each specific pricing decision was made. Each feature receives an attribution score showing its contribution to the action selected.' },
            { title: '🌍 Global Explanations', color: '#7c3aed',
              text: 'Aggregated importance across all decisions reveals which market signals consistently drive pricing intelligence. Updated after every step for accurate global insight.' },
            { title: '💼 Business Recommendations', color: '#00ff88',
              text: 'Natural language translations convert ML decisions into actionable business intelligence. Risk levels (Low/Medium/High) and confidence scores enable informed human oversight.' },
          ].map(({ title, color, text }, i) => (
            <div key={i} className="p-3 rounded-lg" style={{ background: `${color}06`, border: `1px solid ${color}15` }}>
              <div className="font-semibold mb-2" style={{ color }}>{title}</div>
              <p>{text}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
