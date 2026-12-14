import React, { useState, useEffect } from 'react'
import { BarChart3, RefreshCw, TrendingUp, Zap } from 'lucide-react'
import {
  LineChart, Line, AreaChart, Area, BarChart, Bar,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer
} from 'recharts'
import { SectionHeader, LoadingSpinner, ErrorCard, CyberTooltip, MetricCard } from '../components/Charts'
import { apiService } from '../utils/api'

function safeNum(v, d = 2) { const n = parseFloat(v); return isNaN(n) ? 0 : parseFloat(n.toFixed(d)) }

export default function MarketPage() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [running, setRunning] = useState(false)

  useEffect(() => { load() }, [])

  const load = async () => {
    setLoading(true)
    try {
      const d = await apiService.getMarketIntelligence()
      setData(d)
      setError(null)
    } catch (e) {
      setError('Failed to load market intelligence.')
    } finally { setLoading(false) }
  }

  const handleRun = async () => {
    setRunning(true)
    try {
      await apiService.runSimulation(30, 'P001', 'thompson_sampling')
      await load()
    } finally { setRunning(false) }
  }

  if (loading) return <LoadingSpinner text="Loading market intelligence..." />
  if (error) return <ErrorCard message={error} />

  const steps = data?.steps || []
  const compPrice = (data?.competitor_price_trend || []).map(v => safeNum(v))
  const seasonal = (data?.seasonal_demand || []).map(v => safeNum(v * 100, 2))
  const marketTrend = (data?.market_trend || []).map(v => safeNum(v * 100, 2))
  const sensitivity = (data?.customer_sensitivity || []).map(v => safeNum(v * 100, 2))
  const inventory = (data?.inventory_pressure || []).map(v => safeNum(v * 100, 2))
  const promo = (data?.promotion_impact || []).map(v => safeNum(v * 100, 2))
  const histDemand = (data?.historical_demand || []).map(v => safeNum(v, 1))

  const hasData = steps.length > 0

  const chartData = steps.map((s, i) => ({
    step: s,
    competitor_price: compPrice[i] || 0,
    seasonal_demand: seasonal[i] || 0,
    market_trend: marketTrend[i] || 0,
    customer_sensitivity: sensitivity[i] || 0,
    inventory_pressure: inventory[i] || 0,
    promotion_impact: promo[i] || 0,
    historical_demand: histDemand[i] || 0,
  }))

  const avg = arr => arr.length ? safeNum(arr.reduce((s,v)=>s+v,0)/arr.length, 2) : 0

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <SectionHeader
          title="Market Intelligence"
          subtitle="Competitor analysis, demand trends, seasonal patterns and market dynamics"
          icon={BarChart3} color="#00d4ff"
        />
        <div className="flex gap-2">
          <button onClick={handleRun} disabled={running} className="btn-cyber text-xs flex items-center gap-1">
            <Zap size={12} />{running ? 'Running...' : 'Run 30 Steps'}
          </button>
          <button onClick={load} className="btn-cyber text-xs"><RefreshCw size={12} /></button>
        </div>
      </div>

      {/* KPI Row */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard title="Avg Competitor Price" value={avg(compPrice)} prefix="$" icon={TrendingUp} color="#ff006e" />
        <MetricCard title="Avg Seasonal Demand" value={avg(seasonal)} suffix="%" icon={BarChart3} color="#00d4ff" />
        <MetricCard title="Avg Market Trend" value={avg(marketTrend)} suffix="%" icon={TrendingUp} color="#00ff88" />
        <MetricCard title="Avg Price Sensitivity" value={avg(sensitivity)} suffix="%" icon={BarChart3} color="#ffa500" />
      </div>

      {/* Competitor Price */}
      <div className="glass-card p-5">
        <div className="text-sm font-semibold text-gray-300 mb-4">Competitor Price Trend</div>
        {hasData ? (
          <ResponsiveContainer width="100%" height={220}>
            <AreaChart data={chartData}>
              <defs>
                <linearGradient id="compGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#ff006e" stopOpacity={0.25} />
                  <stop offset="95%" stopColor="#ff006e" stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,212,255,0.08)" />
              <XAxis dataKey="step" stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
              <YAxis stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
              <Tooltip content={<CyberTooltip />} />
              <Legend wrapperStyle={{ color: '#94a3b8', fontSize: 12 }} />
              <Area type="monotone" dataKey="competitor_price" stroke="#ff006e" fill="url(#compGrad)" strokeWidth={2} dot={false} name="Competitor Price ($)" />
            </AreaChart>
          </ResponsiveContainer>
        ) : (
          <div className="text-center text-gray-500 text-sm py-12">Run steps to see competitor data</div>
        )}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Seasonal & Market Trend */}
        <div className="glass-card p-5">
          <div className="text-sm font-semibold text-gray-300 mb-4">Seasonal Demand & Market Trend</div>
          {hasData ? (
            <ResponsiveContainer width="100%" height={220}>
              <LineChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,212,255,0.08)" />
                <XAxis dataKey="step" stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
                <YAxis stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} unit="%" domain={[0, 100]} />
                <Tooltip content={<CyberTooltip />} />
                <Legend wrapperStyle={{ color: '#94a3b8', fontSize: 12 }} />
                <Line type="monotone" dataKey="seasonal_demand" stroke="#00d4ff" strokeWidth={2} dot={false} name="Seasonal Demand %" />
                <Line type="monotone" dataKey="market_trend" stroke="#7c3aed" strokeWidth={2} dot={false} name="Market Trend %" />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <div className="text-center text-gray-500 text-sm py-12">No data yet</div>
          )}
        </div>

        {/* Customer Sensitivity & Inventory */}
        <div className="glass-card p-5">
          <div className="text-sm font-semibold text-gray-300 mb-4">Customer Sensitivity & Inventory Pressure</div>
          {hasData ? (
            <ResponsiveContainer width="100%" height={220}>
              <LineChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,212,255,0.08)" />
                <XAxis dataKey="step" stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
                <YAxis stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} unit="%" domain={[0, 100]} />
                <Tooltip content={<CyberTooltip />} />
                <Legend wrapperStyle={{ color: '#94a3b8', fontSize: 12 }} />
                <Line type="monotone" dataKey="customer_sensitivity" stroke="#ffa500" strokeWidth={2} dot={false} name="Sensitivity %" />
                <Line type="monotone" dataKey="inventory_pressure" stroke="#ff006e" strokeWidth={2} dot={false} name="Inventory %" />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <div className="text-center text-gray-500 text-sm py-12">No data yet</div>
          )}
        </div>
      </div>

      {/* Historical Demand + Promotion */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="glass-card p-5">
          <div className="text-sm font-semibold text-gray-300 mb-4">Historical Demand (Units)</div>
          {hasData ? (
            <ResponsiveContainer width="100%" height={180}>
              <AreaChart data={chartData}>
                <defs>
                  <linearGradient id="demGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#7c3aed" stopOpacity={0.3} />
                    <stop offset="95%" stopColor="#7c3aed" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,212,255,0.08)" />
                <XAxis dataKey="step" stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
                <YAxis stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
                <Tooltip content={<CyberTooltip />} />
                <Area type="monotone" dataKey="historical_demand" stroke="#7c3aed" fill="url(#demGrad)" strokeWidth={2} dot={false} name="Demand (units)" />
              </AreaChart>
            </ResponsiveContainer>
          ) : (
            <div className="text-center text-gray-500 text-sm py-8">No data yet</div>
          )}
        </div>

        <div className="glass-card p-5">
          <div className="text-sm font-semibold text-gray-300 mb-4">Promotion Impact Score</div>
          {hasData ? (
            <ResponsiveContainer width="100%" height={180}>
              <BarChart data={chartData.slice(-30)} margin={{ top: 5, right: 10, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,212,255,0.08)" />
                <XAxis dataKey="step" stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
                <YAxis stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} unit="%" />
                <Tooltip content={<CyberTooltip />} />
                <Bar dataKey="promotion_impact" name="Promo Impact %" fill="#00ff88" radius={[3,3,0,0]} opacity={0.85} />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <div className="text-center text-gray-500 text-sm py-8">No data yet</div>
          )}
        </div>
      </div>

      {/* Feature reference */}
      <div className="glass-card p-5">
        <div className="text-sm font-semibold text-gray-300 mb-4">Synthetic Market Features — Statistical Properties</div>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 text-xs">
          {[
            { name: 'Competitor Price', desc: 'Correlated with base price + stochastic drift (Brownian motion component)', color: '#ff006e', current: `$${avg(compPrice)}` },
            { name: 'Customer Sensitivity', desc: 'Beta(2,3) distributed, smoothed with rolling mean', color: '#ffa500', current: `${avg(sensitivity)}%` },
            { name: 'Demand Elasticity', desc: 'Negative (normal good): ε ∈ [−3.0, −0.1], correlated with sensitivity', color: '#00d4ff', current: 'ε < 0' },
            { name: 'Seasonal Demand', desc: 'Annual harmonic: 0.5 + 0.4·sin(t) + 0.1·sin(2t) + noise', color: '#7c3aed', current: `${avg(seasonal)}%` },
            { name: 'Market Trend Index', desc: 'Macro trend: tanh transform of cumulative drift', color: '#00ff88', current: `${avg(marketTrend)}%` },
            { name: 'Product Popularity', desc: 'Exponentially weighted moving average of Beta(3,2) draws', color: '#00d4ff', current: 'EWM' },
            { name: 'Economic Influence', desc: 'Long-cycle sinusoidal: 0.6 + 0.2·sin(t/3) + noise', color: '#ff006e', current: 'Cyclical' },
            { name: 'Inventory Pressure', desc: 'Beta(2,2) smoothed — high values encourage price reduction', color: '#ffa500', current: `${avg(inventory)}%` },
            { name: 'Promotion Impact', desc: 'Pulse events every 60 steps, duration 10 steps', color: '#00ff88', current: `${avg(promo)}%` },
            { name: 'Historical Demand', desc: 'Base × popularity × seasonal × economic + N(0, 5) noise', color: '#7c3aed', current: `${avg(histDemand)} units` },
          ].map(({ name, desc, color, current }, i) => (
            <div key={i} className="flex gap-3 p-3 rounded-lg" style={{ background: `${color}06`, border: `1px solid ${color}12` }}>
              <div className="w-2 h-2 rounded-full mt-1 flex-shrink-0" style={{ background: color, boxShadow: `0 0 6px ${color}` }} />
              <div className="flex-1">
                <div className="flex items-center justify-between">
                  <div className="font-semibold" style={{ color }}>{name}</div>
                  <span className="text-gray-600">{current}</span>
                </div>
                <div className="text-gray-500 mt-0.5">{desc}</div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
