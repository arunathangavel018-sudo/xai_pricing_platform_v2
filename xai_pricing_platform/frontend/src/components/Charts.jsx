import React from 'react'
import {
  AreaChart, Area, LineChart, Line, BarChart, Bar,
  RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, Cell
} from 'recharts'

function safeNum(v, d = 2) { const n = parseFloat(v); return isNaN(n) ? 0 : parseFloat(n.toFixed(d)) }

// ─── Metric Card ─────────────────────────────────────────────────────────────
export function MetricCard({ title, value, subtitle, icon: Icon, color = '#00d4ff', prefix = '', suffix = '' }) {
  const displayVal = typeof value === 'number'
    ? value.toLocaleString(undefined, { maximumFractionDigits: 2 })
    : (value ?? '—')
  return (
    <div className="glass-card p-4 fade-in">
      <div className="flex items-start justify-between mb-2">
        <div className="flex-1 min-w-0">
          <div className="text-xs text-gray-500 uppercase tracking-wider mb-1 truncate">{title}</div>
          <div className="text-xl font-bold truncate" style={{ color }}>
            {prefix}{displayVal}{suffix}
          </div>
          {subtitle && <div className="text-xs text-gray-500 mt-1">{subtitle}</div>}
        </div>
        {Icon && (
          <div className="p-2 rounded-lg ml-2 flex-shrink-0" style={{ background: `${color}15`, border: `1px solid ${color}30` }}>
            <Icon size={18} color={color} />
          </div>
        )}
      </div>
    </div>
  )
}

// ─── Section Header ───────────────────────────────────────────────────────────
export function SectionHeader({ title, subtitle, icon: Icon, color = '#00d4ff' }) {
  return (
    <div className="flex items-center gap-3">
      {Icon && (
        <div className="p-2 rounded-lg flex-shrink-0" style={{ background: `${color}15`, border: `1px solid ${color}30` }}>
          <Icon size={20} color={color} />
        </div>
      )}
      <div>
        <h2 className="text-lg font-bold text-white">{title}</h2>
        {subtitle && <p className="text-xs text-gray-500 mt-0.5">{subtitle}</p>}
      </div>
    </div>
  )
}

// ─── Loading Spinner ──────────────────────────────────────────────────────────
export function LoadingSpinner({ text = 'Loading...' }) {
  return (
    <div className="flex flex-col items-center justify-center py-20 gap-4">
      <div className="spinner" />
      <div className="text-sm text-gray-500">{text}</div>
    </div>
  )
}

// ─── Error Card ───────────────────────────────────────────────────────────────
export function ErrorCard({ message }) {
  return (
    <div className="glass-card p-4 text-center" style={{ borderColor: 'rgba(255,0,110,0.3)' }}>
      <div className="text-red-400 text-sm">{message || 'Failed to load data. Make sure the backend is running on port 8000.'}</div>
    </div>
  )
}

// ─── Custom Tooltip ───────────────────────────────────────────────────────────
export function CyberTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  return (
    <div className="glass-card p-3" style={{ border: '1px solid rgba(0,212,255,0.3)', minWidth: 130 }}>
      <div className="text-xs text-gray-400 mb-2">{label}</div>
      {payload.map((p, i) => {
        const val = typeof p.value === 'number' ? p.value.toFixed(3) : p.value
        return (
          <div key={i} className="flex items-center gap-2 text-xs mb-0.5">
            <div className="w-2 h-2 rounded-full flex-shrink-0" style={{ background: p.color || p.stroke || '#00d4ff' }} />
            <span className="text-gray-400">{p.name}:</span>
            <span className="text-white font-medium">{val}</span>
          </div>
        )
      })}
    </div>
  )
}

// ─── Feature Importance Bar ───────────────────────────────────────────────────
export function FeatureImportanceBar({ features }) {
  const data = Object.entries(features || {})
    .map(([k, v]) => ({ name: k, value: safeNum(v, 4) }))
    .filter(d => d.value > 0)
    .sort((a, b) => b.value - a.value)
    .slice(0, 8)

  if (data.length === 0) return (
    <div className="text-center text-gray-500 text-sm py-8">No importance data yet</div>
  )

  const colors = ['#00d4ff','#7c3aed','#00ff88','#ff006e','#ffa500','#00d4ff','#7c3aed','#00ff88']
  const total = data.reduce((s, d) => s + d.value, 0) || 1

  return (
    <div className="space-y-2">
      {data.map(({ name, value }, i) => {
        const pct = safeNum((value / total) * 100, 1)
        const label = name.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase()).substring(0, 24)
        return (
          <div key={i}>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-gray-400">{label}</span>
              <span style={{ color: colors[i] }}>{pct}%</span>
            </div>
            <div className="h-1.5 rounded-full" style={{ background: 'rgba(255,255,255,0.05)' }}>
              <div className="h-full rounded-full transition-all duration-700"
                style={{ width: `${Math.min(pct, 100)}%`, background: `linear-gradient(90deg, ${colors[i]}, ${colors[i]}88)`, boxShadow: `0 0 6px ${colors[i]}55` }}
              />
            </div>
          </div>
        )
      })}
    </div>
  )
}

// ─── SHAP Values Chart ────────────────────────────────────────────────────────
export function SHAPChart({ shapValues, height = 260 }) {
  const entries = Object.entries(shapValues || {})
    .filter(([, v]) => v !== 0 && !isNaN(v))
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .slice(0, 8)

  if (entries.length === 0) return (
    <div className="flex items-center justify-center h-40 text-gray-500 text-sm">No SHAP data yet</div>
  )

  const data = entries.map(([k, v]) => ({
    name: k.replace(/_/g, ' ').replace(/score$/, '').trim().substring(0, 22),
    positive: v > 0 ? safeNum(v, 4) : 0,
    negative: v < 0 ? safeNum(v, 4) : 0,
  }))

  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} layout="vertical" margin={{ top: 5, right: 20, left: 110, bottom: 5 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,212,255,0.08)" horizontal={false} />
        <XAxis type="number" stroke="#334155" tick={{ fill: '#64748b', fontSize: 10 }} domain={['auto', 'auto']} />
        <YAxis type="category" dataKey="name" stroke="#334155" tick={{ fill: '#94a3b8', fontSize: 10 }} width={110} />
        <Tooltip content={<CyberTooltip />} />
        <Legend wrapperStyle={{ color: '#94a3b8', fontSize: 12 }} />
        <Bar dataKey="positive" name="+ Impact" fill="#00ff88" radius={[0, 4, 4, 0]} />
        <Bar dataKey="negative" name="− Impact" fill="#ff006e" radius={[4, 0, 0, 4]} />
      </BarChart>
    </ResponsiveContainer>
  )
}

// ─── Confidence Gauge (SVG) ───────────────────────────────────────────────────
export function ConfidenceGauge({ value, label = 'Confidence', color = '#00d4ff' }) {
  const pct = Math.round(Math.min(Math.max(safeNum(value, 4), 0), 1) * 100)
  const r = 38
  const circumference = 2 * Math.PI * r
  const strokeDash = (pct / 100) * circumference

  return (
    <div className="flex flex-col items-center gap-2">
      <svg viewBox="0 0 100 100" className="w-24 h-24">
        {/* Track */}
        <circle cx="50" cy="50" r={r} fill="none" stroke="rgba(255,255,255,0.06)" strokeWidth="8" />
        {/* Progress */}
        <circle
          cx="50" cy="50" r={r} fill="none"
          stroke={color} strokeWidth="8"
          strokeDasharray={`${strokeDash} ${circumference}`}
          strokeLinecap="round"
          transform="rotate(-90 50 50)"
          style={{ transition: 'stroke-dasharray 0.8s ease', filter: `drop-shadow(0 0 4px ${color})` }}
        />
        {/* Text */}
        <text x="50" y="48" textAnchor="middle" fill="white" fontSize="16" fontWeight="bold">{pct}%</text>
        <text x="50" y="62" textAnchor="middle" fill="#64748b" fontSize="8">value</text>
      </svg>
      <span className="text-xs text-gray-400 text-center">{label}</span>
    </div>
  )
}

// ─── Algorithm Badge ──────────────────────────────────────────────────────────
export function AlgoBadge({ algo }) {
  const config = {
    thompson_sampling: { label: 'Thompson Sampling', color: '#7c3aed', badge: 'TS' },
    ucb: { label: 'UCB', color: '#00d4ff', badge: 'UCB' },
    epsilon_greedy: { label: 'ε-Greedy', color: '#00ff88', badge: 'EG' },
  }
  const { label, color, badge } = config[algo] || { label: algo, color: '#64748b', badge: '?' }
  return (
    <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold"
      style={{ background: `${color}15`, border: `1px solid ${color}40`, color }}>
      {badge} · {label}
    </span>
  )
}

// ─── Risk Badge ───────────────────────────────────────────────────────────────
export function RiskBadge({ risk }) {
  const config = {
    Low: { cls: 'badge-success', icon: '✓' },
    Medium: { cls: 'badge-warning', icon: '⚠' },
    High: { cls: 'badge-danger', icon: '⛔' },
  }
  const { cls, icon } = config[risk] || { cls: 'badge-warning', icon: '?' }
  return <span className={cls}>{icon} {risk || 'Unknown'} Risk</span>
}

// ─── Posterior Bar Chart ──────────────────────────────────────────────────────
export function PosteriorChart({ posteriorMeans, posteriorStds, actionLabels, height = 200 }) {
  const means = (posteriorMeans || []).map(v => safeNum(v, 4))
  const stds = (posteriorStds || []).map(v => safeNum(v, 4))
  const labels = actionLabels || ['−15%','−10%','−5%','0%','+5%','+10%','+15%']

  if (!means.length || means.every(v => v === 0)) return (
    <div className="flex items-center justify-center h-32 text-gray-500 text-sm">Run steps to build posterior</div>
  )

  const bestIdx = means.reduce((bi, v, i, arr) => v > arr[bi] ? i : bi, 0)
  const data = means.map((mean, i) => ({
    action: labels[i] || `A${i}`,
    mean: safeNum(mean * 100, 3),
    isBest: i === bestIdx,
  }))

  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ top: 5, right: 10, left: 0, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,212,255,0.08)" />
        <XAxis dataKey="action" stroke="#334155" tick={{ fill: '#64748b', fontSize: 10 }} />
        <YAxis stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} unit="%" />
        <Tooltip content={<CyberTooltip />} />
        <Bar dataKey="mean" name="Posterior Mean %" radius={[4,4,0,0]}>
          {data.map((d, i) => (
            <Cell key={i} fill={d.isBest ? '#00ff88' : '#7c3aed'} opacity={d.isBest ? 1 : 0.7} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}

// ─── Revenue Chart ────────────────────────────────────────────────────────────
export function RevenueChart({ data, height = 240 }) {
  const safeData = (data || []).map(d => ({
    step: d.step ?? 0,
    revenue: safeNum(d.revenue),
    profit: safeNum(d.profit),
  }))

  if (!safeData.length) return (
    <div className="flex items-center justify-center h-40 text-gray-500 text-sm">No data yet</div>
  )

  return (
    <ResponsiveContainer width="100%" height={height}>
      <AreaChart data={safeData} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
        <defs>
          <linearGradient id="revGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%" stopColor="#00d4ff" stopOpacity={0.3} />
            <stop offset="95%" stopColor="#00d4ff" stopOpacity={0} />
          </linearGradient>
          <linearGradient id="profGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%" stopColor="#00ff88" stopOpacity={0.3} />
            <stop offset="95%" stopColor="#00ff88" stopOpacity={0} />
          </linearGradient>
        </defs>
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,212,255,0.08)" />
        <XAxis dataKey="step" stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
        <YAxis stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
        <Tooltip content={<CyberTooltip />} />
        <Legend wrapperStyle={{ color: '#94a3b8', fontSize: 12 }} />
        <Area type="monotone" dataKey="revenue" stroke="#00d4ff" fill="url(#revGrad)" strokeWidth={2} dot={false} name="Revenue ($)" />
        <Area type="monotone" dataKey="profit" stroke="#00ff88" fill="url(#profGrad)" strokeWidth={2} dot={false} name="Profit ($)" />
      </AreaChart>
    </ResponsiveContainer>
  )
}

// ─── Reward Chart ─────────────────────────────────────────────────────────────
export function RewardChart({ data, height = 220 }) {
  const safeData = (data || []).map(d => ({
    step: d.step ?? 0,
    reward: safeNum(d.reward, 4),
    cumulative_reward: safeNum(d.cumulative_reward, 4),
  }))

  if (!safeData.length) return (
    <div className="flex items-center justify-center h-32 text-gray-500 text-sm">No data yet</div>
  )

  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={safeData} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,212,255,0.08)" />
        <XAxis dataKey="step" stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
        <YAxis stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
        <Tooltip content={<CyberTooltip />} />
        <Legend wrapperStyle={{ color: '#94a3b8', fontSize: 12 }} />
        <Line type="monotone" dataKey="cumulative_reward" stroke="#7c3aed" strokeWidth={2} dot={false} name="Cum. Reward" />
        <Line type="monotone" dataKey="reward" stroke="#00d4ff" strokeWidth={1.5} dot={false} name="Step Reward" strokeDasharray="4 2" />
      </LineChart>
    </ResponsiveContainer>
  )
}

// ─── Comparison Bar Chart ─────────────────────────────────────────────────────
export function ComparisonChart({ data, dataKeys, colors, height = 220 }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data || []} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,212,255,0.08)" />
        <XAxis dataKey="name" stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
        <YAxis stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
        <Tooltip content={<CyberTooltip />} />
        <Legend wrapperStyle={{ color: '#94a3b8', fontSize: 12 }} />
        {(dataKeys || []).map((key, i) => (
          <Bar key={key} dataKey={key} fill={colors?.[i] || '#00d4ff'} radius={[4,4,0,0]} />
        ))}
      </BarChart>
    </ResponsiveContainer>
  )
}
