import React, { useState, useEffect } from 'react'
import { AlertCircle, RefreshCw } from 'lucide-react'
import {
  AreaChart, Area, LineChart, Line, RadarChart, Radar,
  PolarGrid, PolarAngleAxis, PolarRadiusAxis,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer
} from 'recharts'
import { SectionHeader, LoadingSpinner, ErrorCard, CyberTooltip, ConfidenceGauge, MetricCard } from '../components/Charts'
import { apiService } from '../utils/api'

function safeNum(v, d = 4) { const n = parseFloat(v); return isNaN(n) ? 0 : parseFloat(n.toFixed(d)) }

const ACTION_LABELS_SHORT = ['−15%','−10%','−5%','0%','+5%','+10%','+15%']

export default function UncertaintyPage() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  useEffect(() => { load() }, [])

  const load = async () => {
    setLoading(true)
    try {
      const d = await apiService.getUncertainty()
      setData(d)
      setError(null)
    } catch (e) {
      setError('Failed to load uncertainty data.')
    } finally { setLoading(false) }
  }

  if (loading) return <LoadingSpinner text="Loading uncertainty estimates..." />
  if (error) return <ErrorCard message={error} />

  const posteriorMeans = (data?.posterior_means || []).map(v => safeNum(v, 4))
  const posteriorStds = (data?.posterior_stds || []).map(v => safeNum(v, 4))
  const confidence = safeNum(data?.confidence || 0, 4)
  const explorationRate = safeNum(data?.exploration_rate || 0, 4)
  const exploitationRate = safeNum(data?.exploitation_rate || 0, 4)
  const recentConf = (data?.recent_confidence || []).map(v => safeNum(v, 4))
  const recentUncert = (data?.recent_uncertainty || []).map(v => safeNum(v, 4))

  // Confidence over time
  const confOverTime = recentConf.map((c, i) => ({
    step: i,
    confidence: safeNum(c * 100, 2),
    uncertainty: safeNum((recentUncert[i] || 0) * 100, 2),
  }))

  // Per-action uncertainty
  const actionUncertainty = posteriorMeans.map((mean, i) => {
    const std = posteriorStds[i] || 0
    const uncert = safeNum(std * 4 * 100, 2)  // scale to %
    const confPct = safeNum(100 - uncert, 2)
    const lo = safeNum((mean - 1.96 * std) * 100, 3)
    const hi = safeNum((mean + 1.96 * std) * 100, 3)
    return {
      action: ACTION_LABELS_SHORT[i] || `A${i}`,
      mean: safeNum(mean * 100, 3),
      std: safeNum(std, 4),
      uncertainty: uncert,
      confPct: Math.max(0, confPct),
      ci_low: lo,
      ci_high: hi,
      width: safeNum(hi - lo, 3),
    }
  })

  // Radar data
  const radarData = actionUncertainty.map(d => ({
    subject: d.action,
    Confidence: Math.max(0, Math.min(100, d.confPct)),
    Uncertainty: Math.max(0, Math.min(100, d.uncertainty)),
  }))

  const hasData = posteriorMeans.length > 0 && posteriorMeans.some(v => v > 0)

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <SectionHeader
          title="Uncertainty & Confidence"
          subtitle="Bayesian uncertainty quantification — Beta posterior distributions and 95% CIs"
          icon={AlertCircle} color="#ff006e"
        />
        <button onClick={load} className="btn-cyber text-xs"><RefreshCw size={12} /></button>
      </div>

      {/* Summary KPIs */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard title="Model Confidence" value={safeNum(confidence * 100, 1)} suffix="%" icon={AlertCircle} color="#00d4ff" />
        <MetricCard title="Exploitation Rate" value={safeNum(exploitationRate * 100, 1)} suffix="%" icon={AlertCircle} color="#7c3aed" />
        <MetricCard title="Exploration Rate" value={safeNum(explorationRate * 100, 1)} suffix="%" icon={AlertCircle} color="#ffa500" />
        <MetricCard
          title="Best Action Belief"
          value={safeNum(Math.max(...posteriorMeans, 0) * 100, 2)}
          suffix="%"
          icon={AlertCircle}
          color="#00ff88"
          subtitle="Max posterior mean"
        />
      </div>

      {/* Confidence Gauges */}
      <div className="glass-card p-5">
        <div className="text-sm font-semibold text-gray-300 mb-5">Real-Time Confidence Gauges</div>
        <div className="flex flex-wrap justify-around gap-6">
          <ConfidenceGauge value={confidence} label="Model Confidence" color="#00d4ff" />
          <ConfidenceGauge value={exploitationRate} label="Exploitation" color="#7c3aed" />
          <ConfidenceGauge value={explorationRate} label="Exploration" color="#ffa500" />
          <ConfidenceGauge value={safeNum(Math.max(...posteriorMeans, 0), 4)} label="Best Action Belief" color="#00ff88" />
        </div>
      </div>

      {/* Confidence vs Uncertainty Over Time */}
      <div className="glass-card p-5">
        <div className="text-sm font-semibold text-gray-300 mb-4">Confidence vs Uncertainty Over Time</div>
        {confOverTime.length > 1 ? (
          <ResponsiveContainer width="100%" height={240}>
            <AreaChart data={confOverTime}>
              <defs>
                <linearGradient id="confGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#00d4ff" stopOpacity={0.3} />
                  <stop offset="95%" stopColor="#00d4ff" stopOpacity={0} />
                </linearGradient>
                <linearGradient id="uncertGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#ff006e" stopOpacity={0.3} />
                  <stop offset="95%" stopColor="#ff006e" stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(0,212,255,0.08)" />
              <XAxis dataKey="step" stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} />
              <YAxis stroke="#334155" tick={{ fill: '#64748b', fontSize: 11 }} unit="%" domain={[0, 100]} />
              <Tooltip content={<CyberTooltip />} />
              <Legend wrapperStyle={{ color: '#94a3b8', fontSize: 12 }} />
              <Area type="monotone" dataKey="confidence" stroke="#00d4ff" fill="url(#confGrad)" strokeWidth={2} dot={false} name="Confidence %" />
              <Area type="monotone" dataKey="uncertainty" stroke="#ff006e" fill="url(#uncertGrad)" strokeWidth={2} dot={false} name="Uncertainty %" />
            </AreaChart>
          </ResponsiveContainer>
        ) : (
          <div className="text-center text-gray-500 text-sm py-12">Run simulation steps to see confidence trends</div>
        )}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Per-Action Confidence Bars */}
        <div className="glass-card p-5">
          <div className="text-sm font-semibold text-gray-300 mb-4">Per-Action Confidence Profile</div>
          {hasData ? (
            <div className="space-y-3">
              {actionUncertainty.map((d, i) => {
                const color = d.confPct > 60 ? '#00ff88' : d.confPct > 30 ? '#ffa500' : '#ff006e'
                return (
                  <div key={i}>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="text-gray-400">{d.action}</span>
                      <div className="flex gap-3">
                        <span style={{ color }}>Conf: {d.confPct.toFixed(1)}%</span>
                        <span className="text-gray-500">σ={d.std}</span>
                        <span className="text-gray-600">E[θ]={d.mean}%</span>
                      </div>
                    </div>
                    <div className="h-2 rounded-full" style={{ background: 'rgba(255,255,255,0.05)' }}>
                      <div className="h-full rounded-full transition-all duration-700"
                        style={{ width: `${Math.min(d.confPct, 100)}%`, background: `linear-gradient(90deg, ${color}, ${color}88)`, boxShadow: `0 0 6px ${color}44` }}
                      />
                    </div>
                  </div>
                )
              })}
            </div>
          ) : (
            <div className="text-center text-gray-500 text-sm py-12">Run steps to compute uncertainty</div>
          )}
        </div>

        {/* Radar */}
        <div className="glass-card p-5">
          <div className="text-sm font-semibold text-gray-300 mb-4">Confidence Radar by Action</div>
          {radarData.length > 0 && hasData ? (
            <ResponsiveContainer width="100%" height={260}>
              <RadarChart data={radarData}>
                <PolarGrid stroke="rgba(0,212,255,0.15)" />
                <PolarAngleAxis dataKey="subject" tick={{ fill: '#64748b', fontSize: 10 }} />
                <PolarRadiusAxis angle={30} domain={[0, 100]} tick={{ fill: '#334155', fontSize: 9 }} />
                <Radar name="Confidence" dataKey="Confidence" stroke="#00d4ff" fill="#00d4ff" fillOpacity={0.2} />
                <Radar name="Uncertainty" dataKey="Uncertainty" stroke="#ff006e" fill="#ff006e" fillOpacity={0.15} />
                <Legend wrapperStyle={{ color: '#94a3b8', fontSize: 12 }} />
              </RadarChart>
            </ResponsiveContainer>
          ) : (
            <div className="text-center text-gray-500 text-sm py-12">Run steps to generate radar</div>
          )}
        </div>
      </div>

      {/* 95% CI Table */}
      {hasData && (
        <div className="glass-card p-5">
          <div className="text-sm font-semibold text-gray-300 mb-4">95% Confidence Intervals — All Actions</div>
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-white/5">
                {['Action','E[θ] Mean','Std Dev','95% CI Low','95% CI High','Width','Confidence'].map(h => (
                  <th key={h} className="text-left py-2 px-3 text-gray-500">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {actionUncertainty.map((d, i) => {
                const color = d.confPct > 60 ? '#00ff88' : d.confPct > 30 ? '#ffa500' : '#ff006e'
                return (
                  <tr key={i} className="border-b border-white/3 hover:bg-white/2">
                    <td className="py-2 px-3 text-gray-300 font-medium">{d.action}</td>
                    <td className="py-2 px-3 text-cyan-400">{d.mean}%</td>
                    <td className="py-2 px-3 text-gray-400">{d.std}</td>
                    <td className="py-2 px-3 text-red-400">{d.ci_low}%</td>
                    <td className="py-2 px-3 text-green-400">{d.ci_high}%</td>
                    <td className="py-2 px-3 text-gray-400">{d.width}</td>
                    <td className="py-2 px-3 font-bold" style={{ color }}>{d.confPct.toFixed(1)}%</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}

      {/* Bayesian Framework */}
      <div className="glass-card p-5" style={{ borderColor: 'rgba(255,0,110,0.2)' }}>
        <div className="text-sm font-semibold text-gray-300 mb-3">Bayesian Uncertainty Framework</div>
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 text-xs text-gray-400">
          {[
            { title: 'Beta Prior: Beta(1,1)', color: '#00d4ff',
              text: 'Each action starts with a uniform Beta(α=1, β=1) prior — equal belief in all price points. As rewards accumulate, the posterior concentrates around the true expected reward.' },
            { title: 'Posterior Update', color: '#7c3aed',
              text: 'After observing reward r: α += normalize(r), β += 1 − normalize(r). The posterior Beta(α, β) has mean α/(α+β) and narrows as more data is collected.' },
            { title: 'Exploration via Uncertainty', color: '#ff006e',
              text: 'Actions with high posterior variance (wide CI) are sampled more often by Thompson Sampling — naturally balancing exploration and exploitation without hyperparameter tuning.' },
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
