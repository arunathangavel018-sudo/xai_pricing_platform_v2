import axios from 'axios'

const API_BASE = 'http://localhost:8000'

const api = axios.create({
  baseURL: API_BASE,
  timeout: 30000,
  headers: { 'Content-Type': 'application/json' },
})

// Response interceptor
api.interceptors.response.use(
  res => res.data,
  err => {
    console.error('API Error:', err.message)
    return Promise.reject(err)
  }
)

export const apiService = {
  // Health
  health: () => api.get('/health'),

  // Dashboard
  getDashboard: () => api.get('/api/dashboard'),
  getExecutiveSummary: () => api.get('/api/dashboard/executive'),
  getRLMetrics: () => api.get('/api/dashboard/rl-metrics'),
  getExplainability: () => api.get('/api/dashboard/explainability'),
  getUncertainty: () => api.get('/api/dashboard/uncertainty'),
  getMarketIntelligence: () => api.get('/api/dashboard/market'),

  // Simulation
  runStep: (productId = 'P001', algorithm = 'thompson_sampling') =>
    api.post('/api/simulation/step', { product_id: productId, algorithm }),
  runSimulation: (nSteps = 50, productId = 'P001', algorithm = 'thompson_sampling') =>
    api.post('/api/simulation/run', { n_steps: nSteps, product_id: productId, algorithm }),
  runComparison: (nSteps = 100, productId = 'P001') =>
    api.post(`/api/simulation/compare?n_steps=${nSteps}&product_id=${productId}`),
  resetSimulation: () => api.post('/api/simulation/reset'),

  // Products
  getProducts: () => api.get('/api/products'),
  getProductHistory: (productId, limit = 50) =>
    api.get(`/api/products/${productId}/history?limit=${limit}`),
  getProductDashboard: (productId) =>
    api.get(`/api/dashboard/product/${productId}`),

  // Bandits
  getBanditStats: () => api.get('/api/bandits/stats'),
  getThompsonPosterior: () => api.get('/api/bandits/thompson/posterior'),

  // Analytics
  getRevenueTrend: (limit = 100) => api.get(`/api/analytics/revenue-trend?limit=${limit}`),
  getPriceHistory: (productId = 'P001', limit = 50) =>
    api.get(`/api/analytics/price-history?product_id=${productId}&limit=${limit}`),
  getModelMetrics: () => api.get('/api/analytics/model-metrics'),

  // Settings
  getRewardWeights: () => api.get('/api/settings/reward-weights'),
  updateRewardWeights: (weights) => api.put('/api/settings/reward-weights', weights),
}

export default apiService
