import axios from 'axios';

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000/api/v1';

const client = axios.create({
  baseURL: API_URL,
  timeout: 30000,
  headers: { 'Content-Type': 'application/json' },
});

// ─── Request interceptor: attach API key ────────────────────────────────────
client.interceptors.request.use((config) => {
  const apiKey = localStorage.getItem('buddhi_api_key') || import.meta.env.VITE_API_KEY || '';
  if (apiKey) {
    config.headers['X-API-Key'] = apiKey;
  }
  return config;
});

// ─── Response interceptor: handle errors ────────────────────────────────────
client.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.response?.status === 401) {
      alert('Unauthorized — please check your API key.');
    } else if (error.response?.status === 500) {
      console.error('Server error:', error.response.data);
    }
    return Promise.reject(error);
  }
);

// ─── API Functions ──────────────────────────────────────────────────────────

export const startSimulation = (payload) =>
  client.post('/simulate/', payload).then((r) => r.data);

export const getSimulation = (id) =>
  client.get(`/simulate/${id}`).then((r) => r.data);

export const listSimulations = () =>
  client.get('/simulate/').then((r) => r.data);

export const getAgents = (simulationId) =>
  client.get(`/agents/${simulationId}`).then((r) => r.data);

export const getBenchmark = (domain = '') =>
  client.get(`/benchmark/leaderboard${domain ? `?domain=${domain}` : ''}`).then((r) => r.data);

export const scoreSimulation = (id, actualOutcome) =>
  client.post(`/benchmark/${id}/score`, { actual_outcome: actualOutcome }).then((r) => r.data);

export const injectMessage = (payload) =>
  client.post('/inject/', payload).then((r) => r.data);

export const analyzeRouter = (payload) =>
  client.post('/simulate/router/analyze', payload).then((r) => r.data);

export default client;
