/**
 * Client typé pour l'API FastAPI de maintenance prédictive.
 * Base URL configurable via NEXT_PUBLIC_API_URL (par défaut localhost:8000).
 */

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type MachineType = "CNC" | "Pump" | "Compressor" | "Robotic Arm";
export type OperatingMode = "idle" | "normal" | "peak";
export type RiskLevel = "LOW" | "MODERATE" | "ELEVATED" | "CRITICAL";

export interface SensorReading {
  vibration_rms: number;
  temperature_motor: number;
  current_phase_avg: number;
  pressure_level: number;
  rpm: number;
  hours_since_maintenance: number;
  ambient_temp: number;
  machine_type: MachineType;
  operating_mode: OperatingMode;
}

export interface PredictionResponse {
  failure_probability: number;
  failure_prediction: 0 | 1;
  risk_level: RiskLevel;
  threshold: number;
  model_name: string;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_name: string;
}

export interface ModelInfoResponse {
  model_name: string;
  task: string;
  target: string;
  features: { numeric: string[]; categorical: string[] };
  best_metrics: Record<string, number>;
  optimal_threshold?: number;
  metrics_at_optimal_threshold?: Record<string, number>;
  tuning?: {
    best_params: Record<string, string | number>;
    n_iter: number;
    best_cv_f1: number;
    best_cv_f1_std: number;
  };
}

export interface ExplainResponse {
  method: string;
  top_features: Array<{ feature: string; mean_abs_shap: number }>;
}

class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new ApiError(res.status, text || res.statusText);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<HealthResponse>("/health"),
  modelInfo: () => request<ModelInfoResponse>("/model-info"),
  explain: () => request<ExplainResponse>("/explain"),
  predict: (reading: SensorReading) =>
    request<PredictionResponse>("/predict", {
      method: "POST",
      body: JSON.stringify(reading),
    }),
};

export { ApiError, API_URL };
