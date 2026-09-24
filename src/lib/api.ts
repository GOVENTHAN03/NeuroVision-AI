/**
 * API client for NeuroVision AI FastAPI backend.
 * Replaces the mock layer with real HTTP calls to /api/v1/*.
 */

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

/* ── Token management ─────────────────────────────────── */

const TOKEN_KEY = "nv_access_token";
const REFRESH_KEY = "nv_refresh_token";

export function getToken(): string | null {
  if (typeof window === "undefined") return null;
  return localStorage.getItem(TOKEN_KEY);
}

export function getRefreshToken(): string | null {
  if (typeof window === "undefined") return null;
  return localStorage.getItem(REFRESH_KEY);
}

export function setTokens(access: string, refresh: string) {
  localStorage.setItem(TOKEN_KEY, access);
  localStorage.setItem(REFRESH_KEY, refresh);
}

export function clearTokens() {
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(REFRESH_KEY);
}

/* ── Core fetch wrapper ───────────────────────────────── */

async function apiFetch<T = unknown>(
  path: string,
  options: RequestInit = {}
): Promise<T> {
  const token = getToken();
  const headers: Record<string, string> = {
    ...(options.headers as Record<string, string> || {}),
  };

  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }

  // Don't set Content-Type for FormData (browser sets boundary automatically)
  if (!(options.body instanceof FormData) && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }

  const res = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
  });

  if (res.status === 401) {
    // Try refresh
    const refreshed = await tryRefreshToken();
    if (refreshed) {
      headers["Authorization"] = `Bearer ${getToken()}`;
      const retry = await fetch(`${API_BASE}${path}`, { ...options, headers });
      if (!retry.ok) {
        const err = await retry.json().catch(() => ({ detail: "Request failed" }));
        throw new ApiError(retry.status, err.detail || "Request failed");
      }
      return retry.json() as Promise<T>;
    }
    clearTokens();
    if (typeof window !== "undefined") {
      window.location.href = "/login";
    }
    throw new ApiError(401, "Session expired");
  }

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new ApiError(res.status, err.detail || `HTTP ${res.status}`);
  }

  // Handle empty responses
  const text = await res.text();
  if (!text) return {} as T;
  return JSON.parse(text) as T;
}

async function tryRefreshToken(): Promise<boolean> {
  const refreshToken = getRefreshToken();
  if (!refreshToken) return false;
  try {
    const res = await fetch(`${API_BASE}/api/v1/auth/refresh`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ refresh_token: refreshToken }),
    });
    if (!res.ok) return false;
    const data = await res.json();
    setTokens(data.access_token, data.refresh_token || refreshToken);
    return true;
  } catch {
    return false;
  }
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
    this.name = "ApiError";
  }
}

/* ── Response types ───────────────────────────────────── */

export interface TokenResponse {
  access_token: string;
  refresh_token: string;
  token_type: string;
}

export interface DoctorResponse {
  id: number;
  full_name: string;
  email: string;
  license_number: string | null;
  role: string;
  created_at: string;
}

export interface StudyResponse {
  id: number;
  patient_id: number;
  doctor_id: number;
  image_path: string;
  modality: string;
  status: string;
  upload_date: string | null;
}

export interface StudyListResponse {
  data: StudyResponse[];
  total: number;
  page: number;
  page_size: number;
}

export interface AnalysisResponse {
  id: number;
  study_id: number;
  model_name: string;
  model_version: string;
  predicted_class: string;
  confidence_score: number;
  confidence_tier: string;
  raw_probabilities: Record<string, number>;
  gradcam_path: string | null;
  inference_time_ms: number | null;
  created_at: string | null;
}

export interface ReviewResponse {
  id: number;
  study_id: number;
  doctor_id: number;
  status: string;
  notes: string | null;
  final_diagnosis: string | null;
  created_at: string | null;
  updated_at: string | null;
}

export interface ReportContent {
  study_id: number;
  patient_id: number;
  modality: string;
  ai_prediction: string;
  confidence_score: number;
  confidence_tier: string;
  doctor_notes: string | null;
  final_diagnosis: string | null;
}

export interface AbstentionMetrics {
  status: string;
  total_analyses: number;
  abstained_count: number;
  reportable_count: number;
  abstention_rate_pct: number;
  reportable_rate_pct: number;
  breakdown: {
    ABSTAINED_LOW_CONFIDENCE: number;
    ABSTAINED_INVALID_INPUT: number;
    ABSTAINED_IMPLAUSIBLE_FINDING: number;
    ABSTAINED_AMBIGUOUS: number;
  };
  audit_policy?: string;
  note?: string;
}

/* ── Auth API ─────────────────────────────────────────── */

export async function login(email: string, password: string): Promise<TokenResponse> {
  const res = await fetch(`${API_BASE}/api/v1/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Login failed" }));
    throw new ApiError(res.status, err.detail || "Login failed");
  }
  const data: TokenResponse = await res.json();
  setTokens(data.access_token, data.refresh_token);
  return data;
}

export async function register(
  full_name: string,
  email: string,
  password: string,
  license_number?: string
): Promise<DoctorResponse> {
  const res = await fetch(`${API_BASE}/api/v1/auth/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ full_name, email, password, license_number }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Registration failed" }));
    throw new ApiError(res.status, err.detail || "Registration failed");
  }
  return res.json();
}

export async function getMe(): Promise<DoctorResponse> {
  return apiFetch<DoctorResponse>("/api/v1/auth/me");
}

/* ── Studies API ──────────────────────────────────────── */

export async function listStudies(
  skip = 0,
  limit = 100,
  status?: string
): Promise<StudyListResponse> {
  const params = new URLSearchParams({ skip: String(skip), limit: String(limit) });
  if (status) params.set("status", status);
  return apiFetch<StudyListResponse>(`/api/v1/studies?${params}`);
}

export async function getStudy(id: number): Promise<StudyResponse> {
  return apiFetch<StudyResponse>(`/api/v1/studies/${id}`);
}

export async function createStudy(
  patientCode: string,
  modality: string,
  file: File
): Promise<StudyResponse> {
  const form = new FormData();
  form.append("patient_code", patientCode);
  form.append("modality", modality);
  form.append("file", file);
  return apiFetch<StudyResponse>("/api/v1/studies", {
    method: "POST",
    body: form,
  });
}

export function getStudyImageUrl(id: number): string {
  return `${API_BASE}/api/v1/studies/${id}/image`;
}

/* ── Analysis API ─────────────────────────────────────── */

export async function runAnalysis(
  studyId: number,
  modelName?: string
): Promise<AnalysisResponse> {
  return apiFetch<AnalysisResponse>(`/api/v1/studies/${studyId}/analyze`, {
    method: "POST",
    body: JSON.stringify({ model_name: modelName || null }),
  });
}

export async function getAnalysis(studyId: number): Promise<AnalysisResponse> {
  return apiFetch<AnalysisResponse>(`/api/v1/studies/${studyId}/analysis`);
}

export function getGradcamUrl(studyId: number): string {
  return `${API_BASE}/api/v1/studies/${studyId}/gradcam`;
}

/* ── Review API ───────────────────────────────────────── */

export async function getReview(studyId: number): Promise<ReviewResponse> {
  return apiFetch<ReviewResponse>(`/api/v1/studies/${studyId}/review`);
}

export async function updateReview(
  studyId: number,
  data: { notes?: string; final_diagnosis?: string }
): Promise<ReviewResponse> {
  return apiFetch<ReviewResponse>(`/api/v1/studies/${studyId}/review`, {
    method: "PATCH",
    body: JSON.stringify(data),
  });
}

export async function approveReview(
  studyId: number,
  data: { final_diagnosis: string; notes?: string }
): Promise<ReviewResponse> {
  return apiFetch<ReviewResponse>(`/api/v1/studies/${studyId}/approve`, {
    method: "POST",
    body: JSON.stringify(data),
  });
}

/* ── Reports API ──────────────────────────────────────── */

export async function getReportContent(studyId: number): Promise<ReportContent> {
  return apiFetch<ReportContent>(`/api/v1/studies/${studyId}/report`);
}

export function getReportDownloadUrl(studyId: number): string {
  return `${API_BASE}/api/v1/studies/${studyId}/report/download`;
}

/* ── Metrics API ──────────────────────────────────────── */

export async function getAbstentionMetrics(): Promise<AbstentionMetrics> {
  return apiFetch<AbstentionMetrics>("/api/v1/metrics/abstention-rate");
}
