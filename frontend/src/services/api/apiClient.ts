import { useAuthStore } from "../../store/authStore";

const API_BASE = "http://127.0.0.1:8000/api/v1";

class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
    this.name = "ApiError";
  }
}

async function fetchWithAuth(endpoint: string, options: RequestInit = {}) {
  const token = useAuthStore.getState().token;
  
  const headers = new Headers(options.headers);
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (!(options.body instanceof FormData)) {
    headers.set("Content-Type", "application/json");
  }

  const response = await fetch(`${API_BASE}${endpoint}`, {
    ...options,
    headers,
  });

  if (!response.ok) {
    // Handle 401 Unauthorized globally
    if (response.status === 401) {
      useAuthStore.getState().logout();
    }
    
    let message = "An error occurred";
    try {
      const data = await response.json();
      message = data.detail || message;
    } catch (e) {
      // Not JSON
    }
    throw new ApiError(response.status, message);
  }

  return response.json();
}

export const api = {
  get: (endpoint: string) => fetchWithAuth(endpoint),
  post: (endpoint: string, body: any) => fetchWithAuth(endpoint, {
    method: "POST",
    body: body instanceof FormData ? body : JSON.stringify(body)
  }),
  patch: (endpoint: string, body: any) => fetchWithAuth(endpoint, {
    method: "PATCH",
    body: JSON.stringify(body)
  })
};
