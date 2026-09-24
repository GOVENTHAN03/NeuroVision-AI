export const dynamic = "force-dynamic";

/** Liveness probe only — the backend is intentionally not integrated yet. */
export function GET() {
  return Response.json({ ok: true, mode: "frontend-only" });
}
