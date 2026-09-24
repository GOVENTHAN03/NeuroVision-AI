/**
 * Frontend-only mock layer.
 * The backend is intentionally NOT integrated — swap these seeds and the
 * Workspace callbacks with your own API calls when you wire the backend in.
 */
import { simulateFinding } from "./inference";
import { MODEL_BY_KEY } from "./models";
import type { FindingDTO, FindingStatus, StudyDTO, UserDTO } from "./types";

const USER_KEY = "nv_user";

export const DEMO_EMAIL = "demo@neurovision.ai";
export const DEMO_PASSWORD = "neurovision!24";
export const DEMO_USER: UserDTO = {
  name: "Dr. Ada Whitfield",
  email: DEMO_EMAIL,
  role: "radiologist",
};

/* ── local user session (localStorage only) ── */
export function saveUser(u: UserDTO) {
  if (typeof window === "undefined") return;
  localStorage.setItem(USER_KEY, JSON.stringify(u));
}
export function loadUser(): UserDTO | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = localStorage.getItem(USER_KEY);
    return raw ? (JSON.parse(raw) as UserDTO) : null;
  } catch {
    return null;
  }
}
export function clearUser() {
  if (typeof window === "undefined") return;
  localStorage.removeItem(USER_KEY);
}

/* ── seed studies ── */
const now = Date.now();
const daysAgo = (d: number) => new Date(now - d * 86400000).toISOString();

export const SEED_STUDIES: StudyDTO[] = [
  {
    id: "study-88412",
    code: "NV-88412",
    patientName: "A. Okafor",
    age: 54,
    sex: "M",
    modality: "MRI T1w · Brain",
    description: "Contrast-enhanced axial brain MRI, 128 slices @ 1.0 mm.",
    seed: 88412,
    slices: 128,
    createdAt: daysAgo(2),
  },
  {
    id: "study-77103",
    code: "NV-77103",
    patientName: "M. Reyes",
    age: 61,
    sex: "F",
    modality: "MRI T1w · Brain",
    description: "Follow-up volumetric MRI, axial acquisition 1.2 mm.",
    seed: 77103,
    slices: 128,
    createdAt: daysAgo(1),
  },
  {
    id: "study-91527",
    code: "NV-91527",
    patientName: "L. Chen",
    age: 47,
    sex: "M",
    modality: "MRI T2w · Brain",
    description: "Screening MRI after episodic headache, 128 slices.",
    seed: 91527,
    slices: 128,
    createdAt: daysAgo(0),
  },
];

/* ── seed findings (deterministic, generated locally) ── */
function makeFinding(
  id: string,
  studyId: string,
  modelKey: string,
  status: FindingStatus,
  extra?: { validatedByName?: string; note?: string }
): FindingDTO {
  const study = SEED_STUDIES.find((s) => s.id === studyId);
  const model = MODEL_BY_KEY[modelKey];
  const r = simulateFinding(study?.seed ?? 1, model);
  return {
    id,
    studyId,
    modelKey,
    primaryFinding: r.primaryFinding,
    region: r.region,
    certainty: r.certainty,
    probabilities: r.probabilities,
    lesionVolumeCm3: r.lesionVolumeCm3,
    maxDiameterMm: r.maxDiameterMm,
    metrics: r.metrics ?? null,
    status,
    validatedByName: extra?.validatedByName ?? null,
    note: extra?.note ?? null,
    createdAt: daysAgo(0.5),
    validatedAt: extra?.validatedByName ? daysAgo(0.2) : null,
  };
}

export const SEED_FINDINGS: FindingDTO[] = [
  makeFinding("f-seed-2", "study-77103", "swin_unetr", "pending"),
  makeFinding("f-seed-1", "study-88412", "resnet50", "approved", {
    validatedByName: "Dr. Ada Whitfield",
    note: "Agrees with radiologist read.",
  }),
];

/* ── local mutation helpers (replace with API calls later) ── */
export function createLocalFinding(
  study: StudyDTO,
  modelKey: string
): FindingDTO {
  const model = MODEL_BY_KEY[modelKey];
  const r = simulateFinding(study.seed, model);
  return {
    id: `f-${Date.now().toString(36)}-${Math.floor(Math.random() * 1e4)}`,
    studyId: study.id,
    modelKey,
    primaryFinding: r.primaryFinding,
    region: r.region,
    certainty: r.certainty,
    probabilities: r.probabilities,
    lesionVolumeCm3: r.lesionVolumeCm3,
    maxDiameterMm: r.maxDiameterMm,
    metrics: r.metrics ?? null,
    status: "pending",
    validatedByName: null,
    note: null,
    createdAt: new Date().toISOString(),
    validatedAt: null,
  };
}

export function createLocalStudy(data: {
  patientName: string;
  age: number;
  sex: string;
  modality: string;
}): StudyDTO {
  const n = 10000 + Math.floor(Math.random() * 89999);
  return {
    id: `study-${Date.now().toString(36)}`,
    code: `NV-${n}`,
    patientName: data.patientName,
    age: data.age,
    sex: data.sex,
    modality: data.modality,
    description: "Locally staged volumetric study, 128 slices.",
    seed: n,
    slices: 128,
    createdAt: new Date().toISOString(),
  };
}
