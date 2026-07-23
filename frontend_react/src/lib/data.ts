// ── NeuroVision AI — clinical data layer ────────────────────────────────────

export type Modality = "MRI" | "CT" | "XR";
export type Task = "classification" | "segmentation";
export type ScanStatus = "anomaly" | "review" | "normal" | "queued";
export type Severity = "high" | "mod" | "low";

export interface ScanRow {
  id: string;
  name: string;
  modality: Modality;
  finding: string;
  confidence: number | null; // 0–1
  status: ScanStatus;
  date: string;
}

export interface Probability {
  label: string;
  value: number; // 0–1
  level: Severity;
}

export interface AnalysisResult {
  model: string;
  modelParams: string;
  accuracy: number;
  task: Task;
  modality: Modality;
  primaryFinding: string;
  certainty: number;
  region: string;
  severity: Severity;
  probabilities: Probability[];
  lesionVolume: number;
  maxDiameter: number;
  dice?: number;
  hd95?: number;
  inferenceMs: number;
}

export interface FoundationModel {
  id: string;
  label: string;
  params: string;
  trainedOn: string;
  foundation: boolean;
  accuracy: number;
}

export const MODALITY_LABEL: Record<Modality, string> = {
  MRI: "MRI · 3T",
  CT: "CT · Helical",
  XR: "X-Ray · DRR",
};

export const MODALITY_IMAGE: Record<Modality, string> = {
  MRI: "/images/brain-mri.png",
  CT: "/images/chest-ct.png",
  XR: "/images/chest-xray.png",
};

export const MODALITY_SLICES: Record<Modality, number> = { MRI: 128, CT: 96, XR: 1 };

export const MODEL_ZOO: Record<Modality, FoundationModel[]> = {
  MRI: [
    { id: "swin-unetr", label: "SwinUNETR", params: "62.1M", trainedOn: "BraTS 2023 · 1,251 studies", foundation: true, accuracy: 99.92 },
    { id: "vit-b16", label: "ViT-B/16", params: "86.6M", trainedOn: "RadImageNet MRI · 1.35M images", foundation: true, accuracy: 98.31 },
    { id: "resnet50", label: "ResNet-50", params: "25.6M", trainedOn: "fastMRI + in-house 84k", foundation: false, accuracy: 97.12 },
  ],
  CT: [
    { id: "nnu-net", label: "nnU-Net v2", params: "31.2M", trainedOn: "LIDC-IDRI · 2,618 CTs", foundation: true, accuracy: 99.41 },
    { id: "segresnet", label: "SegResNet", params: "4.7M", trainedOn: "StructSeg + in-house 12k", foundation: false, accuracy: 98.02 },
    { id: "resnet101-3d", label: "3D ResNet-101", params: "85.2M", trainedOn: "RadImageNet CT · 1.5M images", foundation: true, accuracy: 97.55 },
  ],
  XR: [
    { id: "chexnet", label: "CheXNet-121", params: "8.0M", trainedOn: "ChestX-ray14 · 112k films", foundation: true, accuracy: 98.71 },
    { id: "densenet121", label: "DenseNet-121", params: "8.0M", trainedOn: "MIMIC-CXR · 377k films", foundation: false, accuracy: 97.9 },
    { id: "effnet-b0", label: "EfficientNet-B0", params: "5.3M", trainedOn: "CheXpert · 224k films", foundation: false, accuracy: 96.4 },
  ],
};

export const ACTIVE_PIPELINES = [
  { name: "SwinUNETR", target: "Brain Tumor Seg", device: "CUDA:0", vram: 68, callsPerMin: 42, status: "ACTIVE" as const },
  { name: "CheXNet-121", target: "CXR Pathology ×14", device: "CUDA:1", vram: 34, callsPerMin: 128, status: "ACTIVE" as const },
  { name: "nnU-Net v2", target: "Chest CT Nodules", device: "CUDA:2", vram: 51, callsPerMin: 23, status: "ACTIVE" as const },
  { name: "MONAI Label", target: "Active Learning", device: "CUDA:0", vram: 22, callsPerMin: 7, status: "IDLE" as const },
];

// Region-of-interest geometry (%) for each modality's displayed study image
export const ROI: Record<Modality, { top: number; left: number; width: number; height: number }> = {
  MRI: { top: 17, left: 55, width: 26, height: 25 },
  CT: { top: 38, left: 29, width: 13, height: 14 },
  XR: { top: 37, left: 27, width: 21, height: 22 },
};

export const SEED_SCANS: ScanRow[] = [
  { id: "PT-8412", name: "Anonymous-8412", modality: "MRI", finding: "Ring-enhancing lesion — right frontal lobe", confidence: 0.942, status: "anomaly", date: "Today · 09:41" },
  { id: "PT-1055", name: "Anonymous-1055", modality: "XR", finding: "RML consolidation — suspected pneumonia", confidence: 0.913, status: "anomaly", date: "Today · 08:17" },
  { id: "PT-3921", name: "Anonymous-3921", modality: "CT", finding: "Spiculated pulmonary nodule (8mm)", confidence: 0.876, status: "review", date: "Today · 07:52" },
  { id: "PT-7748", name: "Anonymous-7748", modality: "MRI", finding: "No acute intracranial abnormality", confidence: 0.991, status: "normal", date: "Yesterday · 21:03" },
  { id: "PT-2287", name: "Anonymous-2287", modality: "CT", finding: "Chronic small-vessel ischemia", confidence: 0.824, status: "review", date: "Yesterday · 18:44" },
  { id: "PT-6612", name: "Anonymous-6612", modality: "MRI", finding: "Extra-axial mass — meningioma likely", confidence: 0.899, status: "anomaly", date: "Feb 17 · 16:22" },
  { id: "PT-9340", name: "Anonymous-9340", modality: "XR", finding: "No acute cardiopulmonary process", confidence: 0.988, status: "normal", date: "Feb 17 · 11:30" },
  { id: "PT-4119", name: "Anonymous-4119", modality: "CT", finding: "Hepatic steatosis, mild", confidence: 0.765, status: "review", date: "Feb 16 · 15:08" },
];

// ── Deterministic result synthesis ──────────────────────────────────────────

function hashSeed(s: string): number {
  let h = 7;
  for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) >>> 0;
  return h;
}
const clamp = (v: number, min: number, max: number) => Math.min(max, Math.max(min, v));

const BASE: Record<Modality, Omit<AnalysisResult, "model" | "modelParams" | "accuracy" | "task" | "modality" | "inferenceMs">> = {
  MRI: {
    primaryFinding: "Ring-enhancing lesion — Glioblastoma (WHO Grade 4)",
    certainty: 0.964,
    region: "Right frontal lobe, periventricular white matter",
    severity: "high",
    probabilities: [
      { label: "Glioblastoma (WHO IV)", value: 0.94, level: "high" },
      { label: "Primary CNS Lymphoma", value: 0.41, level: "mod" },
      { label: "Metastatic Deposit", value: 0.33, level: "mod" },
      { label: "Atypical Meningioma", value: 0.12, level: "low" },
      { label: "Cerebral Abscess", value: 0.07, level: "low" },
    ],
    lesionVolume: 34.2,
    maxDiameter: 42.8,
  },
  CT: {
    primaryFinding: "Spiculated pulmonary nodule — suspicious for adenocarcinoma",
    certainty: 0.881,
    region: "Right upper lobe, segment 3 (LIDC grade 4)",
    severity: "high",
    probabilities: [
      { label: "Adenocarcinoma", value: 0.88, level: "high" },
      { label: "Granulomatous Disease", value: 0.52, level: "mod" },
      { label: "Pulmonary Hamartoma", value: 0.21, level: "low" },
      { label: "Fibrotic Scar Tissue", value: 0.14, level: "low" },
    ],
    lesionVolume: 12.6,
    maxDiameter: 18.4,
  },
  XR: {
    primaryFinding: "Right mid-lung consolidation — community-acquired pneumonia",
    certainty: 0.912,
    region: "Right middle lobe, air-space opacification",
    severity: "mod",
    probabilities: [
      { label: "Bacterial Pneumonia", value: 0.91, level: "high" },
      { label: "Lobar Atelectasis", value: 0.37, level: "mod" },
      { label: "Pulmonary Tuberculosis", value: 0.19, level: "low" },
      { label: "Neoplastic Infiltrate", value: 0.08, level: "low" },
    ],
    lesionVolume: 61.3,
    maxDiameter: 55.2,
  },
};

export function modelById(modality: Modality, id: string): FoundationModel {
  return MODEL_ZOO[modality].find((m) => m.id === id) ?? MODEL_ZOO[modality][0];
}

export function buildResult(modality: Modality, task: Task, modelId: string, seedId = "STUDY"): AnalysisResult {
  const model = modelById(modality, modelId);
  const base = BASE[modality];
  const h = hashSeed(seedId + modelId);
  const jit = (v: number, span: number) => v * (1 + (((h % 1000) / 1000 - 0.5) * span));
  const probabilities = base.probabilities.map((p, i) => ({
    ...p,
    value: clamp(p.value + (((h >> (i + 2)) % 11) - 5) / 250, 0.02, 0.99),
  }));
  return {
    ...base,
    model: model.label,
    modelParams: model.params,
    accuracy: model.accuracy,
    modality,
    task,
    probabilities,
    lesionVolume: +jit(base.lesionVolume, 0.08).toFixed(1),
    maxDiameter: +jit(base.maxDiameter, 0.06).toFixed(1),
    dice: task === "segmentation" ? +(0.91 + ((h % 60) / 1000)).toFixed(2) : undefined,
    hd95: task === "segmentation" ? +(2.4 + ((h % 30) / 10)).toFixed(1) : undefined,
    inferenceMs: 1040 + (h % 900),
  };
}
