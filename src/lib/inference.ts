import type { AiModel } from "./models";
import { DEFAULT_REGIONS } from "./models";
import { pick, seededRng, titleCase } from "./rng";

const NORMAL_WORDS = [
  "normal",
  "healthy",
  "negative",
  "background",
  "real",
  "none",
];

export interface SimResult {
  primaryFinding: string;
  region: string;
  certainty: number;
  probabilities: Record<string, number>;
  lesionVolumeCm3: number;
  maxDiameterMm: number;
  metrics?: Record<string, string>;
}

/**
 * Deterministic inference simulation: the same study + model always
 * yields the identical result, so repeated runs are reproducible.
 */
export function simulateFinding(
  studySeed: number,
  model: AiModel
): SimResult {
  const rng = seededRng(`nv::${studySeed}::${model.key}`);

  // ── Generative / geometry pipelines report fidelity metrics, not classes ──
  if (model.task === "generation" || model.task === "geometry") {
    const metricRows: Record<string, string> = {};
    for (const m of model.metrics ?? []) {
      if (m.startsWith("PSNR")) metricRows[m] = `${(26.4 + rng() * 7.8).toFixed(1)} dB`;
      else if (m.startsWith("SSIM")) metricRows[m] = (0.86 + rng() * 0.115).toFixed(3);
      else if (m.startsWith("FID")) metricRows[m] = (6 + rng() * 22).toFixed(1);
      else if (m.startsWith("LPIPS")) metricRows[m] = (0.031 + rng() * 0.082).toFixed(3);
      else if (m.startsWith("CD")) metricRows[m] = `${(0.8 + rng() * 3.6).toFixed(2)} mm`;
      else if (m.startsWith("Chamfer")) metricRows[m] = `${(1.1 + rng() * 3.4).toFixed(2)} mm`;
      else if (m.startsWith("Grid")) metricRows[m] = "128 × 128 × 128";
      else if (m.startsWith("Surface")) metricRows[m] = `${(0.4 + rng() * 2.2).toFixed(2)} mm`;
      else if (m.startsWith("Voxel")) metricRows[m] = `${(31 + rng() * 24).toFixed(1)} %`;
      else if (m.startsWith("Inference")) metricRows[m] = `${(1.2 + rng() * 4.8).toFixed(1)} s`;
      else metricRows[m] = "—";
    }
    const primary =
      model.key === "gan_superresolution"
        ? "Super-resolved volume · 4× isotropic"
        : model.key === "mesh_voxelization"
          ? "Voxelization complete · 128³ grid"
          : model.key === "deepvoxels"
            ? "Novel view synthesized · 120° azimuth"
            : "Synthesis complete";
    return {
      primaryFinding: primary,
      region: "Volumetric pipeline",
      certainty: Math.min(0.995, metricRows["SSIM"] ? parseFloat(metricRows["SSIM"]) + 0.02 : 0.93),
      probabilities: {},
      lesionVolumeCm3: 0,
      maxDiameterMm: 0,
      metrics: metricRows,
    };
  }

  // ── Classification / segmentation / detection ──
  const classes = model.classes;
  const interesting = classes.filter(
    (c) => !NORMAL_WORDS.includes(c.toLowerCase())
  );
  const abnormal = interesting.length > 0 && rng() < 0.74;
  const pool = abnormal ? interesting : classes;
  const primary = pick(rng, pool);
  const isNormal = NORMAL_WORDS.includes(primary.toLowerCase());

  const raw: Record<string, number> = {};
  for (const c of classes) {
    if (isNormal) raw[c] = 0.015 + rng() * 0.09;
    else raw[c] = c === primary ? 0.58 + rng() * 0.39 : 0.006 + rng() * 0.085;
  }
  const sum = Object.values(raw).reduce((a, b) => a + b, 0);
  const probabilities: Record<string, number> = {};
  for (const c of classes) probabilities[c] = Number((raw[c] / sum).toFixed(4));

  const certainty = probabilities[primary];
  const regions = model.regions ?? DEFAULT_REGIONS;
  const region = isNormal ? "Whole field of view" : pick(rng, regions);
  const lesionVolumeCm3 = isNormal ? 0 : Math.round((0.5 + rng() * 16.4) * 10) / 10;
  const maxDiameterMm = isNormal ? 0 : Math.round(9 + rng() * 43);
  const primaryFinding = isNormal
    ? `No significant abnormality — ${titleCase(primary)}`
    : titleCase(primary);

  return {
    primaryFinding,
    region,
    certainty,
    probabilities,
    lesionVolumeCm3,
    maxDiameterMm,
  };
}
