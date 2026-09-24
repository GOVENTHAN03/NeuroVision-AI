export type ModelTask =
  | "segmentation"
  | "classification"
  | "detection"
  | "generation"
  | "geometry";

export interface AiModel {
  key: string;
  name: string;
  framework: string;
  inputType: "3d-volume" | "2d-image";
  inputLabel: string;
  task: ModelTask;
  taskLabel: string;
  description: string;
  /** Output classes for classification / segmentation / detection heads. Empty for generative & geometry pipelines. */
  classes: string[];
  /** Fidelity metrics reported by generative / geometry pipelines. */
  metrics?: string[];
  regions?: string[];
}

const BRAIN_REGIONS = [
  "left frontal lobe",
  "right frontal lobe",
  "left temporal lobe",
  "right temporal lobe",
  "left parietal lobe",
  "right parietal lobe",
  "left occipital lobe",
  "bilateral frontal",
  "corpus callosum",
  "cerebellar hemisphere",
];

const CHEST_REGIONS = [
  "left lower lung field",
  "right upper lung field",
  "left costophrenic angle",
  "right lower lung field",
  "cardiomediastinal silhouette",
];

const FOUR_CLASS = ["glioma", "meningioma", "pituitary", "normal"];

export const MODEL_GROUPS: { id: string; label: string; models: AiModel[] }[] = [
  {
    id: "volume",
    label: "3D Volume Input — MRI & CT",
    models: [
      {
        key: "3d_unet",
        name: "PyTorch-3DUnet",
        framework: "PyTorch · 3D CNN",
        inputType: "3d-volume",
        inputLabel: "NIfTI / DICOM volume",
        task: "segmentation",
        taskLabel: "3D Segmentation",
        description:
          "3D convolutional U-Net for multi-organ segmentation of volumetric MRI and CT acquisitions.",
        classes: ["background", "liver", "kidney", "spleen", "brain", "bone"],
      },
      {
        key: "swin_unetr",
        name: "SwinUNETR",
        framework: "PyTorch · Swin-UNet",
        inputType: "3d-volume",
        inputLabel: "NIfTI / DICOM volume",
        task: "segmentation",
        taskLabel: "3D Segmentation",
        description:
          "Swin Transformer encoder U-Net operating on 3D volumes with shifted-window attention for long-range context.",
        classes: ["tumor", "healthy"],
      },
      {
        key: "nnunet",
        name: "nnU-Net v2",
        framework: "nnU-Net v2 · PyTorch",
        inputType: "3d-volume",
        inputLabel: "NIfTI / DICOM volume",
        task: "segmentation",
        taskLabel: "3D Segmentation",
        description:
          "Self-configuring U-Net pipeline for biomedical segmentation; planning, preprocessing and inference are dataset-adaptive.",
        classes: ["liver", "kidney", "spleen", "pancreas", "brain", "bone"],
      },
      {
        key: "lee_3dunet",
        name: "Lee 3DUNet",
        framework: "PyTorch · 3D CNN",
        inputType: "3d-volume",
        inputLabel: "NIfTI / DICOM volume",
        task: "segmentation",
        taskLabel: "3D Segmentation",
        description:
          "lee-zq/3DUNet-Pytorch reference architecture for multi-organ volumetric segmentation.",
        classes: ["background", "liver", "kidney", "spleen", "brain", "bone"],
      },
      {
        key: "transfusion",
        name: "TransFusion",
        framework: "PyTorch · DETR",
        inputType: "3d-volume",
        inputLabel: "NIfTI / DICOM volume",
        task: "detection",
        taskLabel: "3D Object Detection",
        description:
          "Transformer-based 3D object detection in volumes with end-to-end DETR-style set prediction.",
        classes: ["normal", "abnormal", "positive", "negative"],
      },
      {
        key: "vqgan_3d",
        name: "VQGAN-3D",
        framework: "PyTorch · VQGAN",
        inputType: "3d-volume",
        inputLabel: "NIfTI volume",
        task: "generation",
        taskLabel: "3D Generative",
        description:
          "Vector-quantized GAN for 3D generative modelling of volumetric data with a discrete latent codebook.",
        classes: ["generated", "real"],
        metrics: ["PSNR", "SSIM", "FID", "Inference time"],
      },
      {
        key: "instant3d_codes",
        name: "Instant3D",
        framework: "Instant3D · VQ-VAE + GAN",
        inputType: "3d-volume",
        inputLabel: "Text / image condition",
        task: "generation",
        taskLabel: "3D Generative",
        description:
          "Text- and image-conditioned 3D asset generation from learned neural shape codes.",
        classes: ["normal", "abnormal", "reconstructed", "partial"],
        metrics: ["PSNR", "SSIM", "CD (chamfer)", "Inference time"],
      },
      {
        key: "gan_superresolution",
        name: "GAN Super-Resolution",
        framework: "PyTorch · SRGAN",
        inputType: "3d-volume",
        inputLabel: "Low-res volume",
        task: "generation",
        taskLabel: "Super-Resolution",
        description:
          "3D GAN upsampling of low-resolution volumes with perceptual reconstruction loss (4× isotropic).",
        classes: [],
        metrics: ["PSNR", "SSIM", "LPIPS", "Inference time"],
      },
      {
        key: "zhang_3dgan",
        name: "Zhang 3D-GAN",
        framework: "PyTorch · GAN",
        inputType: "3d-volume",
        inputLabel: "Latent vector",
        task: "generation",
        taskLabel: "3D Generative",
        description:
          "Zhang et al. 3D shape synthesis GAN operating directly in volumetric space.",
        classes: [],
        metrics: ["PSNR", "SSIM", "FID", "Inference time"],
      },
      {
        key: "deepvoxels",
        name: "DeepVoxels",
        framework: "PyTorch · CNN",
        inputType: "3d-volume",
        inputLabel: "Sparse voxel volume",
        task: "generation",
        taskLabel: "Novel-View Synthesis",
        description:
          "DeepVoxels novel-view rendering synthesis from sparse volumetric input with an occlusion-aware decoder.",
        classes: [],
        metrics: ["PSNR", "SSIM", "Chamfer", "Inference time"],
      },
      {
        key: "mesh_voxelization",
        name: "Mesh-Voxelization",
        framework: "PyTorch · Geometry",
        inputType: "3d-volume",
        inputLabel: "Triangulated mesh",
        task: "geometry",
        taskLabel: "Mesh → Voxel",
        description:
          "Differentiable mesh-to-voxel conversion producing dense 128³ grids for downstream volumetric networks.",
        classes: [],
        metrics: ["Grid resolution", "Surface error", "Voxel fill", "Inference time"],
      },
    ],
  },
  {
    id: "image",
    label: "2D Image Input — X-Ray & Film",
    models: [
      {
        key: "chexnet",
        name: "CheXNet",
        framework: "PyTorch · DenseNet-121",
        inputType: "2d-image",
        inputLabel: "256×256 projection",
        task: "classification",
        taskLabel: "Pathology Classifier",
        description:
          "14-pathology chest radiograph classifier (DenseNet-121) with Grad-CAM lesion localization, trained on 121k labeled images.",
        classes: [
          "atelectasis",
          "cardiomegaly",
          "effusion",
          "infiltration",
          "mass",
          "nodule",
          "pneumonia",
          "pneumothorax",
          "healthy",
        ],
        regions: CHEST_REGIONS,
      },
      {
        key: "xray_vision",
        name: "XRay-Vision",
        framework: "PyTorch · ViT-CLIP",
        inputType: "2d-image",
        inputLabel: "224×224 scan",
        task: "classification",
        taskLabel: "Vision-Language",
        description:
          "Vision-language AI that pairs scan embeddings with natural-language reasoning over tumor classes.",
        classes: ["Glioma", "Meningioma", "Pituitary", "Normal / Other"],
      },
      {
        key: "resnet50",
        name: "ResNet-50",
        framework: "PyTorch · ResNet",
        inputType: "2d-image",
        inputLabel: "224×224 scan",
        task: "classification",
        taskLabel: "Classifier",
        description:
          "Residual network classifier with skip-connection blocks, fine-tuned on axial tumor film scans.",
        classes: FOUR_CLASS,
      },
      {
        key: "efficientnet_b0",
        name: "EfficientNet-B0",
        framework: "TF · EfficientNet",
        inputType: "2d-image",
        inputLabel: "224×224 scan",
        task: "classification",
        taskLabel: "Classifier",
        description:
          "Lightweight compound-scaled classifier balancing accuracy and inference latency at the edge.",
        classes: FOUR_CLASS,
      },
      {
        key: "ported_kaggle_cnn",
        name: "Kaggle CNN",
        framework: "PyTorch · CNN",
        inputType: "2d-image",
        inputLabel: "150×150 scan",
        task: "classification",
        taskLabel: "Classifier",
        description:
          "Ported Kaggle brain-tumor competition CNN classifier, retrained on a curated clinical subset.",
        classes: FOUR_CLASS,
      },
      {
        key: "milesial_unet",
        name: "Milesial U-Net",
        framework: "PyTorch · U-Net",
        inputType: "2d-image",
        inputLabel: "256×256 scan",
        task: "segmentation",
        taskLabel: "2D Segmentation",
        description:
          "General-purpose 2D U-Net segmentation head adapted for axial film scans with organ masks.",
        classes: ["background", "liver", "kidney", "spleen", "brain", "bone"],
      },
    ],
  },
];

export const ALL_MODELS: AiModel[] = MODEL_GROUPS.flatMap((g) => g.models);

export const MODEL_BY_KEY: Record<string, AiModel> = Object.fromEntries(
  ALL_MODELS.map((m) => [m.key, m])
);

export const DEFAULT_REGIONS = BRAIN_REGIONS;
export { BRAIN_REGIONS };
