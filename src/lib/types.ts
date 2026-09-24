export interface UserDTO {
  name: string;
  email: string;
  role: string;
}

export interface StudyDTO {
  id: string;
  code: string;
  patientName: string;
  age: number;
  sex: string;
  modality: string;
  description: string | null;
  seed: number;
  slices: number;
  imageUrl?: string;
  file?: File;
  createdAt: string;
}

export type FindingStatus = "pending" | "approved" | "rejected";

export interface FindingDTO {
  id: string;
  studyId: string;
  modelKey: string;
  primaryFinding: string;
  region: string;
  certainty: number;
  probabilities: Record<string, number>;
  lesionVolumeCm3: number;
  maxDiameterMm: number;
  metrics: Record<string, string> | null;
  imageUrl?: string;
  finalStatus?: string;
  confidenceDisplay?: string;
  isReportable?: boolean;
  status: FindingStatus;
  validatedByName: string | null;
  note: string | null;
  createdAt: string;
  validatedAt: string | null;
}


