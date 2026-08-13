// TypeScript interfaces mirroring backend Pydantic schemas

export interface Doctor {
    id: number;
    full_name: string;
    email: string;
    role: 'doctor' | 'admin';
    license_number?: string;
}

export interface Study {
    id: number;
    patient_id: number;
    doctor_id: number;
    image_path: string;
    modality: string;
    status: 'uploaded' | 'processing' | 'analyzed' | 'reviewed' | 'finalized';
    upload_date: string;
}

export interface AIAnalysis {
    id: number;
    study_id: number;
    model_name: string;
    model_version: string;
    predicted_class: string;
    confidence_score: number;
    confidence_tier: 'high' | 'medium' | 'low' | 'inconclusive';
    raw_probabilities: Record<string, number>;
    gradcam_path?: string;
    inference_time_ms?: number;
    created_at: string;
}

export interface DoctorReview {
    id: number;
    study_id: number;
    doctor_id: number;
    edited_finding?: string;
    doctor_notes?: string;
    final_diagnosis?: string;
    approved_at?: string;
}

export interface Report {
    id: number;
    study_id: number;
    pdf_path?: string;
    is_final: boolean;
    generated_at: string;
}
