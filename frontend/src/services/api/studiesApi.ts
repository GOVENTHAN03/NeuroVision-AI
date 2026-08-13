import { api } from "./apiClient";
import { Study, AIAnalysis, DoctorReview } from "../../types/api";

export const studiesApi = {
  uploadStudy: (file: File, modality: string = "MRI", patientCode: string = "UNKNOWN") => {
    const formData = new FormData();
    formData.append("file", file);
    formData.append("modality", modality);
    formData.append("patient_code", patientCode);
    return api.post("/studies", formData) as Promise<Study>;
  },
  
  listStudies: () => api.get("/studies") as Promise<{data: Study[], total: number}>,
  
  getStudy: (id: number) => api.get(`/studies/${id}`) as Promise<Study>,
  
  runAnalysis: (id: number, modelName?: string) => 
    api.post(`/studies/${id}/analyze`, { model_name: modelName }) as Promise<AIAnalysis>,
    
  getAnalysis: (id: number) => api.get(`/studies/${id}/analysis`) as Promise<AIAnalysis>,
  
  updateReview: (id: number, notes: string, finding?: string) => 
    api.patch(`/studies/${id}/review`, { doctor_notes: notes, edited_finding: finding }) as Promise<DoctorReview>,
    
  approveReview: (id: number, finalDiagnosis: string) => 
    api.post(`/studies/${id}/approve`, { final_diagnosis: finalDiagnosis }) as Promise<DoctorReview>
};
