import { create } from "zustand";
import { Study, AIAnalysis, DoctorReview } from "../types/api";

interface StudyState {
  studies: Study[];
  activeStudy: Study | null;
  activeAnalysis: AIAnalysis | null;
  activeReview: DoctorReview | null;
  
  setStudies: (studies: Study[]) => void;
  setActiveStudy: (study: Study | null) => void;
  setActiveAnalysis: (analysis: AIAnalysis | null) => void;
  setActiveReview: (review: DoctorReview | null) => void;
}

export const useStudyStore = create<StudyState>()((set) => ({
  studies: [],
  activeStudy: null,
  activeAnalysis: null,
  activeReview: null,
  
  setStudies: (studies) => set({ studies }),
  setActiveStudy: (activeStudy) => set({ activeStudy }),
  setActiveAnalysis: (activeAnalysis) => set({ activeAnalysis }),
  setActiveReview: (activeReview) => set({ activeReview }),
}));
