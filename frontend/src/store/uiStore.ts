import { create } from "zustand";

interface Toast {
  id: number;
  message: string;
  kind: "info" | "success" | "error";
}

interface UIState {
  toasts: Toast[];
  pushToast: (message: string, kind?: Toast["kind"]) => void;
  dismissToast: (id: number) => void;
  
  // Viewer overlays
  overlays: { gradcam: boolean; bbox: boolean; uncertainty: boolean };
  toggleOverlay: (k: "gradcam" | "bbox" | "uncertainty") => void;
}

export const useUIStore = create<UIState>()((set, get) => ({
  toasts: [],
  pushToast: (message, kind = "info") => {
    const id = Date.now() + Math.random();
    set((s) => ({ toasts: [...s.toasts.slice(-2), { id, message, kind }] }));
    window.setTimeout(() => get().dismissToast(id), 4200);
  },
  dismissToast: (id) => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),
  
  overlays: { gradcam: true, bbox: true, uncertainty: false },
  toggleOverlay: (k) => set((s) => ({ overlays: { ...s.overlays, [k]: !s.overlays[k] } })),
}));
