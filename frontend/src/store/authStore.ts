import { create } from "zustand";
import { persist } from "zustand/middleware";
import { Doctor } from "../types/api";

interface AuthState {
  user: Doctor | null;
  token: string | null;
  login: (user: Doctor, token: string) => void;
  logout: () => void;
}

export const useAuthStore = create<AuthState>()(
  persist(
    (set) => ({
      user: null,
      token: null,
      login: (user, token) => set({ user, token }),
      logout: () => set({ user: null, token: null }),
    }),
    {
      name: "neurovision-auth",
    }
  )
);
