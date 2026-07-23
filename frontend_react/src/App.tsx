import AuthPage from "./components/AuthPage";
import DashboardPage from "./components/DashboardPage";
import StudyWorkspacePage from "./components/workspace/StudyWorkspacePage";
import Toasts from "./components/Toasts";
import { useAppStore } from "./store/appStore";

export default function App() {
  const view = useAppStore((s) => s.view);
  const user = useAppStore((s) => s.user);

  return (
    <div className="min-h-screen bg-[#070a12] text-slate-200 antialiased">
      <div className="app-bg" aria-hidden />
      {!user || view === "auth" ? (
        <AuthPage />
      ) : view === "workspace" ? (
        <StudyWorkspacePage />
      ) : (
        <DashboardPage />
      )}
      <Toasts />
    </div>
  );
}
