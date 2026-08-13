import { useEffect, useRef, useState } from "react";
import {
  Box,
  CameraOff,
  Crosshair,
  Layers,
  Loader2,
  Rotate3d,
  Video,
  Share2
} from "lucide-react";
import { useAppStore } from "../../store/appStore";
import { MODALITY_IMAGE, MODALITY_SLICES, ROI, type Modality } from "../../lib/data";

const DICOM_META: Record<Modality, { top: string; bottom: string; wl: string }> = {
  MRI: {
    top: "BRAIN · TUMOR ATLAS v3.2",
    bottom: "Axial FLAIR · TR 9000ms · TE 105ms · 1.0×1.0mm",
    wl: "W 1200 · L 600",
  },
  CT: {
    top: "THORAX · NODULE PROTOCOL LD",
    bottom: "Helical · 120 kVp · 240 mAs · 1.25mm",
    wl: "W 1600 · L −600",
  },
  XR: {
    top: "CHEST · PA ERECT",
    bottom: "110 kVp · 8 mAs · SID 180cm",
    wl: "W 4095 · L 2048",
  },
};

function jitter(seed: number) {
  return ((seed * 7919) % 100) / 100;
}

// ── ROI overlay stack (2D) ──────────────────────────────────────────────────
function OverlayStack() {
  const modality = useAppStore((s) => s.modality);
  const overlays = useAppStore((s) => s.overlays);
  const result = useAppStore((s) => s.result);
  const slice = useAppStore((s) => s.slice);
  const total = MODALITY_SLICES[modality];
  const roi = ROI[modality];
  const f = total > 1 ? slice / total : 0.55;
  const dx = Math.sin(f * Math.PI * 2) * 6;
  const dy = Math.cos(f * Math.PI * 2) * 4;
  const scale = 1 - Math.abs(f - 0.55) * 0.28;
  const topProb = result?.probabilities[0];

  return (
    <div
      className="absolute inset-0 pointer-events-none transition-transform duration-300"
      style={{ transform: `translate(${dx}px, ${dy}px) scale(${scale})` }}
    >
      {overlays.gradcam && (
        <div
          className={`absolute ${result?.task === "segmentation" ? "mask-blob" : "rounded-full"} bg-[radial-gradient(circle,rgba(244,63,94,0.5)_0%,rgba(251,146,60,0.28)_45%,transparent_72%)] mix-blend-screen animate-pulse-glow`}
          style={{
            top: `${roi.top - 8}%`,
            left: `${roi.left - 9}%`,
            width: `${roi.width + 18}%`,
            height: `${roi.height + 16}%`,
          }}
        />
      )}
      {overlays.uncertainty && (
        <div
          className="absolute rounded-full bg-[radial-gradient(circle,rgba(167,139,250,0.42)_0%,transparent_70%)] mix-blend-screen blur-md animate-pulse-glow"
          style={{
            top: `${roi.top - 2}%`,
            left: `${roi.left - 2}%`,
            width: `${roi.width + 10}%`,
            height: `${roi.height + 8}%`,
            animationDelay: "700ms",
          }}
        />
      )}
      {overlays.bbox && (
        <div
          className="absolute animate-fade-up"
          style={{ top: `${roi.top}%`, left: `${roi.left}%`, width: `${roi.width}%`, height: `${roi.height}%` }}
        >
          {/* crosshair */}
          <div className="absolute left-1/2 top-0 bottom-0 w-px bg-rose-400/25" />
          <div className="absolute top-1/2 left-0 right-0 h-px bg-rose-400/25" />
          {/* corner brackets */}
          {[
            "top-0 left-0 border-t-2 border-l-2 rounded-tl-sm",
            "top-0 right-0 border-t-2 border-r-2 rounded-tr-sm",
            "bottom-0 left-0 border-b-2 border-l-2 rounded-bl-sm",
            "bottom-0 right-0 border-b-2 border-r-2 rounded-br-sm",
          ].map((pos, i) => (
            <span key={i} className={`absolute w-5 h-5 border-rose-400 ${pos} drop-shadow-[0_0_6px_rgba(251,113,133,0.9)]`} />
          ))}
          <div className="absolute -top-7 left-0 flex items-center gap-1.5 whitespace-nowrap px-2 py-1 rounded-md bg-rose-500/15 border border-rose-400/40 backdrop-blur-sm">
            <Crosshair className="w-3 h-3 text-rose-300" />
            <span className="font-mono text-[10px] font-semibold text-rose-200">
              ROI-01 · {topProb ? `${topProb.label.split(" ")[0].toUpperCase()} ${(topProb.value * 100).toFixed(0)}%` : "ANOMALY"}
            </span>
          </div>
        </div>
      )}
    </div>
  );
}

// ── 3D holographic volume ───────────────────────────────────────────────────
function VolumeRender() {
  const modality = useAppStore((s) => s.modality);
  const result = useAppStore((s) => s.result);
  const spinRef = useRef<HTMLDivElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const angle = useRef(35);
  const drag = useRef<{ on: boolean; x: number }>({ on: false, x: 0 });

  useEffect(() => {
    let raf = 0;
    let last = performance.now();
    const loop = (t: number) => {
      const dt = t - last;
      last = t;
      if (!drag.current.on) angle.current = (angle.current + dt * 0.022) % 360;
      if (spinRef.current)
        spinRef.current.style.transform = `rotateX(64deg) rotateZ(${angle.current}deg)`;
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []);

  const N = 16;
  return (
    <div
      ref={wrapRef}
      className="absolute inset-0 grid place-items-center cursor-grab active:cursor-grabbing select-none"
      onPointerDown={(e) => {
        drag.current = { on: true, x: e.clientX };
        (e.target as HTMLElement).setPointerCapture?.(e.pointerId);
      }}
      onPointerMove={(e) => {
        if (!drag.current.on) return;
        angle.current = (angle.current + (e.clientX - drag.current.x) * 0.35) % 360;
        drag.current.x = e.clientX;
      }}
      onPointerUp={() => (drag.current.on = false)}
      onPointerLeave={() => (drag.current.on = false)}
    >
      {/* floor glow */}
      <div className="absolute bottom-[16%] w-[420px] h-[90px] rounded-[100%] bg-cyan-500/15 blur-3xl" />
      <div className="[perspective:1100px]">
        <div ref={spinRef} className="relative w-[300px] h-[300px] [transform-style:preserve-3d]">
          {Array.from({ length: N }).map((_, i) => {
            const mid = (N - 1) / 2;
            const centrality = 1 - Math.abs(i - mid) / mid;
            const segLayer = result?.task === "segmentation" && i >= 6 && i <= 10;
            return (
              <div
                key={i}
                className="absolute inset-0 rounded-xl overflow-hidden"
                style={{
                  transform: `translateZ(${(i - mid) * 10}px)`,
                  opacity: 0.3 + centrality * 0.55,
                  filter: `brightness(${0.55 + centrality * 0.55})`,
                }}
              >
                <img src={MODALITY_IMAGE[modality]} alt="" draggable={false} className="w-full h-full object-cover" />
                {segLayer && (
                  <div className="absolute inset-0 bg-[radial-gradient(circle_at_66%_30%,rgba(244,63,94,0.55),transparent_42%)] mix-blend-screen" />
                )}
              </div>
            );
          })}
        </div>
      </div>
      {/* orbit ring */}
      <div className="absolute w-[440px] h-[440px] rounded-full border border-dashed border-cyan-400/20 animate-spin-slow pointer-events-none" />
      <div className="absolute bottom-6 flex items-center gap-2 px-3 py-1.5 rounded-full bg-slate-950/70 border border-white/10 font-mono text-[10px] text-slate-400">
        <Rotate3d className="w-3 h-3 text-cyan-400" /> DRAG TO ORBIT · GPU PATH-TRACED · 512³ @ 60 FPS
      </div>
    </div>
  );
}

// ── Live camera stream ──────────────────────────────────────────────────────
function CameraView() {
  const result = useAppStore((s) => s.result);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const [error, setError] = useState(false);
  const [fps, setFps] = useState(30);
  const [tcode, setTcode] = useState("00:00:00");
  
  const [livePrediction, setLivePrediction] = useState<{ top_finding: string, confidence: number, models?: any[] } | null>(null);
  const [criticalAlert, setCriticalAlert] = useState(false);
  const consecutiveCriticalCount = useRef(0);

  useEffect(() => {
    let stream: MediaStream | null = null;
    let cancelled = false;
    let frameTimeout: number;
    const start = Date.now();

    const connectWebSocket = () => {
       const host = window.location.host || '127.0.0.1:8000';
       const wsUrl = `ws://${host}/ws/predict/stream`;
       const ws = new WebSocket(wsUrl);
      
      ws.onopen = () => {
        console.log("WebSocket connected for live inference");
        captureAndSendFrame(ws);
      };
      
      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          const condition = data.top_finding;
          const confidence = data.confidence;
          const models = data.models || [];
          
          setLivePrediction({ top_finding: condition, confidence, models });
          
          const isCritical = (condition.toLowerCase().includes('tumor') || condition.toLowerCase().includes('pneumonia')) && confidence > 0.85;
          if (isCritical) {
            consecutiveCriticalCount.current += 1;
            if (consecutiveCriticalCount.current > 3) {
               setCriticalAlert(true);
            }
          } else {
            consecutiveCriticalCount.current = Math.max(0, consecutiveCriticalCount.current - 1);
            if (consecutiveCriticalCount.current === 0) setCriticalAlert(false);
          }
        } catch(e) {}
      };
      
      ws.onclose = () => { console.log("WS closed"); };
      wsRef.current = ws;
    };

    const captureAndSendFrame = (ws: WebSocket) => {
      if (cancelled || ws.readyState !== WebSocket.OPEN) return;
      
      if (videoRef.current && canvasRef.current) {
        const video = videoRef.current;
        const canvas = canvasRef.current;
        const context = canvas.getContext('2d');
        
        if (context && video.videoWidth > 0) {
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
          context.drawImage(video, 0, 0, canvas.width, canvas.height);
          
          const frameData = canvas.toDataURL('image/jpeg', 0.5);
          ws.send(frameData);
        }
      }
      frameTimeout = window.setTimeout(() => captureAndSendFrame(ws), 200);
    };

    navigator.mediaDevices
      ?.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } } })
      .then((s) => {
        if (cancelled) s.getTracks().forEach((t) => t.stop());
        else {
          stream = s;
          if (videoRef.current) videoRef.current.srcObject = s;
          connectWebSocket();
        }
      })
      .catch(() => !cancelled && setError(true));
      
    const iv = window.setInterval(() => {
      setFps(28 + Math.floor(Math.random() * 5));
      const sec = Math.floor((Date.now() - start) / 1000);
      const p = (n: number) => String(n).padStart(2, "0");
      setTcode(`${p(Math.floor(sec / 3600))}:${p(Math.floor((sec % 3600) / 60))}:${p(sec % 60)}`);
    }, 1000);
    
    return () => {
      cancelled = true;
      window.clearInterval(iv);
      window.clearTimeout(frameTimeout);
      stream?.getTracks().forEach((t) => t.stop());
      if (wsRef.current) wsRef.current.close();
    };
  }, []);

  const handleWhatsAppShare = () => {
    if (!livePrediction) return;
    const text = `*URGENT: MEDICAL AI ALERT*%0A%0A*Diagnosis Detected:* ${livePrediction.top_finding}%0A*AI Confidence:* ${(livePrediction.confidence * 100).toFixed(1)}%25%0A*Timestamp:* ${new Date().toLocaleString()}%0A%0APlease review the patient immediately via NeuroVision AI Platform.`;
    window.open(`https://wa.me/?text=${text}`, '_blank');
  };

  if (error) {
    return (
      <div className="absolute inset-0 grid place-items-center text-center p-8">
        <div>
          <CameraOff className="w-10 h-10 text-slate-600 mx-auto mb-3" />
          <p className="text-sm font-semibold text-slate-300">Camera unavailable</p>
          <p className="text-[12px] text-slate-500 mt-1 max-w-xs">
            Grant camera permission to stream the intra-operative live feed.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className={`absolute inset-0 transition-colors duration-300 ${criticalAlert ? 'shadow-[inset_0_0_100px_rgba(244,63,94,0.4)]' : ''}`}>
      <video ref={videoRef} autoPlay playsInline muted className="w-full h-full object-cover" />
      <canvas ref={canvasRef} className="hidden" />
      <div className="absolute inset-0 bg-gradient-to-t from-[#070a12]/70 via-transparent to-[#070a12]/40" />
      
      {/* reticle */}
      <div className="absolute inset-0 grid place-items-center pointer-events-none">
        <div className="relative w-40 h-40">
          <span className={`absolute inset-0 rounded-full border transition-colors duration-300 ${criticalAlert ? 'border-rose-500/60' : 'border-cyan-400/40'}`} />
          <span className={`absolute inset-6 rounded-full border border-dashed animate-spin-slow transition-colors duration-300 ${criticalAlert ? 'border-rose-500/50' : 'border-cyan-400/30'}`} />
          <span className={`absolute left-1/2 -top-3 -bottom-3 w-px transition-colors duration-300 ${criticalAlert ? 'bg-rose-500/50' : 'bg-cyan-400/30'}`} />
          <span className={`absolute top-1/2 -left-3 -right-3 h-px transition-colors duration-300 ${criticalAlert ? 'bg-rose-500/50' : 'bg-cyan-400/30'}`} />
        </div>
      </div>
      
      {/* frames */}
      {[
        "top-5 left-5 border-t-2 border-l-2",
        "top-5 right-5 border-t-2 border-r-2",
        "bottom-5 left-5 border-b-2 border-l-2",
        "bottom-5 right-5 border-b-2 border-r-2",
      ].map((pos, i) => (
        <span key={i} className={`absolute w-8 h-8 transition-colors duration-300 ${criticalAlert ? 'border-rose-500/80' : 'border-cyan-400/60'} ${pos}`} />
      ))}
      
      <div className="absolute top-5 left-1/2 -translate-x-1/2 flex items-center gap-2 px-3 py-1.5 rounded-full bg-slate-950/70 border border-rose-400/40 font-mono text-[10px]">
        <span className="w-2 h-2 rounded-full bg-rose-500 animate-blink" />
        <span className="text-rose-300 font-semibold tracking-widest">LIVE</span>
        <span className="text-slate-400">{tcode}</span>
      </div>
      
      <div className="absolute bottom-5 left-1/2 -translate-x-1/2 flex items-center gap-3 px-3 py-1.5 rounded-full bg-slate-950/70 border border-white/10 font-mono text-[10px] text-slate-400">
        <span>STREAM · CUDA:2</span>
        <span className="text-emerald-300">{fps} FPS</span>
        <span className="text-cyan-300">LAT 24ms</span>
      </div>

      {/* Real-Time Prediction Overlay from WebSocket */}
      {livePrediction && (
        <div className="absolute inset-0 pointer-events-none flex flex-col justify-center items-end p-8 gap-4">
           {livePrediction.models?.map((model, idx) => (
             <div key={idx} className={`relative w-72 animate-fade-in flex flex-col items-start px-5 py-3 rounded-xl bg-slate-950/80 backdrop-blur-md border shadow-2xl transition-all duration-300 ${model.confidence > 0.8 && model.top_finding !== 'Nominal' ? 'border-rose-500/80' : 'border-cyan-500/30'}`}>
                <div className="absolute -left-[1px] top-[20%] bottom-[20%] w-[3px] rounded-r-md bg-gradient-to-b from-transparent via-cyan-400 to-transparent" />
                <div className="text-[10px] text-cyan-300/80 font-mono tracking-widest uppercase mb-1">
                  [ {model.name} ]
                </div>
                <div className={`text-sm font-sans font-bold leading-tight ${model.confidence > 0.8 && model.top_finding !== 'Nominal' ? 'text-rose-400' : 'text-white'}`}>
                  {model.top_finding}
                </div>
                <div className="flex items-center gap-2 mt-2 w-full">
                   <div className="flex-1 h-1 bg-white/10 rounded-full overflow-hidden">
                      <div className={`h-full rounded-full transition-all duration-300 ${model.confidence > 0.8 && model.top_finding !== 'Nominal' ? 'bg-rose-500' : 'bg-cyan-400'}`} style={{ width: `${model.confidence * 100}%` }} />
                   </div>
                   <span className="text-[10px] font-mono text-slate-400 w-8 text-right">
                     {(model.confidence * 100).toFixed(0)}%
                   </span>
                </div>
             </div>
           ))}
        </div>
      )}

      {/* WhatsApp Integration Button */}
      {criticalAlert && (
        <div className="absolute bottom-16 left-1/2 -translate-x-1/2 animate-in slide-in-from-bottom-4 duration-300 pointer-events-auto">
           <button 
              onClick={handleWhatsAppShare}
              className="flex items-center gap-2 px-6 py-3 bg-[#25D366] hover:bg-[#128C7E] text-white rounded-full font-bold text-sm shadow-[0_0_30px_rgba(37,211,102,0.4)] transition-all transform hover:scale-105"
           >
              <Share2 className="w-4 h-4" />
              Notify Specialist via WhatsApp
           </button>
        </div>
      )}
    </div>
  );
}

// ── Main viewport panel ─────────────────────────────────────────────────────
export default function Viewport() {
  const modality = useAppStore((s) => s.modality);
  const viewMode = useAppStore((s) => s.viewMode);
  const setViewMode = useAppStore((s) => s.setViewMode);
  const status = useAppStore((s) => s.status);
  const progress = useAppStore((s) => s.progress);
  const step = useAppStore((s) => s.step);
  const slice = useAppStore((s) => s.slice);
  const setSlice = useAppStore((s) => s.setSlice);
  const wlPreset = useAppStore((s) => s.wlPreset);
  const setWlPreset = useAppStore((s) => s.setWlPreset);
  const selected = useAppStore((s) => s.scans.find((x) => x.id === s.selectedScanId));

  const total = MODALITY_SLICES[modality];
  const meta = DICOM_META[modality];
  const brightness = 0.9 + jitter(slice) * 0.12;
  const imgFilter = `brightness(${brightness.toFixed(2)})${
    wlPreset === "contrast"
      ? " contrast(1.35) saturate(0.9)"
      : wlPreset === "invert"
        ? " invert(1) hue-rotate(180deg)"
        : ""
  }`;

  const modes = [
    { id: "2d" as const, label: "2D Canvas", icon: <Layers className="w-3.5 h-3.5" /> },
    { id: "3d" as const, label: "3D Volume Render", icon: <Box className="w-3.5 h-3.5" /> },
    { id: "camera" as const, label: "Live Camera Stream", icon: <Video className="w-3.5 h-3.5" /> },
  ];

  return (
    <div className="flex-1 min-h-0 flex flex-col gap-4 min-w-0">
      {/* Canvas */}
      <div className="relative flex-1 min-h-0 glass rounded-2xl overflow-hidden">
        {/* Viewport HUD — top left */}
        <div className="absolute top-4 left-4 z-10 pointer-events-none font-mono">
          <div className="text-[10px] uppercase tracking-[0.22em] text-cyan-300/90 mb-1">{meta.top}</div>
          <div className="text-[10px] text-slate-500 leading-relaxed">
            {selected?.id ?? "PT-0000"} · {selected?.name ?? "Anonymous"}
            <br />
            STUDY UID 1.2.840.113619.{(selected ? selected.id.split("").reduce((a, c) => a + c.charCodeAt(0), 0) : 400) % 899 + 100}
          </div>
        </div>

        {/* Mode toolbar — top right */}
        <div className="absolute top-4 right-4 z-20 flex items-center gap-1 p-1 rounded-xl bg-slate-950/70 border border-white/10 backdrop-blur-md">
          {modes.map((m) => (
            <button
              key={m.id}
              onClick={() => setViewMode(m.id)}
              title={m.label}
              className={`flex items-center gap-1.5 px-2.5 sm:px-3 py-1.5 rounded-lg text-[11px] font-medium whitespace-nowrap transition-all duration-300 ${
                viewMode === m.id
                  ? "bg-cyan-400/15 text-cyan-300 border border-cyan-400/40 shadow-[0_0_16px_-2px_rgba(34,211,238,0.65)]"
                  : "text-slate-500 hover:text-slate-200 border border-transparent"
              }`}
            >
              {m.icon}
              <span className="hidden md:inline">{m.label}</span>
            </button>
          ))}
        </div>

        {/* Viewport body */}
        {viewMode === "3d" ? (
          <VolumeRender />
        ) : viewMode === "camera" ? (
          <CameraView />
        ) : (
          <div className="absolute inset-0 grid place-items-center p-6 pt-16 pb-20">
            <div className="relative max-h-full max-w-full aspect-square w-auto h-full">
              <img
                src={MODALITY_IMAGE[modality]}
                alt={`${modality} study`}
                className="w-full h-full object-contain rounded-lg transition-all duration-500"
                style={{ filter: imgFilter }}
                draggable={false}
              />
              {status === "done" && <OverlayStack />}
            </div>
          </div>
        )}

        {/* scanline */}
        {status === "running" && (
          <div className="absolute inset-0 pointer-events-none z-10">
            <div className="absolute left-0 right-0 h-[22%] bg-gradient-to-b from-transparent via-cyan-400/[0.13] to-transparent animate-scan">
              <div className="absolute bottom-0 left-0 right-0 h-px bg-cyan-300 shadow-[0_0_18px_3px_rgba(34,211,238,0.8)]" />
            </div>
          </div>
        )}

        {/* HUD bottom */}
        <div className="absolute bottom-4 left-4 z-10 font-mono text-[10px] text-slate-500 leading-relaxed pointer-events-none">
          {viewMode !== "camera" && (
            <>
              {meta.bottom}
              <br />
              {meta.wl}
            </>
          )}
        </div>
        <div className="absolute bottom-4 right-4 z-10 font-mono text-[10px] text-slate-500 text-right pointer-events-none">
          {status === "running" ? (
            <span className="flex items-center gap-2 text-cyan-300">
              <Loader2 className="w-3 h-3 animate-spin" /> {progress}% · {step}
            </span>
          ) : viewMode === "2d" && total > 1 ? (
            <>
              SLICE <span className="text-cyan-300">{String(slice).padStart(3, "0")}</span> / {total}
              <br />
              Z {((slice / total) * 64 - 32).toFixed(1)} mm
            </>
          ) : (
            <span className="text-slate-600">RENDER READY</span>
          )}
        </div>
      </div>

      {/* bottom control strip */}
      <div className="glass rounded-2xl px-4 sm:px-5 py-3 flex flex-wrap items-center gap-x-6 gap-y-3">
        {/* W/L presets */}
        <div className="flex items-center gap-2">
          <span className="font-mono text-[10px] uppercase tracking-[0.18em] text-slate-600">W/L</span>
          <div className="flex gap-1 p-1 rounded-lg bg-slate-950/60 border border-white/[0.06]">
            {(
              [
                { id: "default", label: "Soft" },
                { id: "contrast", label: "Hard" },
                { id: "invert", label: "Inv" },
              ] as const
            ).map((p) => (
              <button
                key={p.id}
                disabled={viewMode === "camera"}
                onClick={() => setWlPreset(p.id)}
                className={`px-2.5 py-1 rounded-md font-mono text-[10.5px] transition-all duration-300 disabled:opacity-40 ${
                  wlPreset === p.id && viewMode !== "camera"
                    ? "bg-cyan-400/15 text-cyan-300 border border-cyan-400/30"
                    : "text-slate-500 hover:text-slate-300 border border-transparent"
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        {/* slice slider */}
        <div className="flex items-center gap-3 flex-1 min-w-[220px]">
          <span className="font-mono text-[10px] uppercase tracking-[0.18em] text-slate-600 whitespace-nowrap">
            Slice
          </span>
          <input
            type="range"
            min={1}
            max={total}
            value={slice}
            disabled={total <= 1}
            onChange={(e) => setSlice(+e.target.value)}
            className="slider flex-1 disabled:opacity-40"
          />
          <span className="font-mono text-[11px] text-cyan-300 w-16 text-right">
            {total > 1 ? `${slice} / ${total}` : "static"}
          </span>
        </div>

        <span className="hidden xl:flex items-center gap-2 font-mono text-[10px] text-slate-600">
          <span className="w-2 h-2 rounded-full bg-cyan-400/70" /> GRAD-CAM
          <span className="w-2 h-2 rounded-full bg-rose-400/70 ml-2" /> ROI
          <span className="w-2 h-2 rounded-full bg-violet-400/70 ml-2" /> UNCERTAINTY
        </span>
      </div>
    </div>
  );
}
