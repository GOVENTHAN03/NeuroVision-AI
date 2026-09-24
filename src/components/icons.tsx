import type { SVGProps } from "react";

type P = SVGProps<SVGSVGElement>;

const base = (props: P) => ({
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 1.8,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
  viewBox: "0 0 24 24",
  ...props,
});

export const BrainCircuit = ({ id = "nvlg", ...props }: P & { id?: string }) => (
  <svg viewBox="0 0 48 48" fill="none" {...props}>
    <defs>
      <linearGradient id={id} x1="0" y1="0" x2="48" y2="48" gradientUnits="userSpaceOnUse">
        <stop offset="0" stopColor="#22d3ee" />
        <stop offset="1" stopColor="#a78bfa" />
      </linearGradient>
    </defs>
    <path
      d="M21 7.5c-4 0-7.3 2.5-8 5.9a9 9 0 0 0-6.3 8.6c0 2.4 1 4.6 2.7 6.1a8.2 8.2 0 0 0-2.5 5.9c0 3.5 2.7 6.2 6.1 6.2h.7a9.3 9.3 0 0 0 7 5h2.6a9.3 9.3 0 0 0 7-5h.7c3.4 0 6.1-2.7 6.1-6.2a8.2 8.2 0 0 0-2.5-5.9 9.1 9.1 0 0 0 2.7-6.1 9 9 0 0 0-6.3-8.6c-.7-3.4-4-5.9-8-5.9h-5z"
      stroke={`url(#${id})`}
      strokeWidth="2.4"
      strokeLinejoin="round"
    />
    <path d="M24 7.5V41" stroke={`url(#${id})`} strokeWidth="1.3" opacity="0.65" />
    <path d="M17 18.5c1.6 2.4 4 3.6 4 6.4M31 17.5c-1.6 2.4-4 3.6-4 6.4M15.5 33c2.2.4 4.4 1.8 4.4 4M32.5 33c-2.2.4-4.4 1.8-4.4 4"
      stroke={`url(#${id})`} strokeWidth="1.3" opacity="0.8" />
    <circle cx="15" cy="20.5" r="1.7" fill="#22d3ee" />
    <circle cx="33" cy="19.5" r="1.7" fill="#a78bfa" />
    <circle cx="20" cy="37.5" r="1.7" fill="#a78bfa" />
    <circle cx="28.5" cy="36" r="1.7" fill="#22d3ee" />
  </svg>
);

export const MailIcon = (p: P) => (
  <svg {...base(p)}><rect x="3" y="5" width="18" height="14" rx="2" /><path d="m3 7 9 6 9-6" /></svg>
);
export const LockIcon = (p: P) => (
  <svg {...base(p)}><rect x="4" y="11" width="16" height="10" rx="2" /><path d="M8 11V7a4 4 0 0 1 8 0v4" /></svg>
);
export const UserIcon = (p: P) => (
  <svg {...base(p)}><circle cx="12" cy="8" r="4" /><path d="M4 21c1.5-3.5 4.5-5 8-5s6.5 1.5 8 5" /></svg>
);
export const ShieldIcon = (p: P) => (
  <svg {...base(p)}><path d="M12 3 5 6v5c0 5 3 8.4 7 10 4-1.6 7-5 7-10V6l-7-3z" /><path d="m9 12 2 2 4-4" /></svg>
);
export const KeyIcon = (p: P) => (
  <svg {...base(p)}><circle cx="8" cy="15" r="4" /><path d="m11 12 8-8m-3 3 3 3" /></svg>
);
export const ChevronDown = (p: P) => (
  <svg {...base(p)}><path d="m6 9 6 6 6-6" /></svg>
);
export const PlayIcon = (p: P) => (
  <svg {...base(p)}><path d="M7 5v14l12-7L7 5z" fill="currentColor" stroke="none" /></svg>
);
export const CheckIcon = (p: P) => (
  <svg {...base(p)}><path d="m4.5 12.5 5 5 10-11" /></svg>
);
export const XIcon = (p: P) => (
  <svg {...base(p)}><path d="m6 6 12 12M18 6 6 18" /></svg>
);
export const FileIcon = (p: P) => (
  <svg {...base(p)}><path d="M14 3H6a1 1 0 0 0-1 1v16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1V8l-5-5z" /><path d="M14 3v5h5M9 13h6M9 17h6" /></svg>
);
export const PlusIcon = (p: P) => (
  <svg {...base(p)}><path d="M12 5v14M5 12h14" /></svg>
);
export const CpuIcon = (p: P) => (
  <svg {...base(p)}><rect x="6" y="6" width="12" height="12" rx="2" /><path d="M12 2v4m0 12v4M2 12h4m12 0h4M5 5l2 2m10 10 2 2M19 5l-2 2M7 17l-2 2" /></svg>
);
export const CubeIcon = (p: P) => (
  <svg {...base(p)}><path d="m12 2 8 4.5v11L12 22l-8-4.5v-11L12 2z" /><path d="M12 22V11m0 0L4 6.5M12 11l8-4.5" /></svg>
);
export const ImageIcon = (p: P) => (
  <svg {...base(p)}><rect x="3" y="4" width="18" height="16" rx="2" /><circle cx="9" cy="10" r="2" /><path d="m21 16-5-5-9 9" /></svg>
);
export const ActivityIcon = (p: P) => (
  <svg {...base(p)}><path d="M3 12h4l3-8 4 16 3-8h4" /></svg>
);
export const SignOutIcon = (p: P) => (
  <svg {...base(p)}><path d="M15 4h4a1 1 0 0 1 1 1v14a1 1 0 0 1-1 1h-4M10 17l-5-5 5-5M5 12h11" /></svg>
);
export const CrosshairIcon = (p: P) => (
  <svg {...base(p)}><circle cx="12" cy="12" r="7" /><path d="M12 2v4m0 12v4M2 12h4m12 0h4" /></svg>
);
export const FlameIcon = (p: P) => (
  <svg {...base(p)}><path d="M12 2s5 4.5 5 9.5c0 3-2 5.5-5 5.5s-5-2.5-5-5.5c0-2 1-3.8 2-5 .5 1.5 1.5 2 2.5 2C11 7 12 2 12 2z" /><path d="M12 22c-4 0-7-3-7-7" /></svg>
);
export const Spinner = (p: P) => (
  <svg viewBox="0 0 24 24" fill="none" {...p}>
    <circle cx="12" cy="12" r="9" stroke="currentColor" strokeOpacity="0.2" strokeWidth="2.5" />
    <path d="M21 12a9 9 0 0 0-9-9" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" />
  </svg>
);
export const LayersIcon = (p: P) => (
  <svg {...base(p)}><path d="m12 3 9 5-9 5-9-5 9-5z" /><path d="m3 13 9 5 9-5" /></svg>
);
export const ScanIcon = (p: P) => (
  <svg {...base(p)}><path d="M3 8V5a2 2 0 0 1 2-2h3M16 3h3a2 2 0 0 1 2 2v3M21 16v3a2 2 0 0 1-2 2h-3M8 21H5a2 2 0 0 1-2-2v-3" /><path d="M7 12h10" /></svg>
);
export const TargetIcon = (p: P) => (
  <svg {...base(p)}><circle cx="12" cy="12" r="8" /><circle cx="12" cy="12" r="4" /><circle cx="12" cy="12" r="0.5" fill="currentColor" /></svg>
);
