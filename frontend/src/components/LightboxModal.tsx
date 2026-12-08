import { useCallback, useEffect, useRef, useState } from "react";
import { MoveHorizontal, X } from "lucide-react";
import { assetUrl } from "../lib/api";
import type { SearchResultItem } from "../types/api";

interface LightboxModalProps {
  item: SearchResultItem | null;
  onClose: () => void;
}

export function LightboxModal({ item, onClose }: LightboxModalProps) {
  const [position, setPosition] = useState(50);
  const [dragging, setDragging] = useState(false);
  const stageRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!item) return;
    setPosition(50);
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [item, onClose]);

  const updatePos = useCallback((clientX: number) => {
    const rect = stageRef.current?.getBoundingClientRect();
    if (!rect || rect.width === 0) return;
    setPosition(Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100)));
  }, []);

  if (!item) return null;

  const sarUrl = assetUrl(item.modality === "SAR" ? item.image_url : item.paired_image_url);
  const optUrl = assetUrl(item.modality === "OPT" ? item.image_url : item.paired_image_url);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 p-4 backdrop-blur-md"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
    >
      <div
        className="flex max-h-[92dvh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-hairline bg-surface"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between border-b border-hairline px-4 py-3">
          <div className="flex min-w-0 items-center gap-2 font-mono text-xs">
            <span className="text-neutral-200">#{String(item.rank).padStart(2, "0")}</span>
            <span className="truncate text-neutral-400">{item.pair_key}</span>
            {item.is_ground_truth && (
              <span className="rounded bg-signal/20 px-1.5 py-0.5 text-[10px] font-semibold text-signal">
                GT MATCH
              </span>
            )}
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close inspector"
            className="flex h-9 w-9 items-center justify-center rounded-lg text-neutral-400 transition-colors hover:bg-white/5 hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Full-Res Split Stage */}
        <div className="overflow-y-auto p-4">
          <div
            ref={stageRef}
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId);
              setDragging(true);
              updatePos(e.clientX);
            }}
            onPointerMove={(e) => dragging && updatePos(e.clientX)}
            onPointerUp={(e) => {
              setDragging(false);
              try {
                e.currentTarget.releasePointerCapture(e.pointerId);
              } catch {
                // ignore
              }
            }}
            style={{ touchAction: "pan-y" }}
            className="relative mx-auto aspect-square w-full max-w-[520px] cursor-ew-resize select-none overflow-hidden rounded-xl border border-hairline bg-[#07090D]"
          >
            <img
              src={optUrl}
              alt={`${item.pair_key} Optical`}
              draggable={false}
              className="pointer-events-none h-full w-full object-cover"
            />
            <img
              src={sarUrl}
              alt={`${item.pair_key} SAR`}
              draggable={false}
              style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}
              className="pointer-events-none absolute inset-0 h-full w-full object-cover"
            />
            <div
              style={{ left: `${position}%` }}
              className="pointer-events-none absolute inset-y-0 z-10 w-px -translate-x-1/2 bg-white/85"
            >
              <div className="absolute left-1/2 top-1/2 flex h-10 w-10 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-white/30 bg-[#040507]/90 text-white">
                <MoveHorizontal className="h-4 w-4" />
              </div>
            </div>
            <span className="pointer-events-none absolute left-3 top-3 rounded bg-black/75 px-2 py-0.5 font-mono text-[11px] text-sar">
              SAR
            </span>
            <span className="pointer-events-none absolute right-3 top-3 rounded bg-black/75 px-2 py-0.5 font-mono text-[11px] text-opt">
              OPTICAL
            </span>
          </div>

          {/* Preset Bar */}
          <div className="mx-auto mt-3 flex max-w-[520px] items-center justify-center gap-2 font-mono text-xs">
            {[
              { label: "Full SAR", val: 100 },
              { label: "50 / 50", val: 50 },
              { label: "Full Optical", val: 0 },
            ].map((p) => (
              <button
                key={p.label}
                type="button"
                onClick={() => setPosition(p.val)}
                className={`min-h-[36px] rounded-lg border px-3 py-1.5 transition-colors ${
                  Math.abs(position - p.val) < 4
                    ? "border-white/30 bg-white/10 text-white"
                    : "border-hairline bg-elevated text-neutral-400 hover:text-white"
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>

          {/* Metadata Grid */}
          <dl className="mx-auto mt-4 grid max-w-[520px] grid-cols-2 gap-2.5 font-mono text-xs sm:grid-cols-3">
            {[
              { label: "COSINE SIM", value: item.similarity.toFixed(4) },
              { label: "SPLIT", value: item.split.toUpperCase() },
              { label: "ROI", value: item.roi },
              { label: "SEASON", value: item.season },
              { label: "SCENE", value: item.scene },
              { label: "PATCH", value: item.patch },
            ].map((row) => (
              <div
                key={row.label}
                className="rounded-lg border border-hairline bg-elevated/60 px-3 py-2"
              >
                <dt className="text-[10px] tracking-wider text-neutral-500">{row.label}</dt>
                <dd className="mt-0.5 truncate text-neutral-200 tabular-nums">{row.value}</dd>
              </div>
            ))}
          </dl>
        </div>
      </div>
    </div>
  );
}
