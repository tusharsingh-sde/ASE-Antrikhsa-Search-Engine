import { useCallback, useRef, useState } from "react";
import { Maximize2, MoveHorizontal } from "lucide-react";
import { assetUrl } from "../lib/api";
import type { SearchResultItem } from "../types/api";

interface SplitSliderCardProps {
  item: SearchResultItem;
  onExpand: (item: SearchResultItem) => void;
}

export function SplitSliderCard({ item, onExpand }: SplitSliderCardProps) {
  const [position, setPosition] = useState(50);
  const [dragging, setDragging] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);

  // Always map SAR on left and Optical on right for consistent spatial reading
  const sarUrl = assetUrl(item.modality === "SAR" ? item.image_url : item.paired_image_url);
  const optUrl = assetUrl(item.modality === "OPT" ? item.image_url : item.paired_image_url);

  const updatePosition = useCallback((clientX: number) => {
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect || rect.width === 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setPosition(Math.max(0, Math.min(100, pct)));
  }, []);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement).closest("button")) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragging(true);
    updatePosition(e.clientX);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragging) return;
    updatePosition(e.clientX);
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragging) return;
    setDragging(false);
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore if already released
    }
  };

  return (
    <article className="group flex flex-col overflow-hidden rounded-xl border border-hairline bg-surface transition-colors hover:border-[#2B313F]">
      {/* 1:1 Interactive SAR | OPT Split Stage */}
      <div
        ref={containerRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        style={{ touchAction: "pan-y" }}
        className="relative aspect-square w-full cursor-ew-resize select-none overflow-hidden bg-[#07090D]"
      >
        {/* Base Layer: Optical RGB (Right Side) */}
        <img
          src={optUrl}
          alt={`${item.pair_key} Optical`}
          loading="lazy"
          draggable={false}
          className="pointer-events-none h-full w-full object-cover"
        />

        {/* Clipped Layer: SAR Backscatter (Left Side) */}
        <img
          src={sarUrl}
          alt={`${item.pair_key} SAR`}
          loading="lazy"
          draggable={false}
          style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}
          className="pointer-events-none absolute inset-0 h-full w-full object-cover"
        />

        {/* Vertical Hairline Divider + Minimal Handle */}
        <div
          style={{ left: `${position}%` }}
          className="pointer-events-none absolute inset-y-0 z-10 w-px -translate-x-1/2 bg-white/80"
        >
          <div className="absolute left-1/2 top-1/2 flex h-9 w-9 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-white/30 bg-[#040507]/85 text-white backdrop-blur-sm transition-transform group-hover:scale-105">
            <MoveHorizontal className="h-4 w-4" />
          </div>
        </div>

        {/* Minimal Corner Modality Labels */}
        <span
          className={`pointer-events-none absolute left-2.5 top-2.5 z-10 rounded bg-[#040507]/75 px-1.5 py-0.5 font-mono text-[10px] font-medium tracking-wider text-sar backdrop-blur-sm transition-opacity ${
            position < 12 ? "opacity-0" : "opacity-100"
          }`}
        >
          SAR
        </span>
        <span
          className={`pointer-events-none absolute right-2.5 top-2.5 z-10 rounded bg-[#040507]/75 px-1.5 py-0.5 font-mono text-[10px] font-medium tracking-wider text-opt backdrop-blur-sm transition-opacity ${
            position > 88 ? "opacity-0" : "opacity-100"
          }`}
        >
          OPT
        </span>

        {/* Bottom Overlay Controls: 1-tap Mobile/Desktop Quick-Switch + Expand */}
        <div className="absolute bottom-2.5 left-2.5 right-2.5 z-20 flex items-center justify-between gap-2">
          <div className="flex items-center overflow-hidden rounded-md border border-white/10 bg-[#040507]/80 font-mono text-[10px] backdrop-blur-sm">
            {[
              { label: "SAR", val: 100 },
              { label: "50/50", val: 50 },
              { label: "OPT", val: 0 },
            ].map((preset) => {
              const active = Math.abs(position - preset.val) < 4;
              return (
                <button
                  key={preset.label}
                  type="button"
                  onClick={() => setPosition(preset.val)}
                  className={`px-2 py-1.5 transition-colors ${
                    active ? "bg-white/15 text-white" : "text-neutral-400 hover:text-white"
                  }`}
                >
                  {preset.label}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={() => onExpand(item)}
            aria-label={`Inspect ${item.pair_key}`}
            className="flex h-8 w-8 items-center justify-center rounded-md border border-white/10 bg-[#040507]/80 text-neutral-300 backdrop-blur-sm transition-colors hover:border-white/25 hover:text-white"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Minimal 1-Row Footer */}
      <div className="flex items-center justify-between gap-2 border-t border-hairline px-3.5 py-2.5 font-mono text-xs">
        <div className="flex min-w-0 items-center gap-2">
          <span className="text-neutral-200 tabular-nums">
            #{String(item.rank).padStart(2, "0")}
          </span>
          <span className="truncate text-neutral-400">
            {item.roi} · {item.season} · {item.scene.split("_").pop()}
          </span>
          {item.is_ground_truth && (
            <span className="shrink-0 rounded bg-signal/20 px-1.5 py-0.5 text-[10px] font-semibold tracking-wider text-signal">
              GT
            </span>
          )}
        </div>
        <span className="shrink-0 text-neutral-200 tabular-nums">
          {item.similarity.toFixed(3)}
        </span>
      </div>
    </article>
  );
}
