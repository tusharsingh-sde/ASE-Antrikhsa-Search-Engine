import { motion } from "framer-motion";
import { ArrowRight, Image as ImageIcon, Type } from "lucide-react";
import { OrbitalCanvas } from "./OrbitalCanvas";
import type { DrawerTab } from "./InfoDrawer";
import type { HealthResponse, StatsResponse } from "../types/api";

interface LandingScreenProps {
  onSelectMode: (mode: "image" | "text") => void;
  onOpenDrawer: (tab: DrawerTab) => void;
  health: HealthResponse | null;
  stats: StatsResponse | null;
}

export function LandingScreen({
  onSelectMode,
  onOpenDrawer,
  health,
  stats,
}: LandingScreenProps) {
  const isOnline = health?.status === "ok";
  const tileCount = stats ? stats.total_images.toLocaleString() : "31,998";

  return (
    <main className="relative flex h-[100dvh] w-full flex-col justify-between overflow-hidden bg-void">
      {/* Full-Bleed Procedural 3D Orbital Canvas */}
      <OrbitalCanvas />

      {/* Subtle Vignette so typography stays razor-sharp across desktop & mobile */}
      <div
        className="pointer-events-none absolute inset-0 z-10 bg-gradient-to-t from-[#040507] via-[#040507]/35 to-transparent md:bg-[linear-gradient(90deg,#040507_0%,rgba(4,5,7,0.86)_30%,rgba(4,5,7,0.18)_54%,transparent_100%)]"
        aria-hidden="true"
      />

      {/* Minimal Top Bar */}
      <header className="relative z-20 flex h-16 items-center justify-between px-5 sm:px-8 lg:px-12">
        <div className="flex items-baseline gap-2.5">
          <span className="text-base font-semibold tracking-[0.18em] text-white sm:text-lg">
            ANTRIKSHA
          </span>
          <span className="font-mono text-[11px] text-neutral-500">ASE-02</span>
        </div>

        <nav className="flex items-center gap-4 sm:gap-6">
          <button
            type="button"
            onClick={() => onOpenDrawer("architecture")}
            className="hidden min-h-[44px] items-center text-xs text-neutral-400 transition-colors hover:text-white sm:inline-flex"
          >
            Architecture
          </button>
          <button
            type="button"
            onClick={() => onOpenDrawer("benchmarks")}
            className="inline-flex min-h-[44px] items-center text-xs text-neutral-400 transition-colors hover:text-white"
          >
            Benchmarks
          </button>
          <div className="flex items-center gap-2 font-mono text-[11px] text-neutral-400">
            <span
              className={`h-2 w-2 rounded-full ${
                isOnline ? "bg-opt" : "bg-neutral-600"
              }`}
            />
            <span className="hidden tabular-nums sm:inline">{tileCount} tiles</span>
          </div>
        </nav>
      </header>

      {/* Left-Center Headline Framing */}
      <section className="relative z-20 mx-auto my-auto flex w-full max-w-7xl flex-1 flex-col justify-end px-5 pb-8 sm:px-8 sm:pb-12 md:justify-center md:pb-10 lg:px-12">
        <motion.div
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.55, ease: "easeOut" }}
          className="max-w-xl"
        >
          <p className="font-mono text-[11px] tracking-[0.16em] text-neutral-400">
            BHARATIYA ANTARIKSH HACKATHON // DUAL-SPACE ENGINE
          </p>

          <h1 className="mt-3 text-3xl font-semibold leading-[1.08] tracking-tight text-white sm:text-5xl lg:text-[56px]">
            See Through Cloud & Darkness.
            <span className="mt-1 block text-signal">Cross-Modal Orbital Retrieval.</span>
          </h1>

          <p className="mt-4 max-w-md text-sm leading-relaxed text-neutral-400 sm:text-base">
            Dual-space retrieval across 15,999 paired SAR & Optical satellite scenes.
          </p>

          {/* Exactly 2 Primary Action Buttons */}
          <div className="mt-7 flex flex-col gap-3 sm:flex-row sm:items-center">
            <button
              type="button"
              onClick={() => onSelectMode("image")}
              className="group flex min-h-[52px] items-center justify-between gap-4 rounded-xl bg-signal px-5 py-3 text-left text-white transition-colors hover:bg-[#ff7d1f] sm:min-w-[225px]"
            >
              <span className="flex items-center gap-3">
                <ImageIcon className="h-4 w-4 shrink-0" />
                <span>
                  <span className="block text-sm font-semibold leading-tight">Image Search</span>
                  <span className="block font-mono text-[10px] text-white/80">SAR ↔ OPT</span>
                </span>
              </span>
              <ArrowRight className="h-4 w-4 shrink-0 transition-transform group-hover:translate-x-0.5" />
            </button>

            <button
              type="button"
              onClick={() => onSelectMode("text")}
              className="group flex min-h-[52px] items-center justify-between gap-4 rounded-xl border border-hairline bg-surface/90 px-5 py-3 text-left text-neutral-100 backdrop-blur-md transition-colors hover:border-neutral-600 hover:bg-elevated sm:min-w-[215px]"
            >
              <span className="flex items-center gap-3">
                <Type className="h-4 w-4 shrink-0 text-opt" />
                <span>
                  <span className="block text-sm font-semibold leading-tight">Text Search</span>
                  <span className="block font-mono text-[10px] text-neutral-400">
                    Semantic → OPT
                  </span>
                </span>
              </span>
              <ArrowRight className="h-4 w-4 shrink-0 text-neutral-400 transition-transform group-hover:translate-x-0.5 group-hover:text-white" />
            </button>
          </div>
        </motion.div>
      </section>
    </main>
  );
}
