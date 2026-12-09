import { motion } from "framer-motion";
import { ArrowRight, Image as ImageIcon, Type } from "lucide-react";
import { OrbitalCanvas } from "./OrbitalCanvas";

interface LandingScreenProps {
  onSelectMode: (mode: "image" | "text") => void;
  onOpenDocs: () => void;
}

export function LandingScreen({ onSelectMode, onOpenDocs }: LandingScreenProps) {
  return (
    <main className="relative flex h-[100dvh] w-full flex-col justify-between overflow-hidden bg-void">
      {/* Full-Bleed Smoothly Rotating 3D Orbital Canvas */}
      <OrbitalCanvas />

      {/* Left-weighted vignette: razor-sharp text on left, bright Earth + Satellite on right */}
      <div
        className="pointer-events-none absolute inset-0 z-10 bg-gradient-to-t from-[#040507] via-[#040507]/50 to-transparent md:bg-[linear-gradient(90deg,#040507_0%,rgba(4,5,7,0.88)_36%,rgba(4,5,7,0.22)_58%,transparent_100%)]"
        aria-hidden="true"
      />

      {/* Minimal Top Bar: Brand Left, Single DOCS Button Right */}
      <header className="relative z-20 mx-auto flex h-16 w-full max-w-[1440px] items-center justify-between px-6 sm:h-20 sm:px-10 lg:px-16">
        <div className="flex items-baseline gap-3">
          <span className="text-lg font-semibold tracking-[0.2em] text-white sm:text-xl">
            ANTRIKSHA
          </span>
          <span className="font-mono text-xs text-neutral-500">ASE-02</span>
        </div>

        <button
          type="button"
          onClick={onOpenDocs}
          className="inline-flex min-h-[42px] items-center rounded-lg border border-white/15 bg-white/[0.03] px-4 font-mono text-xs font-medium tracking-[0.18em] text-neutral-200 backdrop-blur-md transition-all duration-200 ease-out hover:-translate-y-0.5 hover:border-signal hover:bg-signal hover:text-white hover:shadow-[0_10px_28px_-8px_rgba(255,107,0,0.45)]"
        >
          DOCS
        </button>
      </header>

      {/* Enlarged Left Foreground */}
      <section className="relative z-20 mx-auto flex w-full max-w-[1440px] flex-1 flex-col justify-end px-6 pb-8 sm:px-10 sm:pb-12 md:justify-center md:pb-14 lg:px-16">
        <motion.div
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.55, ease: "easeOut" }}
          className="max-w-2xl xl:max-w-[780px]"
        >
          <p className="font-mono text-[11px] tracking-[0.18em] text-neutral-400 sm:text-xs lg:text-[13px]">
            BHARATIYA ANTARIKSH HACKATHON // DUAL-SPACE ENGINE
          </p>

          <h1 className="mt-4 text-4xl font-semibold leading-[1.04] tracking-[-0.025em] text-white sm:text-5xl md:text-6xl lg:text-[66px] xl:text-[74px]">
            See Through Cloud & Darkness.
            <span className="mt-1.5 block text-signal">
              Cross-Modal Orbital Retrieval.
            </span>
          </h1>

          <p className="mt-5 max-w-lg text-sm leading-relaxed text-neutral-300/90 sm:text-base lg:mt-6 lg:max-w-xl lg:text-lg">
            Dual-space retrieval across 15,999 paired SAR & Optical satellite scenes.
          </p>

          {/* Both Transparent Buttons — Pop-up + Turn Signal Orange on Hover */}
          <div className="mt-8 flex flex-col gap-3.5 sm:flex-row sm:items-center sm:gap-4 lg:mt-10">
            <button
              type="button"
              onClick={() => onSelectMode("image")}
              className="group flex min-h-[58px] items-center justify-between gap-5 rounded-xl border border-white/15 bg-white/[0.03] px-6 py-3.5 text-left text-neutral-100 backdrop-blur-md transition-all duration-200 ease-out hover:-translate-y-1 hover:scale-[1.015] hover:border-signal hover:bg-signal hover:text-white hover:shadow-[0_14px_36px_-10px_rgba(255,107,0,0.5)] active:translate-y-0 sm:min-w-[250px] lg:min-h-[66px] lg:min-w-[275px] lg:px-7 lg:py-4"
            >
              <span className="flex items-center gap-3.5">
                <ImageIcon className="h-5 w-5 shrink-0 text-sar transition-colors duration-200 group-hover:text-white" />
                <span>
                  <span className="block text-base font-semibold leading-tight lg:text-[17px]">
                    Image Search
                  </span>
                  <span className="mt-0.5 block font-mono text-[11px] text-neutral-400 transition-colors duration-200 group-hover:text-white/85 lg:text-xs">
                    SAR ↔ OPT
                  </span>
                </span>
              </span>
              <ArrowRight className="h-5 w-5 shrink-0 text-neutral-400 transition-all duration-200 group-hover:translate-x-1 group-hover:text-white" />
            </button>

            <button
              type="button"
              onClick={() => onSelectMode("text")}
              className="group flex min-h-[58px] items-center justify-between gap-5 rounded-xl border border-white/15 bg-white/[0.03] px-6 py-3.5 text-left text-neutral-100 backdrop-blur-md transition-all duration-200 ease-out hover:-translate-y-1 hover:scale-[1.015] hover:border-signal hover:bg-signal hover:text-white hover:shadow-[0_14px_36px_-10px_rgba(255,107,0,0.5)] active:translate-y-0 sm:min-w-[240px] lg:min-h-[66px] lg:min-w-[265px] lg:px-7 lg:py-4"
            >
              <span className="flex items-center gap-3.5">
                <Type className="h-5 w-5 shrink-0 text-opt transition-colors duration-200 group-hover:text-white" />
                <span>
                  <span className="block text-base font-semibold leading-tight lg:text-[17px]">
                    Text Search
                  </span>
                  <span className="mt-0.5 block font-mono text-[11px] text-neutral-400 transition-colors duration-200 group-hover:text-white/85 lg:text-xs">
                    Semantic → OPT
                  </span>
                </span>
              </span>
              <ArrowRight className="h-5 w-5 shrink-0 text-neutral-400 transition-all duration-200 group-hover:translate-x-1 group-hover:text-white" />
            </button>
          </div>
        </motion.div>
      </section>
    </main>
  );
}
