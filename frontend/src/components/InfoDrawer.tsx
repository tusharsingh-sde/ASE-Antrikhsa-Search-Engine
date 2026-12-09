import { useEffect } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { X } from "lucide-react";
import type { HealthResponse, StatsResponse } from "../types/api";

interface InfoDrawerProps {
  open: boolean;
  onClose: () => void;
  health: HealthResponse | null;
  stats: StatsResponse | null;
}

const ABLATION_STAGES = [
  {
    label: "Zero-Shot RemoteCLIP",
    sub: "ViT-B/32 baseline",
    r1: 0.09,
    r5: 0.51,
    r10: 0.74,
    r50: 3.48,
  },
  {
    label: "Step 2A · MLP Adapter",
    sub: "Frozen CLIP space",
    r1: 0.54,
    r5: 2.44,
    r10: 3.93,
    r50: 11.88,
  },
  {
    label: "Step 2B · Asymmetric",
    sub: "ConvNeXt → Frozen CLIP",
    r1: 1.61,
    r5: 4.05,
    r10: 5.78,
    r50: 16.5,
  },
  {
    label: "Step 2C · Dual ConvNeXt-Tiny",
    sub: "Symmetric InfoNCE (Locked)",
    r1: 2.14,
    r5: 6.94,
    r10: 11.35,
    r50: 25.49,
    highlight: true,
  },
];

export function InfoDrawer({ open, onClose, health, stats }: InfoDrawerProps) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  const isOnline = health?.status === "ok";
  const totalPairs = stats?.total_pairs ?? 15999;
  const totalImages = stats?.total_images ?? 31998;
  const totalVectors = totalPairs * 3; // Semantic OPT + Structural SAR + Structural OPT
  const trainPairs = stats?.splits?.train ?? 12641;
  const valPairs = stats?.splits?.val ?? 3358;
  const fallPairs = stats?.seasons?.fall ?? 14629;
  const summerPairs = stats?.seasons?.summer ?? 1370;

  const liveSar = stats?.benchmarks?.sar_to_opt;
  const liveOpt = stats?.benchmarks?.opt_to_sar;

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.18 }}
          className="fixed inset-0 z-50 flex items-end justify-end bg-black/75 backdrop-blur-sm md:items-stretch"
          onClick={onClose}
        >
          <motion.aside
            initial={{ y: "100%", x: 0 }}
            animate={{ y: 0, x: 0 }}
            exit={{ y: "100%", x: 0 }}
            transition={{ type: "spring", damping: 32, stiffness: 320 }}
            onClick={(e) => e.stopPropagation()}
            className="flex h-[88dvh] w-full flex-col rounded-t-2xl border-t border-hairline bg-surface md:h-full md:max-w-[540px] md:rounded-none md:border-l md:border-t-0"
          >
            {/* Mobile Drag Indicator */}
            <div className="flex justify-center pt-2.5 md:hidden">
              <div className="h-1 w-10 rounded-full bg-white/15" />
            </div>

            {/* Sticky Drawer Header */}
            <div className="flex items-center justify-between border-b border-hairline px-5 py-4">
              <div>
                <div className="flex items-center gap-2.5">
                  <span className="font-mono text-xs font-semibold tracking-[0.16em] text-white">
                    ANTRIKSHA // DOCS
                  </span>
                  <span className="inline-flex items-center gap-1.5 rounded bg-elevated px-2 py-0.5 font-mono text-[10px] text-neutral-300">
                    <span
                      className={`h-1.5 w-1.5 rounded-full ${
                        isOnline ? "bg-opt" : "bg-neutral-500"
                      }`}
                    />
                    {isOnline ? `LIVE · ${(health?.device || "cpu").toUpperCase()}` : "OFFLINE"}
                  </span>
                </div>
                <p className="mt-0.5 font-mono text-[11px] text-neutral-500">
                  ASE-02 Technical Reference & Benchmarks
                </p>
              </div>
              <button
                type="button"
                onClick={onClose}
                aria-label="Close documentation"
                className="flex h-10 w-10 items-center justify-center rounded-lg text-neutral-400 transition-colors hover:bg-white/5 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {/* Scrollable Documentation Body */}
            <div className="flex-1 space-y-7 overflow-y-auto px-5 py-6 text-sm">
              {/* 01 // HOW IT WORKS */}
              <section className="space-y-3">
                <p className="font-mono text-[11px] tracking-[0.16em] text-signal">
                  01 // HOW IT WORKS
                </p>
                <p className="leading-relaxed text-neutral-300">
                  ASE-02 decouples natural-language satellite search from cross-sensor radar
                  matching using two dedicated L2-normalized{" "}
                  <span className="font-mono text-white">512-D</span> vector spaces:
                </p>
                <ul className="space-y-2 text-xs leading-relaxed text-neutral-400">
                  <li>
                    <span className="font-mono text-opt">Text → Optical:</span> Frozen{" "}
                    <span className="text-neutral-200">RemoteCLIP (ViT-B/32)</span> encodes terrain
                    descriptions and searches 15,999 Optical tiles by cosine similarity.
                  </li>
                  <li>
                    <span className="font-mono text-sar">SAR ↔ Optical:</span> A{" "}
                    <span className="text-neutral-200">Symmetric Dual ConvNeXt-Tiny</span> (trained
                    with InfoNCE loss at native <span className="font-mono">256×256</span>) aligns
                    microwave radar backscatter geometry directly with optical imagery.
                  </li>
                </ul>

                {/* Minimal Dual-Space Routing Diagram */}
                <div className="rounded-xl border border-hairline bg-void p-3.5">
                  <svg viewBox="0 0 420 198" className="w-full" fill="none">
                    <rect x="8" y="14" width="108" height="44" rx="8" stroke="#10B981" strokeOpacity="0.55" fill="#0B0D11" />
                    <text x="62" y="33" textAnchor="middle" fill="#10B981" fontSize="9.5" fontFamily="JetBrains Mono">TEXT QUERY</text>
                    <text x="62" y="47" textAnchor="middle" fill="#6B7280" fontSize="8" fontFamily="JetBrains Mono">/api/search/text</text>

                    <path d="M116 36 H150" stroke="#10B981" strokeOpacity="0.6" strokeWidth="1.2" />

                    <rect x="150" y="14" width="130" height="44" rx="8" stroke="#1A1E26" fill="#10131A" />
                    <text x="215" y="33" textAnchor="middle" fill="#F3F4F6" fontSize="9.5" fontFamily="JetBrains Mono">RemoteCLIP ViT-B/32</text>
                    <text x="215" y="47" textAnchor="middle" fill="#6B7280" fontSize="8" fontFamily="JetBrains Mono">512-D Semantic Space</text>

                    <path d="M280 36 H312" stroke="#10B981" strokeOpacity="0.6" strokeWidth="1.2" />

                    <rect x="312" y="14" width="100" height="44" rx="8" stroke="#1A1E26" fill="#0B0D11" />
                    <text x="362" y="33" textAnchor="middle" fill="#10B981" fontSize="9.5" fontFamily="JetBrains Mono">FAISS FlatIP</text>
                    <text x="362" y="47" textAnchor="middle" fill="#6B7280" fontSize="8" fontFamily="JetBrains Mono">15,999 OPT</text>

                    <line x1="12" y1="82" x2="408" y2="82" stroke="#1A1E26" strokeDasharray="3 3" />

                    <rect x="8" y="106" width="108" height="48" rx="8" stroke="#F59E0B" strokeOpacity="0.6" fill="#0B0D11" />
                    <text x="62" y="127" textAnchor="middle" fill="#F59E0B" fontSize="9.5" fontFamily="JetBrains Mono">SAR / OPT TILE</text>
                    <text x="62" y="141" textAnchor="middle" fill="#6B7280" fontSize="8" fontFamily="JetBrains Mono">Upload or Sample</text>

                    <path d="M116 130 H150" stroke="#F59E0B" strokeOpacity="0.6" strokeWidth="1.2" />

                    <rect x="150" y="106" width="130" height="48" rx="8" stroke="#FF6B00" strokeOpacity="0.55" fill="#10131A" />
                    <text x="215" y="127" textAnchor="middle" fill="#F3F4F6" fontSize="9.5" fontFamily="JetBrains Mono">Dual ConvNeXt-Tiny</text>
                    <text x="215" y="141" textAnchor="middle" fill="#9CA3AF" fontSize="8" fontFamily="JetBrains Mono">InfoNCE · 256×256</text>

                    <path d="M280 130 H312" stroke="#F59E0B" strokeOpacity="0.6" strokeWidth="1.2" />

                    <rect x="312" y="106" width="100" height="48" rx="8" stroke="#1A1E26" fill="#0B0D11" />
                    <text x="362" y="127" textAnchor="middle" fill="#F59E0B" fontSize="9.5" fontFamily="JetBrains Mono">FAISS FlatIP</text>
                    <text x="362" y="141" textAnchor="middle" fill="#6B7280" fontSize="8" fontFamily="JetBrains Mono">31,998 SAR/OPT</text>

                    <text x="210" y="184" textAnchor="middle" fill="#6B7280" fontSize="8.2" fontFamily="JetBrains Mono">
                      IDSelectorArray Metadata Filter (ROI · Season · Split) + Exact GT Rank
                    </text>
                  </svg>
                </div>
              </section>

              {/* 02 // VECTORS & SEARCH SPEED */}
              <section className="space-y-3 border-t border-hairline pt-6">
                <p className="font-mono text-[11px] tracking-[0.16em] text-signal">
                  02 // VECTORS & SEARCH LATENCY
                </p>
                <div className="grid grid-cols-2 gap-2.5 font-mono text-xs">
                  <div className="rounded-lg border border-hairline bg-void p-3">
                    <p className="text-[10px] text-neutral-500">INDEXED VECTORS</p>
                    <p className="mt-1 text-base font-semibold text-white tabular-nums">
                      {totalVectors.toLocaleString()}
                    </p>
                    <p className="mt-0.5 text-[10px] text-neutral-400">
                      3 × {totalPairs.toLocaleString()} (512-D L2)
                    </p>
                  </div>
                  <div className="rounded-lg border border-hairline bg-void p-3">
                    <p className="text-[10px] text-neutral-500">1-CLICK SAMPLE SEARCH</p>
                    <p className="mt-1 text-base font-semibold text-opt tabular-nums">
                      &lt; 5 ms
                    </p>
                    <p className="mt-0.5 text-[10px] text-neutral-400">
                      ~3.7 ms cached FAISS FlatIP
                    </p>
                  </div>
                  <div className="rounded-lg border border-hairline bg-void p-3">
                    <p className="text-[10px] text-neutral-500">EXACT FAISS SEARCH</p>
                    <p className="mt-1 text-base font-semibold text-white tabular-nums">
                      3 – 12 ms
                    </p>
                    <p className="mt-0.5 text-[10px] text-neutral-400">
                      Cosine IP + IDSelectorArray
                    </p>
                  </div>
                  <div className="rounded-lg border border-hairline bg-void p-3">
                    <p className="text-[10px] text-neutral-500">LIVE CPU ENCODE + SEARCH</p>
                    <p className="mt-1 text-base font-semibold text-white tabular-nums">
                      ~50 – 180 ms
                    </p>
                    <p className="mt-0.5 text-[10px] text-neutral-400">
                      Text (~45–150ms) · Upload (~75–180ms)
                    </p>
                  </div>
                </div>
              </section>

              {/* 03 // DATASET & ZERO-LEAKAGE PROTOCOL */}
              <section className="space-y-3 border-t border-hairline pt-6">
                <p className="font-mono text-[11px] tracking-[0.16em] text-signal">
                  03 // DATASET & SPLIT PROTOCOL
                </p>
                <p className="text-xs leading-relaxed text-neutral-300">
                  Built on paired <span className="text-white">SEN12MS</span> patches (Sentinel-1
                  C-Band SAR + Sentinel-2 Optical RGB, <span className="font-mono">256×256</span>{" "}
                  PNG). All evaluations use a strict{" "}
                  <span className="text-white">scene-disjoint split</span> so adjacent patches from
                  the same satellite pass never leak across train and validation.
                </p>
                <div className="grid grid-cols-2 gap-2.5 font-mono text-xs sm:grid-cols-3">
                  <div className="rounded-lg border border-hairline bg-elevated/50 p-2.5">
                    <p className="text-[10px] text-neutral-500">TOTAL CORPUS</p>
                    <p className="mt-0.5 text-neutral-100 tabular-nums">
                      {totalPairs.toLocaleString()} pairs
                    </p>
                    <p className="text-[10px] text-neutral-500 tabular-nums">
                      {totalImages.toLocaleString()} images
                    </p>
                  </div>
                  <div className="rounded-lg border border-hairline bg-elevated/50 p-2.5">
                    <p className="text-[10px] text-neutral-500">TRAIN (26 SCENES)</p>
                    <p className="mt-0.5 text-neutral-100 tabular-nums">
                      {trainPairs.toLocaleString()} pairs
                    </p>
                    <p className="text-[10px] text-neutral-500">79.0% share</p>
                  </div>
                  <div className="rounded-lg border border-hairline bg-elevated/50 p-2.5">
                    <p className="text-[10px] text-neutral-500">UNSEEN VAL (4 SCENES)</p>
                    <p className="mt-0.5 text-signal tabular-nums">
                      {valPairs.toLocaleString()} pairs
                    </p>
                    <p className="text-[10px] text-neutral-500">s145 · s67 · s71 · s72</p>
                  </div>
                </div>
                <p className="font-mono text-[11px] text-neutral-400 tabular-nums">
                  Seasons: Fall / ROIs1970 ({fallPairs.toLocaleString()}) · Summer / ROIs1868 (
                  {summerPairs.toLocaleString()})
                </p>
              </section>

              {/* 04 // ACCURACY & BENCHMARKS */}
              <section className="space-y-3 border-t border-hairline pt-6">
                <p className="font-mono text-[11px] tracking-[0.16em] text-signal">
                  04 // ACCURACY & ABLATION BENCHMARKS
                </p>
                <p className="text-xs leading-relaxed text-neutral-300">
                  Measured by exact nearest-neighbor retrieval on all{" "}
                  <span className="font-mono text-white">3,358</span> completely unseen validation
                  pairs. Symmetric Dual ConvNeXt-Tiny achieved{" "}
                  <span className="text-white">~24× R@1</span> and{" "}
                  <span className="text-white">~15× R@10</span> over zero-shot RemoteCLIP.
                </p>

                <div className="space-y-3 rounded-xl border border-hairline bg-void p-4">
                  <div className="flex items-center justify-between font-mono text-[10px] text-neutral-500">
                    <span>SAR → OPT PROGRESSION</span>
                    <span>R@1 / R@10 / R@50</span>
                  </div>
                  {ABLATION_STAGES.map((stage) => (
                    <div key={stage.label} className="space-y-1.5">
                      <div className="flex items-baseline justify-between gap-2 text-xs">
                        <div className="min-w-0">
                          <span
                            className={
                              stage.highlight ? "font-medium text-white" : "text-neutral-300"
                            }
                          >
                            {stage.label}
                          </span>
                          <span className="ml-1.5 hidden text-[11px] text-neutral-500 sm:inline">
                            {stage.sub}
                          </span>
                        </div>
                        <span
                          className={`shrink-0 font-mono text-[11px] tabular-nums ${
                            stage.highlight ? "text-signal" : "text-neutral-400"
                          }`}
                        >
                          {stage.r1.toFixed(2)}% / {stage.r10.toFixed(2)}% /{" "}
                          {stage.r50.toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-elevated">
                        <motion.div
                          initial={{ width: 0 }}
                          animate={{ width: `${(stage.r10 / 12) * 100}%` }}
                          transition={{ duration: 0.5, ease: "easeOut" }}
                          className={`h-full rounded-full ${
                            stage.highlight ? "bg-signal" : "bg-neutral-600"
                          }`}
                        />
                      </div>
                    </div>
                  ))}
                </div>

                {/* Locked Checkpoint Bidirectional Summary */}
                <div className="grid grid-cols-2 gap-2.5 font-mono text-xs">
                  <div className="rounded-lg border border-hairline bg-elevated/50 p-3">
                    <p className="text-[10px] text-sar">SAR → OPT (EP 16)</p>
                    <p className="mt-1 text-neutral-200 tabular-nums">
                      R@1: {(liveSar?.["R@1"] ?? 2.14).toFixed(2)}% · R@10:{" "}
                      {(liveSar?.["R@10"] ?? 11.35).toFixed(2)}%
                    </p>
                    <p className="text-neutral-400 tabular-nums">
                      MRR@50: {(liveSar?.["MRR@50"] ?? 0.0505).toFixed(4)} · Sim:{" "}
                      {(liveSar?.true_sim ?? 0.853).toFixed(3)}
                    </p>
                  </div>
                  <div className="rounded-lg border border-hairline bg-elevated/50 p-3">
                    <p className="text-[10px] text-opt">OPT → SAR (EP 16)</p>
                    <p className="mt-1 text-neutral-200 tabular-nums">
                      R@1: {(liveOpt?.["R@1"] ?? 2.17).toFixed(2)}% · R@10:{" "}
                      {(liveOpt?.["R@10"] ?? 10.51).toFixed(2)}%
                    </p>
                    <p className="text-neutral-400 tabular-nums">
                      MRR@50: {(liveOpt?.["MRR@50"] ?? 0.049).toFixed(4)} · Sim:{" "}
                      {(liveOpt?.true_sim ?? 0.853).toFixed(3)}
                    </p>
                  </div>
                </div>
              </section>

              {/* 05 // ENGINEERING STACK */}
              <section className="space-y-2.5 border-t border-hairline pt-6 pb-2">
                <p className="font-mono text-[11px] tracking-[0.16em] text-signal">
                  05 // STACK & HARDENING
                </p>
                <div className="flex flex-wrap gap-1.5 font-mono text-[11px] text-neutral-300">
                  {[
                    "FastAPI",
                    "PyTorch",
                    "FAISS IndexFlatIP",
                    "RemoteCLIP ViT-B/32",
                    "Dual ConvNeXt-Tiny",
                    "React + Three.js",
                    "weights_only=True",
                    "5 MB Upload Guard",
                    "19/19 Pytest · 0 Bandit",
                  ].map((tag) => (
                    <span
                      key={tag}
                      className="rounded-md border border-hairline bg-void px-2.5 py-1"
                    >
                      {tag}
                    </span>
                  ))}
                </div>
              </section>
            </div>
          </motion.aside>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
