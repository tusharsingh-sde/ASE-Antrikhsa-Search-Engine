import { useEffect } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { X } from "lucide-react";
import type { HealthResponse, StatsResponse } from "../types/api";

export type DrawerTab = "architecture" | "benchmarks";

interface InfoDrawerProps {
  open: boolean;
  tab: DrawerTab;
  onTabChange: (tab: DrawerTab) => void;
  onClose: () => void;
  health: HealthResponse | null;
  stats: StatsResponse | null;
}

const ABLATION_STAGES = [
  { label: "Zero-Shot RemoteCLIP", sub: "ViT-B/32 baseline", r1: 0.09, r10: 0.74 },
  { label: "Step 2A · MLP Adapter", sub: "Frozen CLIP space", r1: 0.54, r10: 3.93 },
  { label: "Step 2B · Asymmetric", sub: "ConvNeXt → Frozen CLIP", r1: 1.61, r10: 5.78 },
  { label: "Step 2C · Dual ConvNeXt", sub: "Symmetric InfoNCE (Locked)", r1: 2.14, r10: 11.35, highlight: true },
];

export function InfoDrawer({
  open,
  tab,
  onTabChange,
  onClose,
  health,
  stats,
}: InfoDrawerProps) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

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
          className="fixed inset-0 z-50 flex items-end justify-end bg-black/70 backdrop-blur-sm md:items-stretch"
          onClick={onClose}
        >
          <motion.aside
            initial={{ y: "100%", x: 0 }}
            animate={{ y: 0, x: 0 }}
            exit={{ y: "100%", x: 0 }}
            transition={{ type: "spring", damping: 32, stiffness: 320 }}
            onClick={(e) => e.stopPropagation()}
            className="flex h-[85dvh] w-full flex-col rounded-t-2xl border-t border-hairline bg-surface md:h-full md:max-w-[480px] md:rounded-none md:border-l md:border-t-0"
          >
            {/* Mobile Drag Indicator */}
            <div className="flex justify-center pt-2.5 md:hidden">
              <div className="h-1 w-10 rounded-full bg-white/15" />
            </div>

            {/* Header + Tabs */}
            <div className="flex items-center justify-between border-b border-hairline px-5 py-3.5">
              <div className="flex items-center gap-1 rounded-lg border border-hairline bg-void p-1 font-mono text-xs">
                {(["architecture", "benchmarks"] as const).map((t) => (
                  <button
                    key={t}
                    type="button"
                    onClick={() => onTabChange(t)}
                    className={`min-h-[34px] rounded-md px-3 capitalize transition-colors ${
                      tab === t
                        ? "bg-elevated text-white"
                        : "text-neutral-400 hover:text-neutral-200"
                    }`}
                  >
                    {t}
                  </button>
                ))}
              </div>
              <button
                type="button"
                onClick={onClose}
                aria-label="Close drawer"
                className="flex h-10 w-10 items-center justify-center rounded-lg text-neutral-400 transition-colors hover:bg-white/5 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {/* Body */}
            <div className="flex-1 space-y-6 overflow-y-auto p-5 text-sm">
              {tab === "architecture" ? (
                <>
                  <div>
                    <p className="font-mono text-[11px] tracking-wider text-neutral-500">
                      DUAL-SPACE RETRIEVAL TOPOLOGY
                    </p>
                    <p className="mt-1.5 leading-relaxed text-neutral-300">
                      ASE decouples natural-language semantic search from radar-to-optical geometry
                      using two dedicated L2-normalized 512-D FAISS vector spaces.
                    </p>
                  </div>

                  {/* Minimal SVG Dual-Space Diagram */}
                  <div className="rounded-xl border border-hairline bg-void p-4">
                    <svg viewBox="0 0 420 205" className="w-full" fill="none">
                      {/* Text Route */}
                      <rect x="8" y="16" width="108" height="44" rx="8" stroke="#10B981" strokeOpacity="0.55" fill="#0B0D11" />
                      <text x="62" y="35" textAnchor="middle" fill="#10B981" fontSize="10" fontFamily="JetBrains Mono">TEXT QUERY</text>
                      <text x="62" y="49" textAnchor="middle" fill="#6B7280" fontSize="8.5" fontFamily="JetBrains Mono">POST /search/text</text>

                      <path d="M116 38 H152" stroke="#10B981" strokeOpacity="0.6" strokeWidth="1.2" />

                      <rect x="152" y="16" width="128" height="44" rx="8" stroke="#1A1E26" fill="#10131A" />
                      <text x="216" y="35" textAnchor="middle" fill="#F3F4F6" fontSize="9.5" fontFamily="JetBrains Mono">RemoteCLIP ViT-B/32</text>
                      <text x="216" y="49" textAnchor="middle" fill="#6B7280" fontSize="8.5" fontFamily="JetBrains Mono">512-D Semantic Space</text>

                      <path d="M280 38 H312" stroke="#10B981" strokeOpacity="0.6" strokeWidth="1.2" />

                      <rect x="312" y="16" width="100" height="44" rx="8" stroke="#1A1E26" fill="#0B0D11" />
                      <text x="362" y="35" textAnchor="middle" fill="#10B981" fontSize="9.5" fontFamily="JetBrains Mono">FAISS FlatIP</text>
                      <text x="362" y="49" textAnchor="middle" fill="#6B7280" fontSize="8.5" fontFamily="JetBrains Mono">15,999 OPT</text>

                      {/* Divider */}
                      <line x1="12" y1="88" x2="408" y2="88" stroke="#1A1E26" strokeDasharray="3 3" />

                      {/* Image Structural Route */}
                      <rect x="8" y="114" width="108" height="48" rx="8" stroke="#F59E0B" strokeOpacity="0.6" fill="#0B0D11" />
                      <text x="62" y="135" textAnchor="middle" fill="#F59E0B" fontSize="10" fontFamily="JetBrains Mono">SAR / OPT TILE</text>
                      <text x="62" y="149" textAnchor="middle" fill="#6B7280" fontSize="8.5" fontFamily="JetBrains Mono">Upload or Sample</text>

                      <path d="M116 138 H152" stroke="#F59E0B" strokeOpacity="0.6" strokeWidth="1.2" />

                      <rect x="152" y="114" width="128" height="48" rx="8" stroke="#FF6B00" strokeOpacity="0.5" fill="#10131A" />
                      <text x="216" y="135" textAnchor="middle" fill="#F3F4F6" fontSize="9.5" fontFamily="JetBrains Mono">Dual ConvNeXt-Tiny</text>
                      <text x="216" y="149" textAnchor="middle" fill="#9CA3AF" fontSize="8.5" fontFamily="JetBrains Mono">InfoNCE · 256×256</text>

                      <path d="M280 138 H312" stroke="#F59E0B" strokeOpacity="0.6" strokeWidth="1.2" />

                      <rect x="312" y="114" width="100" height="48" rx="8" stroke="#1A1E26" fill="#0B0D11" />
                      <text x="362" y="135" textAnchor="middle" fill="#F59E0B" fontSize="9.5" fontFamily="JetBrains Mono">FAISS FlatIP</text>
                      <text x="362" y="49" textAnchor="middle" fill="#6B7280" fontSize="8.5" fontFamily="JetBrains Mono" />
                      <text x="362" y="149" textAnchor="middle" fill="#6B7280" fontSize="8.5" fontFamily="JetBrains Mono">SAR ↔ OPT Pairs</text>

                      {/* Bottom Footer Note */}
                      <text x="210" y="192" textAnchor="middle" fill="#6B7280" fontSize="8.5" fontFamily="JetBrains Mono">
                        IDSelectorArray Metadata Filter (ROI · Season · Unseen Split) + GT Rank
                      </text>
                    </svg>
                  </div>

                  {/* Live Runtime Status */}
                  <div className="space-y-2">
                    <p className="font-mono text-[11px] tracking-wider text-neutral-500">
                      LIVE RUNTIME STATUS
                    </p>
                    <div className="grid grid-cols-2 gap-2.5 font-mono text-xs">
                      <div className="rounded-lg border border-hairline bg-elevated/60 p-3">
                        <p className="text-[10px] text-neutral-500">SEMANTIC ENGINE</p>
                        <p className="mt-1 text-neutral-200">
                          {health?.semantic_engine_ready ? "ONLINE · ViT-B/32" : "OFFLINE"}
                        </p>
                      </div>
                      <div className="rounded-lg border border-hairline bg-elevated/60 p-3">
                        <p className="text-[10px] text-neutral-500">STRUCTURAL ENGINE</p>
                        <p className="mt-1 text-neutral-200">
                          {health?.structural_engine_ready ? "ONLINE · Dual ConvNeXt" : "OFFLINE"}
                        </p>
                      </div>
                      <div className="rounded-lg border border-hairline bg-elevated/60 p-3">
                        <p className="text-[10px] text-neutral-500">INDEXED CORPUS</p>
                        <p className="mt-1 text-neutral-200 tabular-nums">
                          {stats ? `${stats.total_pairs.toLocaleString()} pairs` : "15,999 pairs"}
                        </p>
                      </div>
                      <div className="rounded-lg border border-hairline bg-elevated/60 p-3">
                        <p className="text-[10px] text-neutral-500">RUNTIME DEVICE</p>
                        <p className="mt-1 uppercase text-neutral-200">{health?.device || "—"}</p>
                      </div>
                    </div>
                  </div>
                </>
              ) : (
                <>
                  <div>
                    <p className="font-mono text-[11px] tracking-wider text-neutral-500">
                      UNSEEN SCENE-DISJOINT VALIDATION (3,358 PAIRS)
                    </p>
                    <p className="mt-1.5 leading-relaxed text-neutral-300">
                      Evaluated across 4 held-out geographic scenes (zero spatial leakage).
                      Symmetric Dual ConvNeXt-Tiny delivers{" "}
                      <span className="text-white">~24× R@1</span> and{" "}
                      <span className="text-white">~15× R@10</span> over zero-shot RemoteCLIP.
                    </p>
                  </div>

                  {/* R@10 Progression Bars */}
                  <div className="space-y-3 rounded-xl border border-hairline bg-void p-4">
                    <div className="flex items-center justify-between font-mono text-[11px] text-neutral-400">
                      <span>SAR → OPT ABLATION</span>
                      <span>R@1 / R@10</span>
                    </div>
                    {ABLATION_STAGES.map((stage) => (
                      <div key={stage.label} className="space-y-1.5">
                        <div className="flex items-baseline justify-between gap-2 text-xs">
                          <div>
                            <span
                              className={
                                stage.highlight ? "font-medium text-white" : "text-neutral-300"
                              }
                            >
                              {stage.label}
                            </span>
                            <span className="ml-2 text-[11px] text-neutral-500">{stage.sub}</span>
                          </div>
                          <span
                            className={`shrink-0 font-mono tabular-nums ${
                              stage.highlight ? "text-signal" : "text-neutral-400"
                            }`}
                          >
                            {stage.r1.toFixed(2)}% / {stage.r10.toFixed(2)}%
                          </span>
                        </div>
                        <div className="h-1.5 w-full overflow-hidden rounded-full bg-elevated">
                          <motion.div
                            initial={{ width: 0 }}
                            animate={{ width: `${(stage.r10 / 12) * 100}%` }}
                            transition={{ duration: 0.55, ease: "easeOut" }}
                            className={`h-full rounded-full ${
                              stage.highlight ? "bg-signal" : "bg-neutral-600"
                            }`}
                          />
                        </div>
                      </div>
                    ))}
                  </div>

                  {/* Live Checkpoint Metrics from /api/stats */}
                  <div className="space-y-2.5">
                    <p className="font-mono text-[11px] tracking-wider text-neutral-500">
                      LOCKED CHECKPOINT METRICS (EPOCH 16)
                    </p>
                    <div className="grid grid-cols-2 gap-2.5 font-mono text-xs">
                      <div className="rounded-lg border border-hairline bg-elevated/60 p-3">
                        <p className="text-[10px] text-sar">SAR → OPT</p>
                        <p className="mt-1 text-neutral-200 tabular-nums">
                          R@10: {(liveSar?.["R@10"] ?? 11.35).toFixed(2)}%
                        </p>
                        <p className="text-neutral-400 tabular-nums">
                          R@50: {(liveSar?.["R@50"] ?? 25.49).toFixed(2)}%
                        </p>
                      </div>
                      <div className="rounded-lg border border-hairline bg-elevated/60 p-3">
                        <p className="text-[10px] text-opt">OPT → SAR</p>
                        <p className="mt-1 text-neutral-200 tabular-nums">
                          R@10: {(liveOpt?.["R@10"] ?? 10.51).toFixed(2)}%
                        </p>
                        <p className="text-neutral-400 tabular-nums">
                          R@50: {(liveOpt?.["R@50"] ?? 25.49).toFixed(2)}%
                        </p>
                      </div>
                    </div>
                  </div>
                </>
              )}
            </div>
          </motion.aside>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
