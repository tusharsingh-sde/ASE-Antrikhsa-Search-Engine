import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { ArrowLeft, X } from "lucide-react";
import type { HealthResponse, StatsResponse } from "../types/api";

interface InfoDrawerProps {
  open: boolean;
  onClose: () => void;
  health: HealthResponse | null;
  stats: StatsResponse | null;
}

const SECTIONS = [
  { id: "overview", label: "Overview" },
  { id: "architecture", label: "Architecture" },
  { id: "dataset", label: "Dataset & Split" },
  { id: "benchmarks", label: "Benchmarks" },
  { id: "performance", label: "Vectors & Latency" },
  { id: "api", label: "API Reference" },
] as const;

const ABLATION_ROWS = [
  {
    model: "Zero-Shot RemoteCLIP (ViT-B/32)",
    dir: "SAR → OPT",
    r1: "0.09%",
    r5: "0.51%",
    r10: "0.74%",
    r50: "3.48%",
    mrr: "0.0038",
    sim: "0.583",
  },
  {
    model: "Step 2A · Frozen-Space MLP Adapter",
    dir: "SAR → OPT",
    r1: "0.54%",
    r5: "2.44%",
    r10: "3.93%",
    r50: "11.88%",
    mrr: "0.0171",
    sim: "0.255",
  },
  {
    model: "Step 2B · ConvNeXt-Tiny → Frozen CLIP",
    dir: "SAR → OPT",
    r1: "1.61%",
    r5: "4.05%",
    r10: "5.78%",
    r50: "16.50%",
    mrr: "0.0316",
    sim: "0.234",
  },
];

const API_ENDPOINTS = [
  { method: "GET", path: "/api/health", desc: "Runtime device, engine readiness, and gallery status" },
  { method: "GET", path: "/api/stats", desc: "Corpus counts, ROI/season/split breakdown, and checkpoint metrics" },
  { method: "GET", path: "/api/samples", desc: "Fetch random paired SAR/Optical patches (split, season, count)" },
  { method: "POST", path: "/api/search/text", desc: "Natural-language search over Optical imagery via RemoteCLIP" },
  { method: "POST", path: "/api/search/image", desc: "Upload SAR/Optical PNG or JPG (max 5 MB) for cross/same-modal search" },
  { method: "POST", path: "/api/search/sample", desc: "Cached (<5 ms) retrieval by pair_key with exact ground-truth rank" },
  { method: "GET", path: "/gallery/{file}", desc: "Static image serving for 256×256 SAR and Optical patches" },
];

export function InfoDrawer({ open, onClose, health, stats }: InfoDrawerProps) {
  const [activeSection, setActiveSection] = useState<string>("overview");
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener("keydown", onKey);
    };
  }, [open, onClose]);

  const scrollToSection = (id: string) => {
    setActiveSection(id);
    const el = scrollRef.current?.querySelector(`#doc-${id}`);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  };

  const totalPairs = stats?.total_pairs ?? 15999;
  const totalImages = stats?.total_images ?? 31998;
  const totalVectors = totalPairs * 3;
  const trainPairs = stats?.splits?.train ?? 12641;
  const valPairs = stats?.splits?.val ?? 3358;
  const fallPairs = stats?.seasons?.fall ?? 14629;
  const summerPairs = stats?.seasons?.summer ?? 1370;

  const liveSar = stats?.benchmarks?.sar_to_opt;
  const liveOpt = stats?.benchmarks?.opt_to_sar;

  const fmtPct = (v: number | undefined, fallback: string) =>
    v !== undefined ? `${v.toFixed(2)}%` : fallback;
  const fmtDec = (v: number | undefined, digits: number, fallback: string) =>
    v !== undefined ? v.toFixed(digits) : fallback;

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.15 }}
          className="fixed inset-0 z-50 flex flex-col bg-[#08090C] text-neutral-300"
          role="dialog"
          aria-modal="true"
          aria-label="Antriksha Documentation"
        >
          {/* Minimal Doc Header */}
          <header className="shrink-0 border-b border-white/[0.08] bg-[#08090C]">
            <div className="mx-auto flex h-14 max-w-6xl items-center justify-between px-5 sm:px-8">
              <div className="flex items-center gap-3">
                <button
                  type="button"
                  onClick={onClose}
                  className="inline-flex min-h-[36px] items-center gap-2 text-sm text-neutral-400 transition-colors hover:text-white"
                >
                  <ArrowLeft className="h-4 w-4" />
                  <span className="font-medium tracking-[0.12em] text-white">ANTRIKSHA</span>
                </button>
                <span className="text-neutral-700">/</span>
                <span className="text-sm text-neutral-400">Documentation</span>
              </div>

              <button
                type="button"
                onClick={onClose}
                aria-label="Close documentation"
                className="inline-flex h-9 items-center gap-2 rounded-md px-2.5 text-xs text-neutral-400 transition-colors hover:bg-white/[0.05] hover:text-white"
              >
                <span className="hidden font-mono text-[11px] text-neutral-500 sm:inline">ESC</span>
                <X className="h-4 w-4" />
              </button>
            </div>
          </header>

          {/* Scrollable Body */}
          <div ref={scrollRef} className="flex-1 overflow-y-auto">
            <div className="mx-auto flex max-w-6xl gap-12 px-5 py-10 sm:px-8 lg:py-14">
              {/* Desktop Left Table of Contents */}
              <aside className="hidden w-48 shrink-0 lg:block">
                <div className="sticky top-10 space-y-6">
                  <div>
                    <p className="mb-3 text-xs font-medium text-neutral-500">On this page</p>
                    <nav className="flex flex-col space-y-1 border-l border-white/[0.08]">
                      {SECTIONS.map((s) => (
                        <button
                          key={s.id}
                          type="button"
                          onClick={() => scrollToSection(s.id)}
                          className={`-ml-px border-l py-1.5 pl-3.5 text-left text-[13px] transition-colors ${
                            activeSection === s.id
                              ? "border-white text-white"
                              : "border-transparent text-neutral-500 hover:text-neutral-200"
                          }`}
                        >
                          {s.label}
                        </button>
                      ))}
                    </nav>
                  </div>

                  <div className="space-y-1.5 border-t border-white/[0.08] pt-5 font-mono text-[11px] text-neutral-500">
                    <p>Version: ASE-02</p>
                    <p>
                      Backend:{" "}
                      <span className="text-neutral-300">
                        {health?.status === "ok"
                          ? `Online (${health.device})`
                          : "Offline"}
                      </span>
                    </p>
                    <p className="tabular-nums">
                      Vectors: {totalVectors.toLocaleString()}
                    </p>
                  </div>
                </div>
              </aside>

              {/* Main Documentation Column */}
              <article className="min-w-0 max-w-[740px] flex-1 space-y-12 pb-20">
                {/* Title & Overview */}
                <section id="doc-overview" className="scroll-mt-8 space-y-4">
                  <p className="font-mono text-xs text-neutral-500">ASE-02 · Technical Reference</p>
                  <h1 className="text-3xl font-semibold tracking-tight text-white sm:text-4xl">
                    Antriksha Search Engine
                  </h1>
                  <p className="text-[15px] leading-7 text-neutral-300">
                    Antriksha Search Engine (ASE-02) is a dual-space satellite image retrieval
                    system built for cross-modal <code className="font-mono text-[13px] text-neutral-100">SAR ↔ Optical</code>{" "}
                    matching and natural-language <code className="font-mono text-[13px] text-neutral-100">Text → Optical</code>{" "}
                    search across {totalPairs.toLocaleString()} paired Sentinel-1 and Sentinel-2 patches (
                    {totalImages.toLocaleString()} images).
                  </p>
                  <p className="text-[15px] leading-7 text-neutral-400">
                    Zero-shot vision-language models like RemoteCLIP work well for semantic text
                    queries over optical imagery, but collapse on raw radar-to-optical retrieval
                    (0.09% R@1 on unseen scenes). ASE resolves this by routing semantic queries and
                    structural cross-sensor queries through two independent L2-normalized 512-D
                    FAISS spaces.
                  </p>
                </section>

                <hr className="border-white/[0.08]" />

                {/* Architecture */}
                <section id="doc-architecture" className="scroll-mt-8 space-y-4">
                  <h2 className="text-xl font-semibold tracking-tight text-white">Architecture</h2>
                  <p className="text-[15px] leading-7 text-neutral-400">
                    The FastAPI backend preloads both encoders at startup and maintains three exact
                    inner-product indexes (<code className="font-mono text-[13px] text-neutral-200">faiss.IndexFlatIP</code>)
                    in memory. Metadata filters (ROI, season, split) are applied inside FAISS via{" "}
                    <code className="font-mono text-[13px] text-neutral-200">IDSelectorArray</code>{" "}
                    without duplicating vector matrices in RAM.
                  </p>

                  <pre className="overflow-x-auto rounded-lg border border-white/[0.08] bg-[#0D0F14] p-4 font-mono text-xs leading-6 text-neutral-300">
{`Query
 ├─ POST /api/search/text
 │    └─ RemoteCLIP (ViT-B/32, frozen) ──► 512-D L2 ──► FAISS FlatIP (15,999 OPT)
 │
 └─ POST /api/search/image | /api/search/sample
      └─ Symmetric Dual ConvNeXt-Tiny  ──► 512-D L2 ──► FAISS FlatIP (15,999 SAR / OPT)
           ├─ SAR Branch  (256×256 input, InfoNCE trained)
           └─ OPT Branch  (256×256 input, InfoNCE trained)
                │
                ▼
      IDSelectorArray Filter (ROI · Season · Split) + Exact Ground-Truth Rank`}
                  </pre>

                  <div className="space-y-2 text-[14px] leading-6 text-neutral-400">
                    <p>
                      <strong className="font-medium text-neutral-200">Semantic space:</strong>{" "}
                      RemoteCLIP ViT-B/32 built directly from local weights (no runtime OpenAI
                      download). Handles free-form terrain descriptions against optical imagery.
                    </p>
                    <p>
                      <strong className="font-medium text-neutral-200">Structural space:</strong>{" "}
                      Two separate <code className="font-mono text-[13px] text-neutral-200">convnext_tiny.fb_in22k_ft_in1k</code>{" "}
                      branches (one for SAR backscatter, one for Optical RGB) trained jointly with
                      Symmetric InfoNCE loss, synchronized D4 dihedral flips/rotations, and
                      independent SAR speckle jitter.
                    </p>
                  </div>
                </section>

                <hr className="border-white/[0.08]" />

                {/* Dataset & Split */}
                <section id="doc-dataset" className="scroll-mt-8 space-y-4">
                  <h2 className="text-xl font-semibold tracking-tight text-white">
                    Dataset & Evaluation Split
                  </h2>
                  <p className="text-[15px] leading-7 text-neutral-400">
                    Indexed imagery comes from paired <strong className="font-medium text-neutral-200">SEN12MS</strong>{" "}
                    patches (Sentinel-1 C-Band SAR + Sentinel-2 Optical RGB at{" "}
                    <code className="font-mono text-[13px] text-neutral-200">256×256</code> PNG).
                    Random patch-level splits leak spatial context across neighbouring tiles, so all
                    training and benchmarks enforce a strict{" "}
                    <strong className="font-medium text-neutral-200">scene-disjoint split</strong>{" "}
                    across the 30 geographic scenes.
                  </p>

                  <div className="overflow-x-auto">
                    <table className="w-full border-collapse text-left text-sm">
                      <thead>
                        <tr className="border-b border-white/[0.1] font-mono text-xs text-neutral-500">
                          <th className="py-2.5 pr-4 font-medium">Split</th>
                          <th className="py-2.5 px-4 font-medium">Scenes</th>
                          <th className="py-2.5 px-4 text-right font-medium">Paired Patches</th>
                          <th className="py-2.5 px-4 text-right font-medium">Total Images</th>
                          <th className="py-2.5 pl-4 text-right font-medium">Share</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/[0.06] font-mono text-xs text-neutral-300 tabular-nums">
                        <tr>
                          <td className="py-2.5 pr-4 font-sans text-sm text-neutral-200">Train</td>
                          <td className="py-2.5 px-4 text-neutral-400">26 scenes</td>
                          <td className="py-2.5 px-4 text-right">{trainPairs.toLocaleString()}</td>
                          <td className="py-2.5 px-4 text-right">
                            {(trainPairs * 2).toLocaleString()}
                          </td>
                          <td className="py-2.5 pl-4 text-right text-neutral-400">79.0%</td>
                        </tr>
                        <tr>
                          <td className="py-2.5 pr-4 font-sans text-sm text-neutral-200">
                            Validation (Unseen)
                          </td>
                          <td className="py-2.5 px-4 text-neutral-400">
                            4 scenes (s145, s67, s71, s72)
                          </td>
                          <td className="py-2.5 px-4 text-right text-white">
                            {valPairs.toLocaleString()}
                          </td>
                          <td className="py-2.5 px-4 text-right">
                            {(valPairs * 2).toLocaleString()}
                          </td>
                          <td className="py-2.5 pl-4 text-right text-neutral-400">21.0%</td>
                        </tr>
                        <tr>
                          <td className="py-2.5 pr-4 font-sans text-sm font-medium text-white">
                            Total
                          </td>
                          <td className="py-2.5 px-4 text-neutral-400">30 scenes</td>
                          <td className="py-2.5 px-4 text-right font-medium text-white">
                            {totalPairs.toLocaleString()}
                          </td>
                          <td className="py-2.5 px-4 text-right font-medium text-white">
                            {totalImages.toLocaleString()}
                          </td>
                          <td className="py-2.5 pl-4 text-right text-neutral-400">100%</td>
                        </tr>
                      </tbody>
                    </table>
                  </div>

                  <p className="font-mono text-xs text-neutral-500 tabular-nums">
                    Distribution: ROIs1970 / Fall ({fallPairs.toLocaleString()} pairs) · ROIs1868 /
                    Summer ({summerPairs.toLocaleString()} pairs).
                  </p>
                </section>

                <hr className="border-white/[0.08]" />

                {/* Benchmarks */}
                <section id="doc-benchmarks" className="scroll-mt-8 space-y-4">
                  <h2 className="text-xl font-semibold tracking-tight text-white">
                    Accuracy & Ablation Benchmarks
                  </h2>
                  <p className="text-[15px] leading-7 text-neutral-400">
                    Exact nearest-neighbor cosine retrieval evaluated across all{" "}
                    <span className="font-mono text-neutral-200">{valPairs.toLocaleString()}</span>{" "}
                    held-out validation pairs. Symmetric Dual ConvNeXt-Tiny (Epoch 16) improves R@1
                    by <strong className="font-medium text-white">~24×</strong> and R@10 by{" "}
                    <strong className="font-medium text-white">~15×</strong> over zero-shot
                    RemoteCLIP.
                  </p>

                  <div className="overflow-x-auto">
                    <table className="w-full border-collapse text-left text-sm">
                      <thead>
                        <tr className="border-b border-white/[0.1] font-mono text-xs text-neutral-500">
                          <th className="py-2.5 pr-4 font-medium">Stage / Model</th>
                          <th className="py-2.5 px-3 font-medium">Route</th>
                          <th className="py-2.5 px-3 text-right font-medium">R@1</th>
                          <th className="py-2.5 px-3 text-right font-medium">R@5</th>
                          <th className="py-2.5 px-3 text-right font-medium">R@10</th>
                          <th className="py-2.5 px-3 text-right font-medium">R@50</th>
                          <th className="py-2.5 px-3 text-right font-medium">MRR@50</th>
                          <th className="py-2.5 pl-3 text-right font-medium">True Sim</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/[0.06] font-mono text-xs text-neutral-400 tabular-nums">
                        {ABLATION_ROWS.map((row) => (
                          <tr key={row.model}>
                            <td className="py-2.5 pr-4 font-sans text-sm text-neutral-300">
                              {row.model}
                            </td>
                            <td className="py-2.5 px-3">{row.dir}</td>
                            <td className="py-2.5 px-3 text-right">{row.r1}</td>
                            <td className="py-2.5 px-3 text-right">{row.r5}</td>
                            <td className="py-2.5 px-3 text-right">{row.r10}</td>
                            <td className="py-2.5 px-3 text-right">{row.r50}</td>
                            <td className="py-2.5 px-3 text-right">{row.mrr}</td>
                            <td className="py-2.5 pl-3 text-right">{row.sim}</td>
                          </tr>
                        ))}
                        <tr className="bg-white/[0.02] text-white">
                          <td className="py-2.5 pr-4 font-sans text-sm font-medium">
                            Step 2C · Dual ConvNeXt-Tiny (Ep 16)
                          </td>
                          <td className="py-2.5 px-3">SAR → OPT</td>
                          <td className="py-2.5 px-3 text-right font-medium">
                            {fmtPct(liveSar?.["R@1"], "2.14%")}
                          </td>
                          <td className="py-2.5 px-3 text-right">
                            {fmtPct(liveSar?.["R@5"], "6.94%")}
                          </td>
                          <td className="py-2.5 px-3 text-right font-medium">
                            {fmtPct(liveSar?.["R@10"], "11.35%")}
                          </td>
                          <td className="py-2.5 px-3 text-right">
                            {fmtPct(liveSar?.["R@50"], "25.49%")}
                          </td>
                          <td className="py-2.5 px-3 text-right">
                            {fmtDec(liveSar?.["MRR@50"], 4, "0.0505")}
                          </td>
                          <td className="py-2.5 pl-3 text-right">
                            {fmtDec(liveSar?.true_sim, 3, "0.853")}
                          </td>
                        </tr>
                        <tr className="bg-white/[0.02] text-neutral-200">
                          <td className="py-2.5 pr-4 font-sans text-sm font-medium">
                            Step 2C · Dual ConvNeXt-Tiny (Ep 16)
                          </td>
                          <td className="py-2.5 px-3">OPT → SAR</td>
                          <td className="py-2.5 px-3 text-right font-medium">
                            {fmtPct(liveOpt?.["R@1"], "2.17%")}
                          </td>
                          <td className="py-2.5 px-3 text-right">
                            {fmtPct(liveOpt?.["R@5"], "6.67%")}
                          </td>
                          <td className="py-2.5 px-3 text-right font-medium">
                            {fmtPct(liveOpt?.["R@10"], "10.51%")}
                          </td>
                          <td className="py-2.5 px-3 text-right">
                            {fmtPct(liveOpt?.["R@50"], "25.49%")}
                          </td>
                          <td className="py-2.5 px-3 text-right">
                            {fmtDec(liveOpt?.["MRR@50"], 4, "0.0490")}
                          </td>
                          <td className="py-2.5 pl-3 text-right">
                            {fmtDec(liveOpt?.true_sim, 3, "0.853")}
                          </td>
                        </tr>
                      </tbody>
                    </table>
                  </div>
                </section>

                <hr className="border-white/[0.08]" />

                {/* Vectors, Latency & Hardening */}
                <section id="doc-performance" className="scroll-mt-8 space-y-4">
                  <h2 className="text-xl font-semibold tracking-tight text-white">
                    Vectors, Latency & Hardening
                  </h2>
                  <p className="text-[15px] leading-7 text-neutral-400">
                    Measured directly on CPU (Intel Core i5-12500H) against the full{" "}
                    {totalPairs.toLocaleString()}-pair corpus. Single-copy FAISS indexing keeps
                    engine RAM at ~1.59 GB and cold boot at ~2.3 seconds.
                  </p>

                  <div className="overflow-x-auto">
                    <table className="w-full border-collapse text-left text-sm">
                      <thead>
                        <tr className="border-b border-white/[0.1] font-mono text-xs text-neutral-500">
                          <th className="py-2.5 pr-4 font-medium">Metric</th>
                          <th className="py-2.5 px-4 font-medium">Observed Value</th>
                          <th className="py-2.5 pl-4 font-medium">Notes</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/[0.06] text-xs text-neutral-400">
                        <tr>
                          <td className="py-2.5 pr-4 text-sm text-neutral-200">Indexed vectors</td>
                          <td className="py-2.5 px-4 font-mono text-neutral-100 tabular-nums">
                            {totalVectors.toLocaleString()} (512-D)
                          </td>
                          <td className="py-2.5 pl-4">
                            3 spaces: Semantic OPT, Structural SAR, Structural OPT
                          </td>
                        </tr>
                        <tr>
                          <td className="py-2.5 pr-4 text-sm text-neutral-200">
                            1-click sample search
                          </td>
                          <td className="py-2.5 px-4 font-mono text-neutral-100 tabular-nums">
                            ~3.7 ms (&lt; 5 ms)
                          </td>
                          <td className="py-2.5 pl-4">
                            Reconstructs precomputed vector directly from FAISS
                          </td>
                        </tr>
                        <tr>
                          <td className="py-2.5 pr-4 text-sm text-neutral-200">
                            Exact FAISS search
                          </td>
                          <td className="py-2.5 px-4 font-mono text-neutral-100 tabular-nums">
                            3 – 12 ms
                          </td>
                          <td className="py-2.5 pl-4">
                            IndexFlatIP inner product over 15,999 L2 vectors
                          </td>
                        </tr>
                        <tr>
                          <td className="py-2.5 pr-4 text-sm text-neutral-200">
                            Live CPU encode + search
                          </td>
                          <td className="py-2.5 px-4 font-mono text-neutral-100 tabular-nums">
                            ~50 – 180 ms
                          </td>
                          <td className="py-2.5 pl-4">
                            Text (~45–150 ms) · Image upload (~75–180 ms)
                          </td>
                        </tr>
                        <tr>
                          <td className="py-2.5 pr-4 text-sm text-neutral-200">Security & QA</td>
                          <td className="py-2.5 px-4 font-mono text-neutral-100">
                            19/19 pytest · 0 Bandit
                          </td>
                          <td className="py-2.5 pl-4">
                            weights_only=True, 5 MB upload cap, 16M px guard, slowapi rate limits
                          </td>
                        </tr>
                      </tbody>
                    </table>
                  </div>
                </section>

                <hr className="border-white/[0.08]" />

                {/* API Reference */}
                <section id="doc-api" className="scroll-mt-8 space-y-4">
                  <h2 className="text-xl font-semibold tracking-tight text-white">API Reference</h2>
                  <p className="text-[15px] leading-7 text-neutral-400">
                    All endpoints return typed JSON schemas validated by Pydantic v2. Interactive
                    OpenAPI docs are available at <code className="font-mono text-[13px] text-neutral-200">/docs</code>.
                  </p>

                  <div className="overflow-x-auto">
                    <table className="w-full border-collapse text-left text-sm">
                      <thead>
                        <tr className="border-b border-white/[0.1] font-mono text-xs text-neutral-500">
                          <th className="py-2.5 pr-4 font-medium">Method</th>
                          <th className="py-2.5 px-4 font-medium">Endpoint</th>
                          <th className="py-2.5 pl-4 font-medium">Description</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/[0.06] text-xs text-neutral-400">
                        {API_ENDPOINTS.map((ep) => (
                          <tr key={ep.path}>
                            <td className="py-2.5 pr-4 font-mono text-neutral-200">{ep.method}</td>
                            <td className="py-2.5 px-4 font-mono text-neutral-100">{ep.path}</td>
                            <td className="py-2.5 pl-4">{ep.desc}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  <pre className="overflow-x-auto rounded-lg border border-white/[0.08] bg-[#0D0F14] p-4 font-mono text-xs leading-6 text-neutral-300">
{`# Text -> Optical semantic search
curl -X POST http://127.0.0.1:8000/api/search/text \\
  -H "Content-Type: application/json" \\
  -d '{"query": "river winding through dense forest", "top_k": 6, "split": "val"}'

# 1-click cached cross-modal search (SAR -> Optical)
curl -X POST "http://127.0.0.1:8000/api/search/sample?pair_key=ROIs1970_fall_s1_72_p68&query_modality=SAR&top_k=6"`}
                  </pre>
                </section>
              </article>
            </div>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
