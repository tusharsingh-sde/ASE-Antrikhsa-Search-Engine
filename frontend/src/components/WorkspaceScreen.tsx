import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  ArrowLeft,
  BarChart3,
  Image as ImageIcon,
  RefreshCw,
  Search,
  SlidersHorizontal,
  Type,
  Upload,
  X,
} from "lucide-react";
import {
  assetUrl,
  fetchSamples,
  searchByImage,
  searchBySample,
  searchByText,
} from "../lib/api";
import type {
  Modality,
  QueryModalityInput,
  RetrievalMode,
  SamplePair,
  SearchFilters,
  SearchResponse,
  SearchResultItem,
  SeasonFilter,
  SplitFilter,
  StatsResponse,
} from "../types/api";
import type { DrawerTab } from "./InfoDrawer";
import { LightboxModal } from "./LightboxModal";
import { SplitSliderCard } from "./SplitSliderCard";

interface WorkspaceScreenProps {
  mode: "image" | "text";
  onModeChange: (mode: "image" | "text") => void;
  onBackHome: () => void;
  onOpenDrawer: (tab: DrawerTab) => void;
  stats: StatsResponse | null;
}

const DEFAULT_FILTERS: SearchFilters = {
  retrievalMode: "cross_modal",
  queryModality: "auto",
  split: "",
  season: "",
  roi: "",
  topK: 6,
};

const TEXT_EXAMPLES = [
  "river winding through dense forest",
  "dense urban grid and roads",
  "agricultural fields patchwork",
  "coastline and water body",
];

interface ActiveQueryPreview {
  label: string;
  modality: Modality | "AUTO";
  previewUrl: string;
  source: "sample" | "upload";
  pairKey?: string;
  file?: File;
}

export function WorkspaceScreen({
  mode,
  onModeChange,
  onBackHome,
  onOpenDrawer,
  stats,
}: WorkspaceScreenProps) {
  const [filters, setFilters] = useState<SearchFilters>(DEFAULT_FILTERS);
  const [filtersOpen, setFiltersOpen] = useState(false);

  // Text search state
  const [textQuery, setTextQuery] = useState("");

  // Image search & samples state
  const [samples, setSamples] = useState<SamplePair[]>([]);
  const [samplesLoading, setSamplesLoading] = useState(false);
  const [sampleModality, setSampleModality] = useState<Modality>("SAR");
  const [activeQuery, setActiveQuery] = useState<ActiveQueryPreview | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Shared results state
  const [response, setResponse] = useState<SearchResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [expandedItem, setExpandedItem] = useState<SearchResultItem | null>(null);

  const availableRois = useMemo(
    () => (stats ? Object.keys(stats.rois).sort() : ["ROIs1868", "ROIs1970"]),
    [stats]
  );

  const activeFilterCount = useMemo(() => {
    let count = 0;
    if (filters.split) count++;
    if (filters.season) count++;
    if (filters.roi) count++;
    if (filters.topK !== 6) count++;
    if (mode === "image") {
      if (filters.retrievalMode !== "cross_modal") count++;
      if (filters.queryModality !== "auto") count++;
    }
    return count;
  }, [filters, mode]);

  const loadSamples = useCallback(async () => {
    setSamplesLoading(true);
    try {
      const data = await fetchSamples({ split: "val", count: 6 });
      setSamples(data.samples);
    } catch {
      // Handled silently if backend is unreachable
    } finally {
      setSamplesLoading(false);
    }
  }, []);

  useEffect(() => {
    if (mode === "image" && samples.length === 0) {
      loadSamples();
    }
  }, [mode, samples.length, loadSamples]);

  // Clean up object URLs on replace/unmount
  useEffect(() => {
    const url = activeQuery?.source === "upload" ? activeQuery.previewUrl : null;
    return () => {
      if (url) URL.revokeObjectURL(url);
    };
  }, [activeQuery]);

  const runTextSearch = useCallback(
    async (queryText: string, overrideFilters?: SearchFilters) => {
      const clean = queryText.trim();
      if (clean.length < 2) {
        setError("Enter at least 2 characters to search.");
        return;
      }
      const f = overrideFilters || filters;
      setLoading(true);
      setError(null);
      try {
        const res = await searchByText({
          query: clean,
          top_k: f.topK,
          season: f.season,
          roi: f.roi,
          split: f.split,
        });
        setResponse(res);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Text search failed.");
      } finally {
        setLoading(false);
      }
    },
    [filters]
  );

  const runSampleSearch = useCallback(
    async (sample: SamplePair, modality: Modality, overrideFilters?: SearchFilters) => {
      const f = overrideFilters || filters;
      const previewUrl = assetUrl(modality === "SAR" ? sample.sar_url : sample.opt_url);
      setActiveQuery({
        label: sample.pair_key,
        modality,
        previewUrl,
        source: "sample",
        pairKey: sample.pair_key,
      });
      setLoading(true);
      setError(null);
      try {
        const res = await searchBySample({
          pair_key: sample.pair_key,
          query_modality: modality,
          retrieval_mode: f.retrievalMode,
          top_k: f.topK,
          season: f.season,
          roi: f.roi,
          split: f.split,
        });
        setResponse(res);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Sample retrieval failed.");
      } finally {
        setLoading(false);
      }
    },
    [filters]
  );

  const runUploadSearch = useCallback(
    async (file: File, overrideFilters?: SearchFilters) => {
      if (file.size > 5 * 1024 * 1024) {
        setError("File exceeds the 5 MB upload limit.");
        return;
      }
      const f = overrideFilters || filters;
      const objUrl = URL.createObjectURL(file);
      const detected: Modality | "AUTO" =
        f.queryModality === "auto"
          ? file.name.toUpperCase().includes("SAR")
            ? "SAR"
            : file.name.toUpperCase().includes("OPT")
              ? "OPT"
              : "AUTO"
          : f.queryModality;

      setActiveQuery({
        label: file.name,
        modality: detected,
        previewUrl: objUrl,
        source: "upload",
        file,
      });
      setLoading(true);
      setError(null);
      try {
        const res = await searchByImage({
          file,
          query_modality: f.queryModality,
          retrieval_mode: f.retrievalMode,
          top_k: f.topK,
          season: f.season,
          roi: f.roi,
          split: f.split,
        });
        setResponse(res);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Image upload search failed.");
      } finally {
        setLoading(false);
      }
    },
    [filters]
  );

  const handleFilterUpdate = (patch: Partial<SearchFilters>) => {
    const next = { ...filters, ...patch };
    setFilters(next);

    // Re-run active query seamlessly when filters change
    if (mode === "text" && textQuery.trim().length >= 2 && response) {
      runTextSearch(textQuery, next);
    } else if (mode === "image" && activeQuery) {
      if (activeQuery.source === "sample" && activeQuery.pairKey) {
        const match = samples.find((s) => s.pair_key === activeQuery.pairKey);
        const mod: Modality = activeQuery.modality === "OPT" ? "OPT" : "SAR";
        if (match) {
          runSampleSearch(match, mod, next);
        } else {
          setLoading(true);
          searchBySample({
            pair_key: activeQuery.pairKey,
            query_modality: mod,
            retrieval_mode: next.retrievalMode,
            top_k: next.topK,
            season: next.season,
            roi: next.roi,
            split: next.split,
          })
            .then(setResponse)
            .catch((e) => setError(e instanceof Error ? e.message : "Search failed"))
            .finally(() => setLoading(false));
        }
      } else if (activeQuery.source === "upload" && activeQuery.file) {
        runUploadSearch(activeQuery.file, next);
      }
    }
  };

  const resetFilters = () => handleFilterUpdate(DEFAULT_FILTERS);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) runUploadSearch(file);
    e.target.value = "";
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) runUploadSearch(file);
  };

  const scanlineColor =
    mode === "text" ? "via-opt" : sampleModality === "SAR" ? "via-sar" : "via-opt";

  return (
    <div className="min-h-[100dvh] bg-void text-neutral-100">
      {/* Slim Sticky Header (56px) */}
      <header className="sticky top-0 z-30 border-b border-hairline bg-void/90 backdrop-blur-md">
        <div className="mx-auto flex h-14 max-w-7xl items-center justify-between gap-3 px-4 sm:px-6 lg:px-8">
          <button
            type="button"
            onClick={onBackHome}
            className="inline-flex min-h-[44px] items-center gap-2 text-xs font-medium tracking-[0.14em] text-neutral-300 transition-colors hover:text-white"
          >
            <ArrowLeft className="h-4 w-4 text-neutral-400" />
            <span className="hidden sm:inline">ANTRIKSHA</span>
          </button>

          {/* Segmented Image | Text Toggle */}
          <div className="flex items-center rounded-lg border border-hairline bg-surface p-0.5 text-xs">
            <button
              type="button"
              onClick={() => {
                onModeChange("image");
                setError(null);
              }}
              className={`inline-flex min-h-[36px] items-center gap-1.5 rounded-md px-3.5 font-medium transition-colors ${
                mode === "image"
                  ? "bg-elevated text-white"
                  : "text-neutral-400 hover:text-neutral-200"
              }`}
            >
              <ImageIcon className="h-3.5 w-3.5 text-sar" />
              <span>Image</span>
            </button>
            <button
              type="button"
              onClick={() => {
                onModeChange("text");
                setError(null);
              }}
              className={`inline-flex min-h-[36px] items-center gap-1.5 rounded-md px-3.5 font-medium transition-colors ${
                mode === "text"
                  ? "bg-elevated text-white"
                  : "text-neutral-400 hover:text-neutral-200"
              }`}
            >
              <Type className="h-3.5 w-3.5 text-opt" />
              <span>Text</span>
            </button>
          </div>

          {/* Right Controls: Filters + Benchmarks */}
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setFiltersOpen((v) => !v)}
              className={`relative inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border px-3 text-xs transition-colors ${
                filtersOpen || activeFilterCount > 0
                  ? "border-neutral-600 bg-elevated text-white"
                  : "border-hairline bg-surface text-neutral-300 hover:border-neutral-700 hover:text-white"
              }`}
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Filters</span>
              {activeFilterCount > 0 && (
                <span className="flex h-4 min-w-[16px] items-center justify-center rounded-full bg-signal px-1 font-mono text-[10px] font-semibold text-white">
                  {activeFilterCount}
                </span>
              )}
            </button>

            <button
              type="button"
              onClick={() => onOpenDrawer("benchmarks")}
              aria-label="Open architecture and benchmarks"
              className="flex h-10 w-10 items-center justify-center rounded-lg border border-hairline bg-surface text-neutral-400 transition-colors hover:border-neutral-700 hover:text-white"
            >
              <BarChart3 className="h-4 w-4" />
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 pb-16 pt-5 sm:px-6 lg:px-8">
        {/* Input Bar Container (with subtle radar scanline on loading) */}
        <section className="relative overflow-hidden rounded-xl border border-hairline bg-surface">
          {loading && (
            <div className="pointer-events-none absolute inset-x-0 top-0 z-20 h-[2px] overflow-hidden bg-transparent">
              <div
                className={`h-full w-1/2 bg-gradient-to-r from-transparent ${scanlineColor} to-transparent animate-radar-sweep`}
              />
            </div>
          )}

          {mode === "text" ? (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                runTextSearch(textQuery);
              }}
              className="flex flex-col gap-2.5 p-3 sm:flex-row sm:items-center"
            >
              <div className="relative flex-1">
                <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-neutral-500" />
                <input
                  type="text"
                  value={textQuery}
                  onChange={(e) => setTextQuery(e.target.value)}
                  placeholder="Describe terrain, river networks, urban grid, farmland..."
                  className="h-11 w-full rounded-lg border border-hairline bg-void pl-10 pr-9 text-[16px] text-white placeholder-neutral-500 outline-none transition-colors focus:border-neutral-600"
                />
                {textQuery && (
                  <button
                    type="button"
                    onClick={() => setTextQuery("")}
                    aria-label="Clear text query"
                    className="absolute right-2.5 top-1/2 flex h-7 w-7 -translate-y-1/2 items-center justify-center rounded text-neutral-500 hover:text-white"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>

              <button
                type="submit"
                disabled={loading}
                className="inline-flex min-h-[44px] shrink-0 items-center justify-center gap-2 rounded-lg bg-signal px-5 text-sm font-semibold text-white transition-colors hover:bg-[#ff7d1f] disabled:opacity-50"
              >
                <Search className="h-4 w-4" />
                <span>Search</span>
              </button>
            </form>
          ) : (
            <div className="flex flex-col gap-3 p-3 lg:flex-row lg:items-center">
              {/* Compact Upload Dropzone */}
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOver(true);
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") fileInputRef.current?.click();
                }}
                className={`flex min-h-[60px] flex-1 cursor-pointer items-center gap-3 rounded-lg border border-dashed px-4 py-2.5 transition-colors ${
                  dragOver
                    ? "border-signal bg-signal/5"
                    : "border-hairline bg-void hover:border-neutral-600"
                }`}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  onChange={handleFileChange}
                  className="hidden"
                />
                <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-hairline bg-surface text-neutral-300">
                  <Upload className="h-4 w-4" />
                </div>
                <div className="min-w-0">
                  <p className="truncate text-sm font-medium text-neutral-200">
                    Upload SAR or Optical patch
                  </p>
                  <p className="font-mono text-[11px] text-neutral-500">
                    Drop PNG/JPG (max 5 MB) · or pick an unseen tile
                  </p>
                </div>
              </div>

              {/* Unseen Validation Sample Strip */}
              <div className="flex flex-col gap-2 lg:w-[460px] lg:shrink-0">
                <div className="flex items-center justify-between font-mono text-[11px]">
                  <span className="text-neutral-400">UNSEEN VAL SAMPLES</span>
                  <div className="flex items-center gap-2">
                    <div className="flex overflow-hidden rounded border border-hairline bg-void text-[10px]">
                      {(["SAR", "OPT"] as const).map((m) => (
                        <button
                          key={m}
                          type="button"
                          onClick={() => setSampleModality(m)}
                          className={`px-2 py-1 transition-colors ${
                            sampleModality === m
                              ? m === "SAR"
                                ? "bg-sar/15 text-sar"
                                : "bg-opt/15 text-opt"
                              : "text-neutral-500 hover:text-neutral-200"
                          }`}
                        >
                          {m}
                        </button>
                      ))}
                    </div>
                    <button
                      type="button"
                      onClick={loadSamples}
                      disabled={samplesLoading}
                      aria-label="Shuffle unseen validation samples"
                      className="flex h-7 w-7 items-center justify-center rounded border border-hairline bg-void text-neutral-400 transition-colors hover:border-neutral-600 hover:text-white"
                    >
                      <RefreshCw
                        className={`h-3.5 w-3.5 ${samplesLoading ? "animate-spin" : ""}`}
                      />
                    </button>
                  </div>
                </div>

                <div className="no-scrollbar flex gap-2 overflow-x-auto pb-0.5">
                  {samples.length === 0
                    ? Array.from({ length: 6 }).map((_, i) => (
                        <div
                          key={i}
                          className="h-14 w-14 shrink-0 animate-pulse rounded-lg border border-hairline bg-elevated"
                        />
                      ))
                    : samples.map((sample) => {
                        const isSelected = activeQuery?.pairKey === sample.pair_key;
                        const thumb = assetUrl(
                          sampleModality === "SAR" ? sample.sar_url : sample.opt_url
                        );
                        return (
                          <button
                            key={sample.pair_key}
                            type="button"
                            onClick={() => runSampleSearch(sample, sampleModality)}
                            title={`${sample.pair_key} (${sampleModality})`}
                            className={`group relative h-14 w-14 shrink-0 overflow-hidden rounded-lg border transition-all ${
                              isSelected
                                ? "border-signal ring-1 ring-signal"
                                : "border-hairline hover:border-neutral-500"
                            }`}
                          >
                            <img
                              src={thumb}
                              alt={sample.pair_key}
                              loading="lazy"
                              className="h-full w-full object-cover transition-transform group-hover:scale-105"
                            />
                            <span
                              className={`absolute bottom-0.5 right-0.5 rounded bg-black/80 px-1 font-mono text-[8px] ${
                                sampleModality === "SAR" ? "text-sar" : "text-opt"
                              }`}
                            >
                              {sampleModality}
                            </span>
                          </button>
                        );
                      })}
                </div>
              </div>
            </div>
          )}

          {/* Active Image Query Preview Chip */}
          {mode === "image" && activeQuery && (
            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-hairline bg-void/60 px-3.5 py-2 font-mono text-xs">
              <div className="flex min-w-0 items-center gap-2.5">
                <img
                  src={activeQuery.previewUrl}
                  alt={activeQuery.label}
                  className="h-8 w-8 rounded border border-hairline object-cover"
                />
                <span className="truncate text-neutral-300">{activeQuery.label}</span>
                <span
                  className={`rounded px-1.5 py-0.5 text-[10px] ${
                    activeQuery.modality === "SAR"
                      ? "bg-sar/15 text-sar"
                      : activeQuery.modality === "OPT"
                        ? "bg-opt/15 text-opt"
                        : "bg-white/10 text-neutral-300"
                  }`}
                >
                  {activeQuery.modality}
                </span>
              </div>
              <button
                type="button"
                onClick={() => {
                  setActiveQuery(null);
                  setResponse(null);
                  setError(null);
                }}
                className="inline-flex min-h-[32px] items-center gap-1 rounded px-2 text-neutral-400 hover:bg-white/5 hover:text-white"
              >
                <X className="h-3.5 w-3.5" />
                <span>Clear</span>
              </button>
            </div>
          )}
        </section>

        {/* Desktop Inline Filter Row (Collapsible) */}
        <AnimatePresence>
          {filtersOpen && (
            <motion.section
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: "auto" }}
              exit={{ opacity: 0, height: 0 }}
              className="hidden overflow-hidden md:block"
            >
              <div className="mt-3 flex flex-wrap items-center gap-2.5 rounded-xl border border-hairline bg-surface/80 px-3.5 py-2.5 font-mono text-xs">
                {mode === "image" && (
                  <>
                    <FilterSelect
                      label="Mode"
                      value={filters.retrievalMode}
                      onChange={(v) =>
                        handleFilterUpdate({ retrievalMode: v as RetrievalMode })
                      }
                      options={[
                        { value: "cross_modal", label: "Cross-Modal" },
                        { value: "same_modal", label: "Same-Modal" },
                      ]}
                    />
                    <FilterSelect
                      label="Sensor"
                      value={filters.queryModality}
                      onChange={(v) =>
                        handleFilterUpdate({ queryModality: v as QueryModalityInput })
                      }
                      options={[
                        { value: "auto", label: "Auto" },
                        { value: "SAR", label: "SAR" },
                        { value: "OPT", label: "Optical" },
                      ]}
                    />
                  </>
                )}

                <FilterSelect
                  label="Split"
                  value={filters.split}
                  onChange={(v) => handleFilterUpdate({ split: v as SplitFilter | "" })}
                  options={[
                    { value: "", label: "All" },
                    { value: "val", label: "Unseen Val" },
                    { value: "train", label: "Train" },
                  ]}
                />

                <FilterSelect
                  label="Season"
                  value={filters.season}
                  onChange={(v) => handleFilterUpdate({ season: v as SeasonFilter | "" })}
                  options={[
                    { value: "", label: "All" },
                    { value: "fall", label: "Fall" },
                    { value: "summer", label: "Summer" },
                  ]}
                />

                <FilterSelect
                  label="ROI"
                  value={filters.roi}
                  onChange={(v) => handleFilterUpdate({ roi: v })}
                  options={[
                    { value: "", label: "All" },
                    ...availableRois.map((r) => ({ value: r, label: r })),
                  ]}
                />

                <FilterSelect
                  label="Top-K"
                  value={String(filters.topK)}
                  onChange={(v) => handleFilterUpdate({ topK: Number(v) })}
                  options={[
                    { value: "6", label: "6" },
                    { value: "9", label: "9" },
                    { value: "12", label: "12" },
                  ]}
                />

                {activeFilterCount > 0 && (
                  <button
                    type="button"
                    onClick={resetFilters}
                    className="ml-auto text-neutral-400 underline-offset-4 hover:text-white hover:underline"
                  >
                    Reset
                  </button>
                )}
              </div>
            </motion.section>
          )}
        </AnimatePresence>

        {/* Mobile Bottom-Sheet Filters */}
        <AnimatePresence>
          {filtersOpen && (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="fixed inset-0 z-40 flex items-end bg-black/70 backdrop-blur-sm md:hidden"
              onClick={() => setFiltersOpen(false)}
            >
              <motion.div
                initial={{ y: "100%" }}
                animate={{ y: 0 }}
                exit={{ y: "100%" }}
                transition={{ type: "spring", damping: 30, stiffness: 320 }}
                onClick={(e) => e.stopPropagation()}
                className="w-full rounded-t-2xl border-t border-hairline bg-surface p-5 pb-8"
              >
                <div className="mb-4 flex items-center justify-between">
                  <span className="font-mono text-xs tracking-wider text-neutral-300">
                    RETRIEVAL FILTERS
                  </span>
                  <div className="flex items-center gap-3">
                    {activeFilterCount > 0 && (
                      <button
                        type="button"
                        onClick={resetFilters}
                        className="font-mono text-xs text-signal"
                      >
                        Reset
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => setFiltersOpen(false)}
                      className="flex h-9 w-9 items-center justify-center rounded-lg bg-elevated text-neutral-300"
                    >
                      <X className="h-4 w-4" />
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3 font-mono text-xs">
                  {mode === "image" && (
                    <>
                      <FilterSelect
                        fullWidth
                        label="Mode"
                        value={filters.retrievalMode}
                        onChange={(v) =>
                          handleFilterUpdate({ retrievalMode: v as RetrievalMode })
                        }
                        options={[
                          { value: "cross_modal", label: "Cross-Modal" },
                          { value: "same_modal", label: "Same-Modal" },
                        ]}
                      />
                      <FilterSelect
                        fullWidth
                        label="Sensor"
                        value={filters.queryModality}
                        onChange={(v) =>
                          handleFilterUpdate({ queryModality: v as QueryModalityInput })
                        }
                        options={[
                          { value: "auto", label: "Auto" },
                          { value: "SAR", label: "SAR" },
                          { value: "OPT", label: "Optical" },
                        ]}
                      />
                    </>
                  )}
                  <FilterSelect
                    fullWidth
                    label="Split"
                    value={filters.split}
                    onChange={(v) => handleFilterUpdate({ split: v as SplitFilter | "" })}
                    options={[
                      { value: "", label: "All" },
                      { value: "val", label: "Unseen Val" },
                      { value: "train", label: "Train" },
                    ]}
                  />
                  <FilterSelect
                    fullWidth
                    label="Season"
                    value={filters.season}
                    onChange={(v) => handleFilterUpdate({ season: v as SeasonFilter | "" })}
                    options={[
                      { value: "", label: "All" },
                      { value: "fall", label: "Fall" },
                      { value: "summer", label: "Summer" },
                    ]}
                  />
                  <FilterSelect
                    fullWidth
                    label="ROI"
                    value={filters.roi}
                    onChange={(v) => handleFilterUpdate({ roi: v })}
                    options={[
                      { value: "", label: "All" },
                      ...availableRois.map((r) => ({ value: r, label: r })),
                    ]}
                  />
                  <FilterSelect
                    fullWidth
                    label="Top-K"
                    value={String(filters.topK)}
                    onChange={(v) => handleFilterUpdate({ topK: Number(v) })}
                    options={[
                      { value: "6", label: "6" },
                      { value: "9", label: "9" },
                      { value: "12", label: "12" },
                    ]}
                  />
                </div>
              </motion.div>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Error Banner */}
        {error && (
          <div className="mt-4 flex items-center justify-between rounded-lg border border-red-500/30 bg-red-500/10 px-4 py-2.5 font-mono text-xs text-red-300">
            <span>{error}</span>
            <button type="button" onClick={() => setError(null)} className="ml-3 text-red-200">
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {/* Quiet Single-Line Telemetry Bar */}
        {response && !loading && (
          <div className="mt-5 flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-xs text-neutral-400">
            <span className="text-neutral-200">{response.route}</span>
            <span className="text-neutral-600">·</span>
            <span>
              {response.engine === "structural_dual_convnext"
                ? "Dual ConvNeXt-Tiny"
                : "RemoteCLIP ViT-B/32"}
            </span>
            <span className="text-neutral-600">·</span>
            <span className="tabular-nums">
              {response.total_candidates.toLocaleString()} candidates
            </span>
            <span className="text-neutral-600">·</span>
            <span className="tabular-nums">
              {response.latency.encode_ms}ms encode / {response.latency.search_ms}ms FAISS
            </span>
            {response.ground_truth_rank != null && (
              <>
                <span className="text-neutral-600">·</span>
                <span
                  className={`tabular-nums ${
                    response.ground_truth_rank <= response.results.length
                      ? "font-medium text-signal"
                      : "text-neutral-300"
                  }`}
                >
                  GT Rank #{response.ground_truth_rank}
                </span>
              </>
            )}
          </div>
        )}

        {/* Results Grid / Skeletons / Empty State */}
        <section className="mt-4">
          {loading ? (
            <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3">
              {Array.from({ length: filters.topK }).map((_, idx) => (
                <div
                  key={idx}
                  className="overflow-hidden rounded-xl border border-hairline bg-surface"
                >
                  <div className="relative aspect-square w-full bg-[#07090D]">
                    <div
                      className="h-full w-full opacity-25"
                      style={{
                        backgroundImage:
                          "linear-gradient(to right, #1A1E26 1px, transparent 1px), linear-gradient(to bottom, #1A1E26 1px, transparent 1px)",
                        backgroundSize: "32px 32px",
                      }}
                    />
                    <div className="absolute inset-0 animate-pulse bg-white/[0.02]" />
                  </div>
                  <div className="flex items-center justify-between border-t border-hairline px-3.5 py-3">
                    <div className="h-3 w-36 animate-pulse rounded bg-elevated" />
                    <div className="h-3 w-12 animate-pulse rounded bg-elevated" />
                  </div>
                </div>
              ))}
            </div>
          ) : response && response.results.length > 0 ? (
            <motion.div
              key={`${response.route}-${response.results[0]?.pair_key}-${response.total_candidates}`}
              initial="hidden"
              animate="visible"
              variants={{
                hidden: {},
                visible: { transition: { staggerChildren: 0.045 } },
              }}
              className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3"
            >
              {response.results.map((item) => (
                <motion.div
                  key={`${item.pair_key}-${item.rank}`}
                  variants={{
                    hidden: { opacity: 0, y: 12 },
                    visible: { opacity: 1, y: 0, transition: { duration: 0.28 } },
                  }}
                >
                  <SplitSliderCard item={item} onExpand={setExpandedItem} />
                </motion.div>
              ))}
            </motion.div>
          ) : response && response.results.length === 0 ? (
            <div className="flex flex-col items-center justify-center rounded-xl border border-hairline bg-surface/50 px-6 py-20 text-center">
              <p className="text-sm text-neutral-300">No tiles matched the active filters.</p>
              <button
                type="button"
                onClick={resetFilters}
                className="mt-3 font-mono text-xs text-signal hover:underline"
              >
                Reset filters
              </button>
            </div>
          ) : (
            /* Clean Empty State */
            <div className="flex flex-col items-center justify-center rounded-xl border border-hairline/70 bg-surface/30 px-5 py-20 text-center">
              {mode === "text" ? (
                <>
                  <p className="font-mono text-[11px] tracking-wider text-neutral-500">
                    REMOTECLIP SEMANTIC SPACE · 15,999 OPTICAL TILES
                  </p>
                  <p className="mt-2 max-w-md text-sm text-neutral-400">
                    Search satellite scenes by terrain description, or try a prompt below.
                  </p>
                  <div className="mt-5 flex max-w-xl flex-wrap justify-center gap-2">
                    {TEXT_EXAMPLES.map((prompt) => (
                      <button
                        key={prompt}
                        type="button"
                        onClick={() => {
                          setTextQuery(prompt);
                          runTextSearch(prompt);
                        }}
                        className="min-h-[38px] rounded-lg border border-hairline bg-surface px-3.5 py-2 text-xs text-neutral-300 transition-colors hover:border-neutral-600 hover:text-white"
                      >
                        {prompt}
                      </button>
                    ))}
                  </div>
                </>
              ) : (
                <>
                  <p className="font-mono text-[11px] tracking-wider text-neutral-500">
                    DUAL CONVNEXT-TINY · CROSS-MODAL STRUCTURAL SPACE
                  </p>
                  <p className="mt-2 max-w-md text-sm text-neutral-400">
                    Select any unseen validation tile above for instant retrieval, or upload a
                    SAR/Optical patch to inspect live alignment.
                  </p>
                </>
              )}
            </div>
          )}
        </section>
      </main>

      {/* Full-Screen Split-Slider Lightbox */}
      <LightboxModal item={expandedItem} onClose={() => setExpandedItem(null)} />
    </div>
  );
}

function FilterSelect({
  label,
  value,
  onChange,
  options,
  fullWidth = false,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  options: { value: string; label: string }[];
  fullWidth?: boolean;
}) {
  return (
    <label
      className={`flex items-center justify-between gap-2 rounded-lg border border-hairline bg-void px-2.5 py-1.5 ${
        fullWidth ? "w-full flex-col items-start gap-1 py-2" : ""
      }`}
    >
      <span className="text-[10px] uppercase tracking-wider text-neutral-500">{label}</span>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className={`bg-transparent text-xs text-neutral-200 outline-none ${
          fullWidth ? "w-full text-sm" : ""
        }`}
      >
        {options.map((opt) => (
          <option key={opt.value} value={opt.value} className="bg-[#0B0D11] text-neutral-200">
            {opt.label}
          </option>
        ))}
      </select>
    </label>
  );
}
