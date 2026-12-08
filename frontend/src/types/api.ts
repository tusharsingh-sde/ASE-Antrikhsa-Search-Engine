export type Modality = "SAR" | "OPT";
export type QueryModalityInput = "auto" | "SAR" | "OPT";
export type RetrievalMode = "cross_modal" | "same_modal";
export type SplitFilter = "train" | "val";
export type SeasonFilter = "summer" | "fall";

export interface HealthResponse {
  status: string;
  device: string;
  semantic_engine_ready: boolean;
  structural_engine_ready: boolean;
  gallery_mounted: boolean;
}

export interface BenchmarkDirectionMetrics {
  "R@1"?: number;
  "R@5"?: number;
  "R@10"?: number;
  "R@50"?: number;
  "MRR@50"?: number;
  true_sim?: number;
  top1_sim?: number;
}

export interface StatsResponse {
  total_pairs: number;
  total_images: number;
  embed_dim: number;
  seasons: Record<string, number>;
  rois: Record<string, number>;
  splits: Record<string, number>;
  val_scenes: string[];
  semantic_engine_ready: boolean;
  structural_engine_ready: boolean;
  benchmarks?: {
    sar_to_opt?: BenchmarkDirectionMetrics;
    opt_to_sar?: BenchmarkDirectionMetrics;
    [key: string]: unknown;
  } | null;
}

export interface SearchResultItem {
  rank: number;
  pair_key: string;
  modality: Modality;
  filename: string;
  image_url: string;
  paired_modality: Modality;
  paired_filename: string;
  paired_image_url: string;
  similarity: number;
  roi: string;
  season: string;
  scene: string;
  patch: string;
  split: SplitFilter;
  is_ground_truth: boolean;
}

export interface LatencyBreakdown {
  encode_ms: number;
  search_ms: number;
  total_ms: number;
}

export interface SearchResponse {
  engine: "semantic_remoteclip" | "structural_dual_convnext";
  route: string;
  query_modality: "TEXT" | "SAR" | "OPT";
  target_modality: Modality;
  total_candidates: number;
  latency: LatencyBreakdown;
  query_pair_key?: string | null;
  ground_truth_rank?: number | null;
  ground_truth_url?: string | null;
  results: SearchResultItem[];
}

export interface SamplePair {
  pair_key: string;
  roi: string;
  season: string;
  scene: string;
  patch: string;
  split: SplitFilter;
  sar_file: string;
  opt_file: string;
  sar_url: string;
  opt_url: string;
}

export interface SamplesResponse {
  split: string;
  count: number;
  samples: SamplePair[];
}

export interface SearchFilters {
  retrievalMode: RetrievalMode;
  queryModality: QueryModalityInput;
  split: SplitFilter | "";
  season: SeasonFilter | "";
  roi: string;
  topK: number;
}
