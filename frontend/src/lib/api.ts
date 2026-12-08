import type {
  HealthResponse,
  Modality,
  QueryModalityInput,
  RetrievalMode,
  SamplesResponse,
  SearchResponse,
  SeasonFilter,
  SplitFilter,
  StatsResponse,
} from "../types/api";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

export function assetUrl(path: string): string {
  if (!path) return "";
  if (path.startsWith("http://") || path.startsWith("https://")) return path;
  return `${API_BASE}${path.startsWith("/") ? path : `/${path}`}`;
}

async function parseResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") {
        message = body.detail;
      } else if (Array.isArray(body?.detail) && body.detail[0]?.msg) {
        message = body.detail[0].msg;
      }
    } catch {
      // Fallback to status message
    }
    throw new Error(message);
  }
  return res.json() as Promise<T>;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/api/health`);
  return parseResponse<HealthResponse>(res);
}

export async function fetchStats(): Promise<StatsResponse> {
  const res = await fetch(`${API_BASE}/api/stats`);
  return parseResponse<StatsResponse>(res);
}

export async function fetchSamples(params: {
  split?: "val" | "train" | "all";
  count?: number;
  season?: SeasonFilter | "";
}): Promise<SamplesResponse> {
  const qs = new URLSearchParams();
  if (params.split) qs.set("split", params.split);
  if (params.count) qs.set("count", String(params.count));
  if (params.season) qs.set("season", params.season);
  const res = await fetch(`${API_BASE}/api/samples?${qs.toString()}`);
  return parseResponse<SamplesResponse>(res);
}

export async function searchByText(params: {
  query: string;
  top_k: number;
  season?: SeasonFilter | "";
  roi?: string;
  split?: SplitFilter | "";
}): Promise<SearchResponse> {
  const payload: Record<string, unknown> = {
    query: params.query.trim(),
    top_k: params.top_k,
  };
  if (params.season) payload.season = params.season;
  if (params.roi) payload.roi = params.roi;
  if (params.split) payload.split = params.split;

  const res = await fetch(`${API_BASE}/api/search/text`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseResponse<SearchResponse>(res);
}

export async function searchByImage(params: {
  file: File;
  query_modality: QueryModalityInput;
  retrieval_mode: RetrievalMode;
  top_k: number;
  season?: SeasonFilter | "";
  roi?: string;
  split?: SplitFilter | "";
}): Promise<SearchResponse> {
  const form = new FormData();
  form.append("file", params.file);
  form.append("query_modality", params.query_modality);
  form.append("retrieval_mode", params.retrieval_mode);
  form.append("top_k", String(params.top_k));
  if (params.season) form.append("season", params.season);
  if (params.roi) form.append("roi", params.roi);
  if (params.split) form.append("split", params.split);

  const res = await fetch(`${API_BASE}/api/search/image`, {
    method: "POST",
    body: form,
  });
  return parseResponse<SearchResponse>(res);
}

export async function searchBySample(params: {
  pair_key: string;
  query_modality: Modality;
  retrieval_mode: RetrievalMode;
  top_k: number;
  season?: SeasonFilter | "";
  roi?: string;
  split?: SplitFilter | "";
}): Promise<SearchResponse> {
  const qs = new URLSearchParams({
    pair_key: params.pair_key,
    query_modality: params.query_modality,
    retrieval_mode: params.retrieval_mode,
    top_k: String(params.top_k),
  });
  if (params.season) qs.set("season", params.season);
  if (params.roi) qs.set("roi", params.roi);
  if (params.split) qs.set("split", params.split);

  const res = await fetch(`${API_BASE}/api/search/sample?${qs.toString()}`, {
    method: "POST",
  });
  return parseResponse<SearchResponse>(res);
}
