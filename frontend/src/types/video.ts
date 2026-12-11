import type { EngineName, VenueGeometry } from "./simulation";

export type DetectionMode = "yolo" | "motion" | "synthetic_markers";

export interface ScenarioResult {
  open_exits: number[];
  blocked_exits: number[];
  cleared: boolean;
  steps: number;
  sim_time: number;
  evacuated: number;
  remaining: number;
  peak_max_density: number;
  peak_mean_density: number;
}

export interface AnalyzeVideoResponse {
  session_id: string;
  venue: VenueGeometry;
  engine: EngineName;
  agent_count: number;
  detection_mode: DetectionMode;
  detection_note: string | null;
  calibration_note: string;
  frame_width: number;
  frame_height: number;
  sampled_frames: number;
  video_url: string;
  preview_url: string;
  results: ScenarioResult[];
  recommended_index: number;
}
