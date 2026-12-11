export type EngineName = "sequential" | "openmp" | "cuda";

export interface VenueGeometry {
  id: string;
  width: number;
  height: number;
  walls: [number, number, number, number][];
  obstacles: [number, number, number][];
  exits: [number, number, number, number, number, number, boolean][]; // id,x1,y1,x2,y2,capacity,blocked
  hazards: [number, number, number, number, number, boolean][]; // id,x,y,radius,intensity,active
}

export interface CreateSessionResponse {
  session_id: string;
  venue: VenueGeometry;
  engine: EngineName;
  agent_count: number;
}

export interface AgentArrays {
  count: number;
  pos_x: number[];
  pos_y: number[];
  radius: number[];
  evacuated: number[];
}

export interface StateSnapshot {
  type: "state";
  step: number;
  sim_time: number;
  engine: string;
  last_step_ms: number;
  evacuated: number;
  remaining: number;
  max_density: number;
  mean_density: number;
  running: boolean;
  exit_evacuated_counts: number[];
  agents: AgentArrays;
}

export interface HardwareInfo {
  platform: string;
  python_version: string;
  cuda_available: boolean;
  cuda_device_name: string | null;
  available_engines: EngineName[];
}
