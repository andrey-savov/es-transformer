export type ExperimentStatus = 'baseline' | 'keep' | 'discard' | 'crash';

export type DatasetKey =
  | 'repetitive'
  | 'json_records'
  | 'english_text'
  | 'mixed_binary';

export interface StageConfig {
  stage: number;
  name: string;
  input_bytes: number;
  budget_s: number;
}

export interface DatasetMetrics {
  raw_bytes: number;
  compressed_bytes: number;
  total_mdl_bpb: number;
  unigram_bpb: number;
  accepted_steps: number;
  total_steps: number;
  wall_s: number;
}

export interface Experiment {
  exp_id: string;
  parent_exp_id: string | null;
  stage: number;
  status: ExperimentStatus;
  commit: string;
  timestamp: string;
  title: string;
  hypothesis: string;
  change_summary: string;
  mean_bpb: number | null;
  delta_bpb: number | null;
  total_wall_s: number | null;
  pytest_passed: boolean;
  datasets: Partial<Record<DatasetKey, DatasetMetrics>> &
    Record<string, DatasetMetrics | undefined>;
  notes: string;
}

export interface TraceData {
  run_tag: string;
  updated_at: string;
  current_stage: number;
  no_improve_streak: number;
  best_exp_id: string | null;
  best_commit: string | null;
  best_bpb: number | null;
  stages: StageConfig[];
  experiments: Experiment[];
}

export type StageFilter = 'all' | number;
export type StatusFilter = 'all' | ExperimentStatus;

export type SortField =
  | 'exp_id'
  | 'stage'
  | 'status'
  | 'mean_bpb'
  | 'delta_bpb'
  | 'total_wall_s'
  | 'timestamp';

export type SortDirection = 'asc' | 'desc';

export const DATASET_META: Record<
  DatasetKey,
  { label: string; shortLabel: string; color: string }
> = {
  repetitive: {
    label: 'Repetitive',
    shortLabel: 'repetitive',
    color: '#22d3ee',
  },
  json_records: {
    label: 'JSON Records',
    shortLabel: 'json_records',
    color: '#a78bfa',
  },
  english_text: {
    label: 'English Text',
    shortLabel: 'english_text',
    color: '#f472b6',
  },
  mixed_binary: {
    label: 'Mixed Binary',
    shortLabel: 'mixed_binary',
    color: '#fb923c',
  },
};

export const DATASET_KEYS: DatasetKey[] = [
  'repetitive',
  'json_records',
  'english_text',
  'mixed_binary',
];

export const STATUS_COLORS: Record<ExperimentStatus, string> = {
  baseline: '#3b82f6',
  keep: '#10b981',
  discard: '#f59e0b',
  crash: '#ef4444',
};
