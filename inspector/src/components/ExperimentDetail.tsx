import {
  DATASET_KEYS,
  DATASET_META,
  DatasetKey,
  Experiment,
  StageConfig,
} from '../types';
import {
  formatBpb,
  formatBytes,
  formatDeltaBpb,
  formatDuration,
  formatShortCommit,
  formatTimestamp,
  isValidNumber,
} from '../utils';

interface ExperimentDetailProps {
  experiment: Experiment | null;
  stages: StageConfig[];
  bestExpId: string | null;
  onSelectExp: (expId: string) => void;
}

export function ExperimentDetail({
  experiment,
  stages,
  bestExpId,
  onSelectExp,
}: ExperimentDetailProps) {
  if (!experiment) {
    return (
      <aside className="card detail-card empty-detail">
        <p>Select an experiment from the chart or timeline to inspect details.</p>
      </aside>
    );
  }

  const stageInfo = stages.find((s) => s.stage === experiment.stage);
  const isBest = experiment.exp_id === bestExpId;

  const datasetEntries = DATASET_KEYS.filter(
    (k) => experiment.datasets?.[k] !== undefined,
  );
  // Also include any unexpected extra dataset keys gracefully
  const extraKeys = Object.keys(experiment.datasets ?? {}).filter(
    (k) => !DATASET_KEYS.includes(k as DatasetKey),
  );
  const allDatasetKeys = [...datasetEntries, ...extraKeys];

  let totalRaw = 0;
  let totalComp = 0;
  let totalAccepted = 0;
  let totalSteps = 0;

  for (const key of allDatasetKeys) {
    const ds = experiment.datasets?.[key];
    if (!ds) continue;
    totalRaw += ds.raw_bytes ?? 0;
    totalComp += ds.compressed_bytes ?? 0;
    totalAccepted += ds.accepted_steps ?? 0;
    totalSteps += ds.total_steps ?? 0;
  }

  const compressionRatio =
    totalComp > 0 ? (totalRaw / totalComp).toFixed(2) + '×' : '—';
  const acceptPct =
    totalSteps > 0 ? ((totalAccepted / totalSteps) * 100).toFixed(1) + '%' : '—';

  const deltaClass = !isValidNumber(experiment.delta_bpb)
    ? 'delta-neutral'
    : experiment.delta_bpb < -0.0005
      ? 'delta-good'
      : experiment.delta_bpb > 0.0005
        ? 'delta-bad'
        : 'delta-neutral';

  return (
    <aside className="card detail-card">
      <div className="detail-header">
        <div className="detail-id-row">
          <h2 className="mono">{experiment.exp_id}</h2>
          <span className={`status-pill status-${experiment.status}`}>
            {experiment.status}
          </span>
          <span className="stage-badge-sm">
            Stage {experiment.stage}
            {stageInfo ? ` · ${stageInfo.name}` : ''}
          </span>
          {isBest && <span className="best-pill">★ Best</span>}
        </div>

        <h3 className="detail-title">{experiment.title}</h3>

        <div className="detail-meta-strip">
          <span>
            Commit:{' '}
            <code className="mono">{formatShortCommit(experiment.commit)}</code>
          </span>
          <span>
            Parent:{' '}
            {experiment.parent_exp_id ? (
              <button
                type="button"
                className="parent-link mono"
                onClick={() => onSelectExp(experiment.parent_exp_id!)}
              >
                {experiment.parent_exp_id}
              </button>
            ) : (
              <span className="muted-text">none (root)</span>
            )}
          </span>
          <span>
            Tests:{' '}
            <span
              className={`pytest-badge ${
                experiment.pytest_passed ? 'pass' : 'fail'
              }`}
            >
              {experiment.pytest_passed ? 'pytest passed' : 'pytest failed'}
            </span>
          </span>
          <span className="muted-text">
            {formatTimestamp(experiment.timestamp)}
          </span>
        </div>
      </div>

      <div className="detail-kpi-grid">
        <div className="mini-stat">
          <span className="mini-label">Mean BPB</span>
          <span className="mini-value mono">
            {formatBpb(experiment.mean_bpb)}
          </span>
        </div>
        <div className="mini-stat">
          <span className="mini-label">Delta BPB</span>
          <span className={`mini-value mono ${deltaClass}`}>
            {formatDeltaBpb(experiment.delta_bpb)}
          </span>
        </div>
        <div className="mini-stat">
          <span className="mini-label">Wall Time</span>
          <span className="mini-value mono">
            {formatDuration(experiment.total_wall_s)}
          </span>
        </div>
        <div className="mini-stat">
          <span className="mini-label">Accept Rate</span>
          <span className="mini-value mono">{acceptPct}</span>
        </div>
      </div>

      <div className="detail-section">
        <h4>Hypothesis</h4>
        <p className="detail-prose">
          {experiment.hypothesis || (
            <span className="muted-text">No hypothesis recorded.</span>
          )}
        </p>
      </div>

      <div className="detail-section">
        <h4>Change Summary</h4>
        <p className="detail-prose">
          {experiment.change_summary || (
            <span className="muted-text">No summary recorded.</span>
          )}
        </p>
      </div>

      {experiment.notes && experiment.notes.trim().length > 0 && (
        <div className="detail-section notes-box">
          <h4>Notes</h4>
          <p className="detail-prose">{experiment.notes}</p>
        </div>
      )}

      <div className="detail-section">
        <div className="section-head-row">
          <h4>Per-Dataset Breakdown</h4>
          {totalRaw > 0 && (
            <span className="muted-caption mono">
              {formatBytes(totalComp)} / {formatBytes(totalRaw)} (
              {compressionRatio})
            </span>
          )}
        </div>

        {allDatasetKeys.length === 0 ? (
          <p className="muted-text">
            No per-dataset metrics recorded for this experiment.
          </p>
        ) : (
          <div className="dataset-list">
            {allDatasetKeys.map((key) => {
              const ds = experiment.datasets?.[key];
              if (!ds) return null;
              const meta = DATASET_META[key as DatasetKey];
              const color = meta?.color ?? '#94a3b8';
              const label = meta?.label ?? key;

              const mdl = ds.total_mdl_bpb;
              const unigram = ds.unigram_bpb;
              const vsUnigram =
                isValidNumber(mdl) && isValidNumber(unigram)
                  ? mdl - unigram
                  : null;
              const mdlPct = Math.min(100, Math.max(0, (mdl / 8) * 100));
              const uniPct = Math.min(100, Math.max(0, (unigram / 8) * 100));
              const stepRate =
                ds.total_steps > 0
                  ? `${ds.accepted_steps}/${ds.total_steps} (${Math.round(
                      (ds.accepted_steps / ds.total_steps) * 100,
                    )}%)`
                  : '—';

              return (
                <div key={key} className="dataset-card">
                  <div className="dataset-card-top">
                    <div className="dataset-name">
                      <span
                        className="chip-dot"
                        style={{ backgroundColor: color }}
                      />
                      <span>{label}</span>
                    </div>
                    <div className="dataset-bpb-pair mono">
                      <strong>{formatBpb(mdl)}</strong>
                      <span className="muted-text">
                        vs {formatBpb(unigram)} uni
                      </span>
                      {vsUnigram !== null && (
                        <span
                          className={
                            vsUnigram < 0 ? 'delta-good' : 'delta-bad'
                          }
                        >
                          ({formatDeltaBpb(vsUnigram)})
                        </span>
                      )}
                    </div>
                  </div>

                  {/* Visual bar comparing MDL BPB against Unigram BPB on 0-8 bit scale */}
                  <div
                    className="bpb-bar-track"
                    title={`MDL: ${formatBpb(mdl)} bpb | Unigram: ${formatBpb(unigram)} bpb`}
                  >
                    <div
                      className="bpb-bar-unigram"
                      style={{ width: `${uniPct}%` }}
                    />
                    <div
                      className="bpb-bar-mdl"
                      style={{ width: `${mdlPct}%`, backgroundColor: color }}
                    />
                  </div>

                  <div className="dataset-card-meta mono">
                    <span>
                      Size: {formatBytes(ds.compressed_bytes)} /{' '}
                      {formatBytes(ds.raw_bytes)}
                    </span>
                    <span>Steps: {stepRate}</span>
                    <span>Wall: {formatDuration(ds.wall_s)}</span>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </aside>
  );
}
