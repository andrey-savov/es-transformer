import { useMemo, useState } from 'react';
import {
  DATASET_KEYS,
  DATASET_META,
  DatasetKey,
  Experiment,
  STATUS_COLORS,
  StageConfig,
  StageFilter,
} from '../types';
import { formatBpb, formatDeltaBpb, isValidNumber } from '../utils';

interface ProgressionChartProps {
  experiments: Experiment[];
  stages: StageConfig[];
  stageFilter: StageFilter;
  onStageFilterChange: (stage: StageFilter) => void;
  selectedExpId: string | null;
  onSelectExp: (expId: string) => void;
}

const CHART_W = 920;
const CHART_H = 310;
const PAD = { top: 24, right: 28, bottom: 44, left: 58 };
const PLOT_W = CHART_W - PAD.left - PAD.right;
const PLOT_H = CHART_H - PAD.top - PAD.bottom;

export function ProgressionChart({
  experiments,
  stages,
  stageFilter,
  onStageFilterChange,
  selectedExpId,
  onSelectExp,
}: ProgressionChartProps) {
  const [visibleDatasets, setVisibleDatasets] = useState<
    Record<DatasetKey, boolean>
  >({
    repetitive: false,
    json_records: false,
    english_text: false,
    mixed_binary: false,
  });
  const [showBestEnvelope, setShowBestEnvelope] = useState(true);
  const [hoveredExpId, setHoveredExpId] = useState<string | null>(null);

  const toggleDataset = (key: DatasetKey) => {
    setVisibleDatasets((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const activeDatasets = useMemo(
    () => DATASET_KEYS.filter((k) => visibleDatasets[k]),
    [visibleDatasets],
  );

  const filtered = useMemo(() => {
    if (stageFilter === 'all') return experiments;
    return experiments.filter((e) => e.stage === stageFilter);
  }, [experiments, stageFilter]);

  const stageCounts = useMemo(() => {
    const map = new Map<number, number>();
    for (const exp of experiments) {
      map.set(exp.stage, (map.get(exp.stage) ?? 0) + 1);
    }
    return map;
  }, [experiments]);

  const { yMin, yMax, yTicks } = useMemo(() => {
    const values: number[] = [];
    for (const exp of filtered) {
      if (isValidNumber(exp.mean_bpb)) {
        values.push(exp.mean_bpb);
      }
      for (const dk of activeDatasets) {
        const ds = exp.datasets?.[dk];
        if (ds && isValidNumber(ds.total_mdl_bpb)) {
          values.push(ds.total_mdl_bpb);
        }
      }
    }

    if (values.length === 0) {
      return { yMin: 0, yMax: 8, yTicks: [0, 2, 4, 6, 8] };
    }

    let minV = Math.min(...values);
    let maxV = Math.max(...values);

    if (maxV - minV < 0.2) {
      minV = Math.max(0, minV - 0.35);
      maxV = maxV + 0.35;
    } else {
      const span = maxV - minV;
      minV = Math.max(0, minV - span * 0.12);
      maxV = maxV + span * 0.12;
    }

    const tickCount = 5;
    const step = (maxV - minV) / (tickCount - 1);
    const ticks = Array.from({ length: tickCount }, (_, i) => minV + i * step);
    return { yMin: minV, yMax: maxV, yTicks: ticks };
  }, [filtered, activeDatasets]);

  const xForIndex = (idx: number): number => {
    if (filtered.length <= 1) return PAD.left + PLOT_W / 2;
    return PAD.left + (idx / (filtered.length - 1)) * PLOT_W;
  };

  const yForValue = (val: number): number => {
    if (yMax === yMin) return PAD.top + PLOT_H / 2;
    const ratio = (val - yMin) / (yMax - yMin);
    return PAD.top + PLOT_H - ratio * PLOT_H;
  };

  const meanPolyline = useMemo(() => {
    const pts: string[] = [];
    filtered.forEach((exp, i) => {
      if (isValidNumber(exp.mean_bpb)) {
        pts.push(`${xForIndex(i).toFixed(1)},${yForValue(exp.mean_bpb).toFixed(1)}`);
      }
    });
    return pts.join(' ');
  }, [filtered, yMin, yMax]);

  const bestEnvelopePath = useMemo(() => {
    if (!showBestEnvelope) return '';
    let best = Number.POSITIVE_INFINITY;
    const segments: string[] = [];
    let lastX: number | null = null;
    let lastY: number | null = null;

    filtered.forEach((exp, i) => {
      if (exp.status === 'crash' || !isValidNumber(exp.mean_bpb)) return;
      const x = xForIndex(i);
      const nextBest = Math.min(best, exp.mean_bpb);
      const y = yForValue(nextBest);

      if (lastX === null || lastY === null) {
        segments.push(`M ${x.toFixed(1)} ${y.toFixed(1)}`);
      } else {
        segments.push(`L ${x.toFixed(1)} ${lastY.toFixed(1)}`);
        if (nextBest < best) {
          segments.push(`L ${x.toFixed(1)} ${y.toFixed(1)}`);
        }
      }
      best = nextBest;
      lastX = x;
      lastY = y;
    });

    return segments.join(' ');
  }, [filtered, yMin, yMax, showBestEnvelope]);

  const datasetLines = useMemo(() => {
    return activeDatasets.map((dk) => {
      const pts: string[] = [];
      filtered.forEach((exp, i) => {
        const ds = exp.datasets?.[dk];
        if (ds && isValidNumber(ds.total_mdl_bpb)) {
          pts.push(
            `${xForIndex(i).toFixed(1)},${yForValue(ds.total_mdl_bpb).toFixed(1)}`,
          );
        }
      });
      return {
        key: dk,
        color: DATASET_META[dk].color,
        points: pts.join(' '),
      };
    });
  }, [activeDatasets, filtered, yMin, yMax]);

  const hoveredEntry = useMemo(() => {
    if (!hoveredExpId) return null;
    const idx = filtered.findIndex((e) => e.exp_id === hoveredExpId);
    if (idx < 0) return null;
    return { exp: filtered[idx], idx };
  }, [hoveredExpId, filtered]);

  const xLabelStride = Math.max(1, Math.ceil(filtered.length / 10));

  return (
    <section className="card chart-card">
      <div className="card-header chart-header">
        <div className="chart-title-group">
          <h2>BPB Progression</h2>
          <span className="muted-caption">
            Lower is better · Click any point to inspect
          </span>
        </div>

        <div className="stage-tabs" role="tablist" aria-label="Stage filter">
          <button
            type="button"
            role="tab"
            aria-selected={stageFilter === 'all'}
            className={`stage-tab ${stageFilter === 'all' ? 'active' : ''}`}
            onClick={() => onStageFilterChange('all')}
          >
            All <span className="tab-count">{experiments.length}</span>
          </button>
          {stages.map((s) => (
            <button
              key={s.stage}
              type="button"
              role="tab"
              aria-selected={stageFilter === s.stage}
              className={`stage-tab ${stageFilter === s.stage ? 'active' : ''}`}
              onClick={() => onStageFilterChange(s.stage)}
              title={`${s.name} (${s.budget_s}s budget)`}
            >
              Stage {s.stage}{' '}
              <span className="tab-count">{stageCounts.get(s.stage) ?? 0}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="chart-toolbar">
        <div className="dataset-toggles">
          <span className="toolbar-label">Overlays:</span>
          <button
            type="button"
            className={`toggle-chip ${showBestEnvelope ? 'active' : ''}`}
            style={
              showBestEnvelope
                ? { borderColor: '#10b981', color: '#34d399' }
                : undefined
            }
            onClick={() => setShowBestEnvelope((v) => !v)}
          >
            <span
              className="chip-swatch dashed"
              style={{ borderColor: '#10b981' }}
            />
            Best Envelope
          </button>
          {DATASET_KEYS.map((dk) => {
            const meta = DATASET_META[dk];
            const active = visibleDatasets[dk];
            return (
              <button
                key={dk}
                type="button"
                className={`toggle-chip ${active ? 'active' : ''}`}
                style={
                  active
                    ? { borderColor: meta.color, color: meta.color }
                    : undefined
                }
                onClick={() => toggleDataset(dk)}
              >
                <span
                  className="chip-dot"
                  style={{ backgroundColor: meta.color }}
                />
                {meta.shortLabel}
              </button>
            );
          })}
        </div>

        <div className="status-legend">
          {(['baseline', 'keep', 'discard', 'crash'] as const).map((st) => (
            <span key={st} className="legend-item">
              <span
                className={`legend-dot ${st === 'crash' ? 'crash-mark' : ''}`}
                style={{ backgroundColor: STATUS_COLORS[st] }}
              />
              {st}
            </span>
          ))}
        </div>
      </div>

      <div className="chart-container">
        {filtered.length === 0 ? (
          <div className="empty-chart">
            No experiments recorded for{' '}
            {stageFilter === 'all' ? 'this run' : `Stage ${stageFilter}`} yet.
          </div>
        ) : (
          <svg
            className="progression-svg"
            viewBox={`0 0 ${CHART_W} ${CHART_H}`}
            role="img"
            aria-label="Mean bits per byte progression across experiments"
          >
            {/* Horizontal gridlines & Y ticks */}
            {yTicks.map((t, i) => {
              const y = yForValue(t);
              return (
                <g key={i}>
                  <line
                    x1={PAD.left}
                    y1={y}
                    x2={CHART_W - PAD.right}
                    y2={y}
                    stroke="#1e293b"
                    strokeDasharray={i === 0 ? undefined : '3 4'}
                    strokeWidth={1}
                  />
                  <text
                    x={PAD.left - 10}
                    y={y + 4}
                    textAnchor="end"
                    className="axis-label"
                  >
                    {t.toFixed(2)}
                  </text>
                </g>
              );
            })}

            {/* Y-axis title */}
            <text
              x={15}
              y={PAD.top + PLOT_H / 2}
              transform={`rotate(-90 15 ${PAD.top + PLOT_H / 2})`}
              textAnchor="middle"
              className="axis-title"
            >
              bits / byte (BPB)
            </text>

            {/* Stage transition vertical markers when viewing All */}
            {stageFilter === 'all' &&
              filtered.map((exp, i) => {
                if (i === 0 || exp.stage === filtered[i - 1].stage) return null;
                const x = (xForIndex(i - 1) + xForIndex(i)) / 2;
                return (
                  <g key={`stage-sep-${exp.exp_id}`}>
                    <line
                      x1={x}
                      y1={PAD.top}
                      x2={x}
                      y2={PAD.top + PLOT_H}
                      stroke="#334155"
                      strokeDasharray="4 4"
                      strokeWidth={1.2}
                    />
                    <text
                      x={x + 5}
                      y={PAD.top + 12}
                      className="stage-sep-label"
                    >
                      Stage {exp.stage}
                    </text>
                  </g>
                );
              })}

            {/* Per-dataset overlay lines */}
            {datasetLines.map((line) =>
              line.points ? (
                <polyline
                  key={line.key}
                  fill="none"
                  stroke={line.color}
                  strokeWidth={1.6}
                  strokeOpacity={0.78}
                  points={line.points}
                />
              ) : null,
            )}

            {/* Best-so-far envelope */}
            {bestEnvelopePath && (
              <path
                d={bestEnvelopePath}
                fill="none"
                stroke="#10b981"
                strokeWidth={1.5}
                strokeDasharray="5 4"
                strokeOpacity={0.7}
              />
            )}

            {/* Primary mean_bpb line */}
            {meanPolyline && (
              <polyline
                fill="none"
                stroke="#e2e8f0"
                strokeWidth={2}
                strokeOpacity={0.85}
                points={meanPolyline}
              />
            )}

            {/* X-axis tick labels */}
            {filtered.map((exp, i) => {
              const showLabel =
                i % xLabelStride === 0 || i === filtered.length - 1;
              if (!showLabel) return null;
              const x = xForIndex(i);
              return (
                <text
                  key={`xlabel-${exp.exp_id}`}
                  x={x}
                  y={CHART_H - 14}
                  textAnchor="middle"
                  className="axis-label"
                >
                  {exp.exp_id.replace(/^exp-/, '#')}
                </text>
              );
            })}

            {/* Data point markers */}
            {filtered.map((exp, i) => {
              const x = xForIndex(i);
              const isCrash =
                exp.status === 'crash' || !isValidNumber(exp.mean_bpb);
              const y = isValidNumber(exp.mean_bpb)
                ? yForValue(exp.mean_bpb)
                : PAD.top + 10;
              const color = STATUS_COLORS[exp.status] ?? '#94a3b8';
              const isSelected = exp.exp_id === selectedExpId;
              const isHovered = exp.exp_id === hoveredExpId;

              return (
                <g
                  key={exp.exp_id}
                  className="chart-point"
                  onClick={() => onSelectExp(exp.exp_id)}
                  onMouseEnter={() => setHoveredExpId(exp.exp_id)}
                  onMouseLeave={() => setHoveredExpId(null)}
                >
                  {/* Vertical guide on hover or selection */}
                  {(isHovered || isSelected) && (
                    <line
                      x1={x}
                      y1={PAD.top}
                      x2={x}
                      y2={PAD.top + PLOT_H}
                      stroke={isSelected ? '#38bdf8' : '#475569'}
                      strokeWidth={1}
                      strokeDasharray="2 3"
                    />
                  )}

                  {/* Selection outer ring */}
                  {isSelected && (
                    <circle
                      cx={x}
                      cy={y}
                      r={10}
                      fill="none"
                      stroke="#38bdf8"
                      strokeWidth={2}
                      strokeOpacity={0.9}
                    />
                  )}

                  {/* Invisible generous hit target */}
                  <circle cx={x} cy={y} r={13} fill="transparent" />

                  {isCrash ? (
                    <g stroke={color} strokeWidth={2.4} strokeLinecap="round">
                      <line x1={x - 5} y1={y - 5} x2={x + 5} y2={y + 5} />
                      <line x1={x + 5} y1={y - 5} x2={x - 5} y2={y + 5} />
                    </g>
                  ) : (
                    <circle
                      cx={x}
                      cy={y}
                      r={isSelected || isHovered ? 6 : 4.6}
                      fill={color}
                      stroke="#090d16"
                      strokeWidth={1.8}
                    />
                  )}
                </g>
              );
            })}
          </svg>
        )}

        {/* Floating hover tooltip */}
        {hoveredEntry && (
          <div
            className="chart-tooltip"
            style={{
              left: `${Math.min(
                72,
                Math.max(
                  4,
                  (xForIndex(hoveredEntry.idx) / CHART_W) * 100 - 12,
                ),
              )}%`,
            }}
          >
            <div className="tooltip-top">
              <span className="mono tooltip-id">
                {hoveredEntry.exp.exp_id}
              </span>
              <span className={`status-pill status-${hoveredEntry.exp.status}`}>
                {hoveredEntry.exp.status}
              </span>
              <span className="tooltip-stage">
                S{hoveredEntry.exp.stage}
              </span>
            </div>
            <div className="tooltip-title">{hoveredEntry.exp.title}</div>
            <div className="tooltip-metrics">
              <span>
                Mean BPB:{' '}
                <strong className="mono">
                  {formatBpb(hoveredEntry.exp.mean_bpb)}
                </strong>
              </span>
              <span>
                Delta:{' '}
                <strong className="mono">
                  {formatDeltaBpb(hoveredEntry.exp.delta_bpb)}
                </strong>
              </span>
            </div>
            {activeDatasets.length > 0 && (
              <div className="tooltip-datasets">
                {activeDatasets.map((dk) => {
                  const ds = hoveredEntry.exp.datasets?.[dk];
                  return (
                    <span key={dk} className="tooltip-ds-item">
                      <span
                        className="chip-dot"
                        style={{ backgroundColor: DATASET_META[dk].color }}
                      />
                      {dk}: <strong className="mono">{formatBpb(ds?.total_mdl_bpb)}</strong>
                    </span>
                  );
                })}
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
