import { useCallback, useEffect, useMemo, useState } from 'react';
import { ExperimentDetail } from './components/ExperimentDetail';
import { ExperimentTable } from './components/ExperimentTable';
import { ProgressionChart } from './components/ProgressionChart';
import { StageFilter, TraceData } from './types';
import {
  formatBpb,
  formatBytes,
  formatDeltaBpb,
  formatShortCommit,
  formatTimestamp,
  isValidNumber,
} from './utils';

const POLL_INTERVAL_MS = 5000;
const STREAK_LIMIT = 5;

export default function App() {
  const [trace, setTrace] = useState<TraceData | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [livePolling, setLivePolling] = useState(true);
  const [stageFilter, setStageFilter] = useState<StageFilter>('all');
  const [selectedExpId, setSelectedExpId] = useState<string | null>(null);

  const fetchTrace = useCallback(async (isManual = false) => {
    if (isManual) setRefreshing(true);
    try {
      const res = await fetch(`/trace.json?t=${Date.now()}`, {
        cache: 'no-store',
      });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status} loading /trace.json`);
      }
      const data = (await res.json()) as TraceData;
      setTrace(data);
      setError(null);
      setSelectedExpId((prev) => {
        if (prev && data.experiments.some((e) => e.exp_id === prev)) {
          return prev;
        }
        const last = data.experiments[data.experiments.length - 1];
        return last?.exp_id ?? data.best_exp_id ?? null;
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load trace.json');
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void fetchTrace(false);
  }, [fetchTrace]);

  useEffect(() => {
    if (!livePolling) return;
    const id = window.setInterval(() => {
      void fetchTrace(false);
    }, POLL_INTERVAL_MS);
    return () => window.clearInterval(id);
  }, [livePolling, fetchTrace]);

  const metrics = useMemo(() => {
    if (!trace) return null;

    const currentStageCfg =
      trace.stages.find((s) => s.stage === trace.current_stage) ?? null;

    let keepCount = 0;
    let discardCount = 0;
    let crashCount = 0;
    let baselineCount = 0;

    for (const exp of trace.experiments) {
      if (exp.status === 'keep') keepCount++;
      else if (exp.status === 'discard') discardCount++;
      else if (exp.status === 'crash') crashCount++;
      else if (exp.status === 'baseline') baselineCount++;
    }

    // Compute improvement vs current stage baseline
    const stageExps = trace.experiments.filter(
      (e) => e.stage === trace.current_stage,
    );
    const stageBaseline =
      stageExps.find((e) => e.status === 'baseline') ?? stageExps[0] ?? null;

    const validStageBpbs = stageExps
      .filter((e) => e.status !== 'crash' && isValidNumber(e.mean_bpb))
      .map((e) => e.mean_bpb as number);

    const stageBestBpb =
      validStageBpbs.length > 0
        ? Math.min(...validStageBpbs)
        : trace.best_bpb;

    const stageBaselineBpb = stageBaseline?.mean_bpb ?? null;
    const improvementBpb =
      isValidNumber(stageBestBpb) && isValidNumber(stageBaselineBpb)
        ? stageBestBpb - stageBaselineBpb
        : null;
    const improvementPct =
      improvementBpb !== null &&
      isValidNumber(stageBaselineBpb) &&
      stageBaselineBpb > 0
        ? (improvementBpb / stageBaselineBpb) * 100
        : null;

    return {
      currentStageCfg,
      keepCount,
      discardCount,
      crashCount,
      baselineCount,
      totalCount: trace.experiments.length,
      stageBaselineBpb,
      stageBestBpb,
      improvementBpb,
      improvementPct,
    };
  }, [trace]);

  const selectedExperiment = useMemo(() => {
    if (!trace || !selectedExpId) return null;
    return trace.experiments.find((e) => e.exp_id === selectedExpId) ?? null;
  }, [trace, selectedExpId]);

  const handleSelectBest = () => {
    if (trace?.best_exp_id) {
      setSelectedExpId(trace.best_exp_id);
    }
  };

  if (loading && !trace) {
    return (
      <div className="app-shell">
        <div className="loading-state">
          <div className="spinner" />
          <p>Loading autoresearch trace...</p>
        </div>
      </div>
    );
  }

  return (
    <div className="app-shell">
      {/* Top Header */}
      <header className="top-header">
        <div className="brand-block">
          <div className="brand-title-row">
            <span className="brand-mark" aria-hidden="true">
              ◈
            </span>
            <h1>SAS-P Autoresearch Inspector</h1>
            {trace && (
              <span className="run-tag-badge mono">{trace.run_tag}</span>
            )}
            {trace && (
              <span className="stage-pill">
                Stage {trace.current_stage}
                {metrics?.currentStageCfg
                  ? ` · ${metrics.currentStageCfg.name}`
                  : ''}
              </span>
            )}
          </div>
          <p className="brand-subtitle">
            Deterministic int8 neural compressor · Fixed-budget MDL optimization
            loop
            {metrics?.currentStageCfg && (
              <span className="mono stage-spec">
                {' '}
                · {formatBytes(metrics.currentStageCfg.input_bytes)} /{' '}
                {metrics.currentStageCfg.budget_s}s per dataset
              </span>
            )}
          </p>
        </div>

        <div className="header-actions">
          {trace && (
            <div className="updated-at" title={trace.updated_at}>
              <span className="updated-label">Updated</span>
              <span className="mono">{formatTimestamp(trace.updated_at)}</span>
            </div>
          )}

          <button
            type="button"
            className={`btn-toggle ${livePolling ? 'live' : ''}`}
            onClick={() => setLivePolling((v) => !v)}
            title="Auto-refresh trace.json every 5 seconds"
          >
            <span className={`live-dot ${livePolling ? 'pulsing' : ''}`} />
            {livePolling ? 'Live (5s)' : 'Polling Off'}
          </button>

          <button
            type="button"
            className="btn-refresh"
            onClick={() => void fetchTrace(true)}
            disabled={refreshing}
          >
            <span className={refreshing ? 'spin-icon' : ''}>↻</span> Refresh
          </button>
        </div>
      </header>

      {error && (
        <div className="error-banner" role="alert">
          <span>
            <strong>Trace fetch warning:</strong> {error}
          </span>
          <button
            type="button"
            className="btn-retry"
            onClick={() => void fetchTrace(true)}
          >
            Retry
          </button>
        </div>
      )}

      {trace && metrics && (
        <main className="dashboard-main">
          {/* KPI Strip */}
          <section className="kpi-grid" aria-label="Key metrics">
            {/* Best Mean BPB */}
            <div
              className="kpi-card clickable"
              onClick={handleSelectBest}
              title="Click to inspect best experiment"
            >
              <div className="kpi-label">Best Mean BPB</div>
              <div className="kpi-value mono accent-emerald">
                {formatBpb(trace.best_bpb)}
                <span className="kpi-unit">bpb</span>
              </div>
              <div className="kpi-sub mono">
                {trace.best_exp_id ?? '—'} ·{' '}
                {formatShortCommit(trace.best_commit)}
              </div>
            </div>

            {/* Stage Improvement */}
            <div className="kpi-card">
              <div className="kpi-label">
                Stage {trace.current_stage} Δ vs Baseline
              </div>
              <div
                className={`kpi-value mono ${
                  isValidNumber(metrics.improvementBpb) &&
                  metrics.improvementBpb < -0.0005
                    ? 'accent-emerald'
                    : 'accent-sky'
                }`}
              >
                {formatDeltaBpb(metrics.improvementBpb)}
                <span className="kpi-unit">bpb</span>
              </div>
              <div className="kpi-sub mono">
                Baseline: {formatBpb(metrics.stageBaselineBpb)}
                {isValidNumber(metrics.improvementPct)
                  ? ` (${metrics.improvementPct > 0 ? '+' : ''}${metrics.improvementPct.toFixed(2)}%)`
                  : ''}
              </div>
            </div>

            {/* Keep / Discard / Crash Counts */}
            <div className="kpi-card">
              <div className="kpi-label">
                Outcomes ({metrics.totalCount} runs)
              </div>
              <div className="outcome-counts mono">
                <span className="outcome-keep" title="Kept improvements">
                  <strong>{metrics.keepCount}</strong> keep
                </span>
                <span className="outcome-discard" title="Discarded runs">
                  <strong>{metrics.discardCount}</strong> disc
                </span>
                <span className="outcome-crash" title="Crashed runs">
                  <strong>{metrics.crashCount}</strong> crash
                </span>
              </div>
              <div className="outcome-bar" aria-hidden="true">
                {metrics.totalCount > 0 && (
                  <>
                    <div
                      className="bar-seg seg-baseline"
                      style={{
                        width: `${(metrics.baselineCount / metrics.totalCount) * 100}%`,
                      }}
                    />
                    <div
                      className="bar-seg seg-keep"
                      style={{
                        width: `${(metrics.keepCount / metrics.totalCount) * 100}%`,
                      }}
                    />
                    <div
                      className="bar-seg seg-discard"
                      style={{
                        width: `${(metrics.discardCount / metrics.totalCount) * 100}%`,
                      }}
                    />
                    <div
                      className="bar-seg seg-crash"
                      style={{
                        width: `${(metrics.crashCount / metrics.totalCount) * 100}%`,
                      }}
                    />
                  </>
                )}
              </div>
            </div>

            {/* No-Improve Streak */}
            <div className="kpi-card">
              <div className="kpi-label">No-Improve Streak</div>
              <div className="kpi-value mono">
                <span
                  className={
                    trace.no_improve_streak >= 4
                      ? 'accent-red'
                      : trace.no_improve_streak >= 2
                        ? 'accent-amber'
                        : 'accent-emerald'
                  }
                >
                  {trace.no_improve_streak}
                </span>
                <span className="kpi-unit">/ {STREAK_LIMIT}</span>
              </div>
              <div className="streak-track" aria-hidden="true">
                {Array.from({ length: STREAK_LIMIT }, (_, idx) => {
                  const filled = idx < trace.no_improve_streak;
                  const tone =
                    trace.no_improve_streak >= 4
                      ? 'tone-red'
                      : trace.no_improve_streak >= 2
                        ? 'tone-amber'
                        : 'tone-emerald';
                  return (
                    <span
                      key={idx}
                      className={`streak-seg ${filled ? `filled ${tone}` : ''}`}
                    />
                  );
                })}
              </div>
            </div>
          </section>

          {/* Progression Chart */}
          <ProgressionChart
            experiments={trace.experiments}
            stages={trace.stages}
            stageFilter={stageFilter}
            onStageFilterChange={setStageFilter}
            selectedExpId={selectedExpId}
            onSelectExp={setSelectedExpId}
          />

          {/* Split View: Timeline Table + Detail Panel */}
          <section className="workspace-split">
            <ExperimentTable
              experiments={trace.experiments}
              stageFilter={stageFilter}
              bestExpId={trace.best_exp_id}
              selectedExpId={selectedExpId}
              onSelectExp={setSelectedExpId}
            />

            <ExperimentDetail
              experiment={selectedExperiment}
              stages={trace.stages}
              bestExpId={trace.best_exp_id}
              onSelectExp={setSelectedExpId}
            />
          </section>
        </main>
      )}
    </div>
  );
}
