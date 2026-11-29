import { useMemo, useState } from 'react';
import {
  Experiment,
  SortDirection,
  SortField,
  StageFilter,
  StatusFilter,
} from '../types';
import {
  formatBpb,
  formatDeltaBpb,
  formatDuration,
  formatShortCommit,
  isValidNumber,
} from '../utils';

interface ExperimentTableProps {
  experiments: Experiment[];
  stageFilter: StageFilter;
  bestExpId: string | null;
  selectedExpId: string | null;
  onSelectExp: (expId: string) => void;
}

const STATUS_OPTIONS: StatusFilter[] = [
  'all',
  'baseline',
  'keep',
  'discard',
  'crash',
];

export function ExperimentTable({
  experiments,
  stageFilter,
  bestExpId,
  selectedExpId,
  onSelectExp,
}: ExperimentTableProps) {
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all');
  const [search, setSearch] = useState('');
  const [sortField, setSortField] = useState<SortField>('exp_id');
  const [sortDir, setSortDir] = useState<SortDirection>('desc');

  const handleSort = (field: SortField) => {
    if (sortField === field) {
      setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortField(field);
      setSortDir(field === 'mean_bpb' || field === 'delta_bpb' ? 'asc' : 'desc');
    }
  };

  const rows = useMemo(() => {
    const q = search.trim().toLowerCase();
    const filtered = experiments.filter((exp) => {
      if (stageFilter !== 'all' && exp.stage !== stageFilter) return false;
      if (statusFilter !== 'all' && exp.status !== statusFilter) return false;
      if (!q) return true;
      return (
        exp.exp_id.toLowerCase().includes(q) ||
        exp.title.toLowerCase().includes(q) ||
        exp.commit.toLowerCase().includes(q) ||
        exp.hypothesis.toLowerCase().includes(q) ||
        exp.change_summary.toLowerCase().includes(q)
      );
    });

    const dir = sortDir === 'asc' ? 1 : -1;
    return [...filtered].sort((a, b) => {
      switch (sortField) {
        case 'exp_id':
          return a.exp_id.localeCompare(b.exp_id, undefined, { numeric: true }) * dir;
        case 'stage':
          return (a.stage - b.stage) * dir;
        case 'status':
          return a.status.localeCompare(b.status) * dir;
        case 'mean_bpb': {
          const av = isValidNumber(a.mean_bpb) ? a.mean_bpb : Number.POSITIVE_INFINITY;
          const bv = isValidNumber(b.mean_bpb) ? b.mean_bpb : Number.POSITIVE_INFINITY;
          return (av - bv) * dir;
        }
        case 'delta_bpb': {
          const av = isValidNumber(a.delta_bpb) ? a.delta_bpb : Number.POSITIVE_INFINITY;
          const bv = isValidNumber(b.delta_bpb) ? b.delta_bpb : Number.POSITIVE_INFINITY;
          return (av - bv) * dir;
        }
        case 'total_wall_s': {
          const av = isValidNumber(a.total_wall_s) ? a.total_wall_s : -1;
          const bv = isValidNumber(b.total_wall_s) ? b.total_wall_s : -1;
          return (av - bv) * dir;
        }
        case 'timestamp':
          return a.timestamp.localeCompare(b.timestamp) * dir;
      }
    });
  }, [experiments, stageFilter, statusFilter, search, sortField, sortDir]);

  const sortIndicator = (field: SortField) => {
    if (sortField !== field) return <span className="sort-arrow muted">↕</span>;
    return <span className="sort-arrow">{sortDir === 'asc' ? '↑' : '↓'}</span>;
  };

  return (
    <section className="card table-card">
      <div className="card-header table-header">
        <div className="table-title-row">
          <h2>Experiment Timeline</h2>
          <span className="count-badge">
            {rows.length} / {experiments.length}
          </span>
        </div>

        <div className="table-controls">
          <input
            type="search"
            className="search-input"
            placeholder="Filter by ID, title, commit, hypothesis..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            aria-label="Filter experiments"
          />

          <div className="status-filter-group">
            {STATUS_OPTIONS.map((st) => (
              <button
                key={st}
                type="button"
                className={`filter-pill ${statusFilter === st ? 'active' : ''} ${
                  st !== 'all' ? `pill-${st}` : ''
                }`}
                onClick={() => setStatusFilter(st)}
              >
                {st}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="table-scroll">
        <table className="exp-table">
          <thead>
            <tr>
              <th>
                <button
                  type="button"
                  className="th-sort"
                  onClick={() => handleSort('exp_id')}
                >
                  ID {sortIndicator('exp_id')}
                </button>
              </th>
              <th>
                <button
                  type="button"
                  className="th-sort"
                  onClick={() => handleSort('stage')}
                >
                  Stg {sortIndicator('stage')}
                </button>
              </th>
              <th>
                <button
                  type="button"
                  className="th-sort"
                  onClick={() => handleSort('status')}
                >
                  Status {sortIndicator('status')}
                </button>
              </th>
              <th className="num-col">
                <button
                  type="button"
                  className="th-sort right"
                  onClick={() => handleSort('mean_bpb')}
                >
                  Mean BPB {sortIndicator('mean_bpb')}
                </button>
              </th>
              <th className="num-col">
                <button
                  type="button"
                  className="th-sort right"
                  onClick={() => handleSort('delta_bpb')}
                >
                  Δ BPB {sortIndicator('delta_bpb')}
                </button>
              </th>
              <th className="num-col">
                <button
                  type="button"
                  className="th-sort right"
                  onClick={() => handleSort('total_wall_s')}
                >
                  Wall {sortIndicator('total_wall_s')}
                </button>
              </th>
              <th>Commit</th>
              <th>Title</th>
            </tr>
          </thead>
          <tbody>
            {rows.length === 0 ? (
              <tr>
                <td colSpan={8} className="empty-table-cell">
                  No matching experiments.
                </td>
              </tr>
            ) : (
              rows.map((exp) => {
                const isSelected = exp.exp_id === selectedExpId;
                const isBest = exp.exp_id === bestExpId;
                const deltaClass = !isValidNumber(exp.delta_bpb)
                  ? 'delta-neutral'
                  : exp.delta_bpb < -0.0005
                    ? 'delta-good'
                    : exp.delta_bpb > 0.0005
                      ? 'delta-bad'
                      : 'delta-neutral';

                return (
                  <tr
                    key={exp.exp_id}
                    className={`exp-row ${isSelected ? 'selected' : ''}`}
                    onClick={() => onSelectExp(exp.exp_id)}
                  >
                    <td className="mono exp-id-cell">
                      <span>{exp.exp_id}</span>
                      {isBest && (
                        <span className="best-star" title="Current best experiment">
                          ★
                        </span>
                      )}
                    </td>
                    <td>
                      <span className="stage-mini">S{exp.stage}</span>
                    </td>
                    <td>
                      <span className={`status-pill status-${exp.status}`}>
                        {exp.status}
                      </span>
                    </td>
                    <td className="num-col mono strong-num">
                      {formatBpb(exp.mean_bpb)}
                    </td>
                    <td className={`num-col mono ${deltaClass}`}>
                      {formatDeltaBpb(exp.delta_bpb)}
                    </td>
                    <td className="num-col mono muted-num">
                      {formatDuration(exp.total_wall_s)}
                    </td>
                    <td className="mono commit-cell">
                      {formatShortCommit(exp.commit)}
                    </td>
                    <td className="title-cell" title={exp.title}>
                      {!exp.pytest_passed && (
                        <span
                          className="pytest-fail-dot"
                          title="pytest failed"
                        >
                          !
                        </span>
                      )}
                      {exp.title}
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
