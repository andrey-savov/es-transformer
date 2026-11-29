export function isValidNumber(val: unknown): val is number {
  return typeof val === 'number' && Number.isFinite(val);
}

export function formatBpb(val: number | null | undefined, digits = 3): string {
  if (!isValidNumber(val)) return '—';
  return val.toFixed(digits);
}

export function formatDeltaBpb(
  val: number | null | undefined,
  digits = 3,
): string {
  if (!isValidNumber(val)) return '—';
  if (Math.abs(val) < 0.0005) return '0.000';
  const sign = val > 0 ? '+' : '';
  return `${sign}${val.toFixed(digits)}`;
}

export function formatBytes(bytes: number | null | undefined): string {
  if (!isValidNumber(bytes)) return '—';
  if (bytes >= 1024 * 1024) {
    const mib = bytes / (1024 * 1024);
    return `${mib % 1 === 0 ? mib.toFixed(0) : mib.toFixed(2)} MiB`;
  }
  if (bytes >= 1024) {
    const kib = bytes / 1024;
    return `${kib % 1 === 0 ? kib.toFixed(0) : kib.toFixed(1)} KiB`;
  }
  return `${bytes.toLocaleString()} B`;
}

export function formatDuration(seconds: number | null | undefined): string {
  if (!isValidNumber(seconds)) return '—';
  if (seconds >= 60) {
    const mins = Math.floor(seconds / 60);
    const rem = seconds - mins * 60;
    return `${mins}m ${rem.toFixed(1)}s`;
  }
  return `${seconds.toFixed(1)}s`;
}

export function formatTimestamp(iso: string | null | undefined): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

export function formatShortCommit(commit: string | null | undefined): string {
  if (!commit) return '—';
  return commit.slice(0, 7);
}
