import type { TemporalSection } from "../types";

export interface TemporalTimelineProps {
  temporal: TemporalSection;
}

export function TemporalTimeline({ temporal }: TemporalTimelineProps) {
  const entries = Object.entries(temporal.papers_per_year ?? {})
    .map(([year, count]) => ({ year: Number(year), count }))
    .sort((a, b) => a.year - b.year);

  if (entries.length === 0) {
    return (
      <p className="text-sm text-text-muted">No temporal data available.</p>
    );
  }

  const maxPaperCount = Math.max(...entries.map((e) => e.count), 1);

  return (
    <div className="space-y-4">
      {entries.map(({ year, count }) => {
        const barWidth = Math.max(4, (count / maxPaperCount) * 100);

        return (
          <div key={year} className="space-y-2">
            <div className="flex items-center justify-between text-sm">
              <span className="font-medium text-text-primary">{year}</span>
              <span className="text-xs text-text-muted">{count} papers</span>
            </div>
            <div className="h-2 w-full rounded-full bg-surface-active">
              <div
                className="h-2 rounded-full bg-accent-default transition-all"
                style={{ width: `${barWidth}%` }}
                role="progressbar"
                aria-valuenow={count}
                aria-valuemin={0}
                aria-valuemax={maxPaperCount}
                aria-label={`${count} papers in ${year}`}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}
