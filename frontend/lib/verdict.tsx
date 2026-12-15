export const FEW_GAMES = 10;

export function gameCount(count: number): string {
  return `${count} ${count === 1 ? "game" : "games"}`;
}

export type Tone = "great" | "good" | "ok" | "bad";

export function verdict(score: number): { label: string; tone: Tone } {
  const shown = Math.round(score);
  if (shown >= 55) return { label: "Great", tone: "great" };
  if (shown >= 50) return { label: "Good", tone: "good" };
  if (shown > 45) return { label: "Ok", tone: "ok" };
  return { label: "Bad", tone: "bad" };
}

export function Score({ score }: { score: number }) {
  return <span className={`score ${verdict(score).tone}`}>{score.toFixed(0)}</span>;
}

export function Gauge({ score }: { score: number }) {
  const radius = 52;
  const full = 2 * Math.PI * radius;
  const share = Math.min(100, Math.max(0, score)) / 100;
  return (
    <span className={`gauge ${verdict(score).tone}`}>
      <svg viewBox="0 0 120 120" aria-hidden="true">
        <circle className="gauge-track" cx={60} cy={60} r={radius} />
        <circle className="gauge-fill" cx={60} cy={60} r={radius} transform="rotate(-90 60 60)" strokeDasharray={full} strokeDashoffset={full * (1 - share)} style={{ "--full": full } as React.CSSProperties} />
      </svg>
      <Score score={score} />
    </span>
  );
}

export function Verdict({ score }: { score: number }) {
  const found = verdict(score);
  return <span className={`verdict ${found.tone}`}>{found.label}</span>;
}
