import { DEMO_DUOS, DEMO_MINUTE } from "./demo_data";
import { Score, Verdict } from "./verdict";

function gold(value: number): string {
  if (value === 0) return `even at ${DEMO_MINUTE} min`;
  return `${value > 0 ? "+" : "−"}${Math.abs(value).toLocaleString("en-US")} gold at ${DEMO_MINUTE} min`;
}

export function DemoCarousel() {
  const rows = [...DEMO_DUOS, ...DEMO_DUOS];
  return (
    <div className="demo-window" role="region" tabIndex={0} aria-label="Sample duos from the top 50 Challenger players. Hover or focus to pause.">
      <ul className="demo-track">
        {rows.map((duo, index) => (
          <li key={index} aria-hidden={index >= DEMO_DUOS.length}>
            <strong className="duo-score"><Score score={duo.score} /></strong>
            <div>
              <div className="demo-names">
                {duo.left} <span className="demo-position">{duo.leftPosition}</span> with {duo.right} <span className="demo-position">{duo.rightPosition}</span>
              </div>
              <div className="demo-result">
                <Verdict score={duo.score} /> <span className={`demo-gold${duo.gold > 0 ? " ahead" : duo.gold < 0 ? " behind" : ""}`}>{gold(duo.gold)}</span>
              </div>
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}
