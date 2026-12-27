import { useState } from "react";
import { fmt, type Context } from "./api";

const colors: Record<string, string> = {
  "missed alert": "var(--bad)",
  "alert confirmed": "var(--good)",
  "false alarm": "var(--alt)",
  "no alert": "var(--weak)",
  "forecast only": "var(--primary)",
};
export default function Experience({ run }: Context) {
  const [i, choose] = useState(Math.max(0, run.rows.length - 1));
  const row = run.rows[i];
  if (!row)
    return (
      <div className="panel feature">
        <h2>No months in this selection</h2>
        <p className="hint">{run.extra.empty_reason}</p>
      </div>
    );
  return (
    <section className="panel feature">
      <div className="sectionhead">
        <div>
          <div className="eyebrow">Service alerts</div>
          <h2>Which months needed attention?</h2>
        </div>
        <span className="sm">{fmt(run.extra.threshold)} trains</span>
      </div>
      <div className="months">
        {run.rows.map((r, k) => (
          <button
            key={k}
            onClick={() => choose(k)}
            title={r.month + " · " + r.action}
            style={{ color: colors[String(r.action)] || "var(--muted)" }}
            aria-pressed={k === i}
          >
            {String(r.month).slice(2).replace("-", " / ")}
          </button>
        ))}
      </div>
      <div className="toolsline">
        {Object.entries(colors)
          .filter(([action]) => run.rows.some((r) => r.action === action))
          .map(([action, color]) => (
            <small key={action}>
              <span style={{ color }}>● </span>
              {action}
            </small>
          ))}
      </div>
      <div className="inspect">
        <div>
          <small>{row.month}</small>
          <b>{row.action}</b>
        </div>
        <div>
          <small>Predicted</small>
          <b>{fmt(row.predicted_delays, 0)}</b>
        </div>
        <div>
          <small>Measured</small>
          <b>{fmt(row.measured_delays, 0)}</b>
        </div>
        <div>
          <small>Forecast interval</small>
          <b>
            {fmt(row.interval_low_delays, 0)} –{" "}
            {fmt(row.interval_high_delays, 0)}
          </b>
        </div>
      </div>
    </section>
  );
}
