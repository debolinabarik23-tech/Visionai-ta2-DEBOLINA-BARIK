import { useEffect, useState } from 'react';
import Icon from './Icons';
import { STAGES } from '../constants';
import { STYLE_LABELS, useCaption } from '../context';

/**
 * Live view of the pipeline. Every state shown here is driven by an event streamed from the
 * backend; durations are real elapsed times between those events. There are no percentages
 * because the model cannot report how far through a stage it is.
 */
export default function ProcessingView() {
  const { processing } = useCaption();
  const [now, setNow] = useState(() => performance.now());
  useEffect(() => {
    const t = setInterval(() => setNow(performance.now()), 100);
    return () => clearInterval(t);
  }, []);
  if (!processing) return null;
  const elapsed = Math.max(0, (now - processing.startedAt) / 1000);

  if (processing.indeterminate) {
    return (
      <div className="processing" role="status">
        <div className="processing-head"><strong>Analysing your image…</strong><span className="timer" aria-hidden="true">{elapsed.toFixed(1)}s</span></div>
        <div className="bar indeterminate" aria-hidden="true"><span /></div>
        <p className="muted">Your browser cannot show live stages, so this loader is indeterminate.</p>
      </div>
    );
  }

  const { idx, marks, cached } = processing;
  return (
    <div className="processing" role="status" aria-live="polite" aria-busy="true">
      <div className="processing-head">
        <strong>{processing.loadingModel ? 'Loading the BLIP model…' : 'Analysing your image…'}</strong>
        <span className="timer" aria-hidden="true">{elapsed.toFixed(1)}s</span>
      </div>
      {processing.loadingModel && <p className="muted">First request only: the model weights are being loaded into memory.</p>}
      <ol className="stage-list">
        {STAGES.map((s, i) => {
          const state = i < idx ? 'done' : i === idx ? 'active' : 'pending';
          const spent = state === 'done' && marks[i] !== undefined ? ((marks[i + 1] ?? now) - marks[i]) / 1000 : null;
          let detail = s.detail;
          if (state === 'active' && (i === 2 || i === 3) && processing.style) detail = `Decoding the ${STYLE_LABELS[processing.style]?.toLowerCase() || processing.style} caption`;
          if (cached[i]) detail = 'Reused from the previous run on this image';
          return (
            <li key={s.id} className={`stage ${state}`} aria-current={state === 'active' ? 'step' : undefined}>
              <span className="stage-mark">{state === 'done' ? <Icon name="check" size={14} stroke={2.6} /> : state === 'active' ? <span className="pulse" /> : null}</span>
              <div className="stage-text">
                <span className="stage-label">{s.label}</span>
                {state !== 'pending' && <small>{detail}</small>}
              </div>
              {spent !== null && <span className="stage-time">{spent < 0.05 ? '<0.1s' : `${spent.toFixed(1)}s`}</span>}
              {state === 'active' && <div className="bar indeterminate" aria-hidden="true"><span /></div>}
            </li>
          );
        })}
      </ol>
      <p className="muted fine">Stages switch on when the server reports them. Nothing is delayed or simulated.</p>
    </div>
  );
}
