import { useState } from 'react';
import Icon from './Icons';
import { useToast } from './Toast';
import { STYLE_LABELS, captionsToText, copyText, downloadText, useCaption } from '../context';

export function CopyButton({ text, label = 'Copy', done = 'Copied', toastMessage, icon = 'copy', className = 'ghost sm' }) {
  const [ok, setOk] = useState(false);
  const toast = useToast();
  const onClick = async () => {
    if (await copyText(text)) {
      setOk(true);
      setTimeout(() => setOk(false), 1600);
      if (toastMessage) toast.success(toastMessage);
    } else {
      toast.error('Copy failed', 'Your browser blocked clipboard access. Select the text and copy it manually.');
    }
  };
  return (
    <button className={`btn ${className} ${ok ? 'ok' : ''}`} onClick={onClick} aria-label={label}>
      <Icon name={ok ? 'check' : icon} size={16} /> {ok ? done : label}
    </button>
  );
}

export default function CaptionResults() {
  const { file, info, rounds, loading, generate } = useCaption();
  if (rounds.length === 0) return null;

  const [latest, ...older] = rounds;
  // rounds are newest-first; the original is always the last element (number 0)
  const titleFor = (idx) => (idx === rounds.length - 1 ? 'Original captions' : `Alternative #${rounds.length - 1 - idx}`);
  const download = () =>
    downloadText(`${(file?.name || 'image').replace(/\.[^.]+$/, '')}-captions.txt`, captionsToText(file, info, rounds));

  return (
    <div className="results">
      <RoundBlock round={latest} title={titleFor(0)} />

      <div className="timing">
        <span className="chip solid"><Icon name="clock" size={14} /> Model time {latest.total_seconds}s</span>
        <span className="chip" title="Measured on the server">preprocessing {latest.preprocess_seconds}s</span>
        <span className="chip" title="Vision encoder runs once and is shared by all three captions">encoding {latest.encode_seconds}s</span>
        {latest.features_cached && <span className="chip">image features reused</span>}
        <span className="chip" title="Includes network and saving">round-trip {latest.round_trip_seconds.toFixed(2)}s</span>
        <span className="chip">{latest.device}</span>
      </div>

      <div className="row-actions wrap">
        <button className="btn primary" onClick={() => generate(true)} disabled={loading}>
          <Icon name="refresh" size={18} /> Generate alternatives
        </button>
        <button className="btn ghost" onClick={download}><Icon name="download" size={18} /> Download TXT</button>
      </div>

      {older.length > 0 && (
        <details className="older">
          <summary>Earlier results for this image ({older.length})</summary>
          {older.map((r, i) => (
            <RoundBlock key={r.key + i} round={r} title={titleFor(i + 1)} small />
          ))}
        </details>
      )}
    </div>
  );
}

function RoundBlock({ round, title, small }) {
  return (
    <div className={`round ${small ? 'small' : ''}`}>
      <div className="round-title">{title}{round.label === 'Alternative' && <span className="tag">sampled</span>}</div>
      {round.captions.map((c) => <DescriptionCard key={c.style} round={round} c={c} />)}
    </div>
  );
}

function DescriptionCard({ round, c }) {
  const { regenerateCaption, loading } = useCaption();
  const [busy, setBusy] = useState(false);
  const regenerate = async () => {
    setBusy(true);
    await regenerateCaption(round.key, c.style);
    setBusy(false);
  };
  return (
    <article className={`caption style-${c.style}`} aria-busy={busy}>
      <div className="caption-head">
        <span className="style-badge">{STYLE_LABELS[c.style] || c.style}</span>
        {c.regenerated && <span className="tag">regenerated</span>}
        <span className="gen-time" title="Actual decoding time for this caption"><Icon name="clock" size={13} /> {c.seconds}s</span>
      </div>
      {busy ? <div className="skeleton lines" aria-label="Regenerating"><span /><span /></div>
        : <p>{c.text || <em className="muted">(the model returned an empty caption)</em>}</p>}
      <div className="caption-actions">
        <CopyButton text={c.text} label="Copy" toastMessage={`${STYLE_LABELS[c.style]} caption copied`} />
        <button className="btn ghost sm" onClick={regenerate} disabled={busy || loading} aria-label={`Regenerate ${STYLE_LABELS[c.style]} caption`}>
          <Icon name="refresh" size={16} /> {busy ? 'Regenerating…' : 'Regenerate'}
        </button>
      </div>
    </article>
  );
}
