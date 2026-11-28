import { useCallback, useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import Icon from '../components/Icons';
import { CopyButton } from '../components/CaptionResults';
import { SocialPlatforms } from '../components/SocialStudio';
import { useToast } from '../components/Toast';
import { STYLE_LABELS, socialToText } from '../context';
import { formatDateTime } from '../hooks';
import { api } from '../api';

function entryToText(it) {
  const lines = [`${it.info.filename} - ${formatDateTime(it.created_at)}`, ''];
  it.captions.forEach((c) => lines.push(`[${STYLE_LABELS[c.style] || c.style}] ${c.text}`));
  if (it.social) lines.push('', socialToText(it.social));
  return lines.join('\n');
}

export default function History() {
  const toast = useToast();
  const [items, setItems] = useState(null);
  const [error, setError] = useState(null);
  const [confirming, setConfirming] = useState(false);
  const [open, setOpen] = useState(null); // entry shown in the results dialog

  const load = useCallback(() => {
    api.history().then((r) => { setItems(r.items); setError(null); }).catch((e) => setError(e.message));
  }, []);
  useEffect(load, [load]);

  const clear = async () => {
    try { await api.clearHistory(); setItems([]); setConfirming(false); toast.success('History cleared'); }
    catch (e) { setError(e.message); toast.error('Could not clear history', e.message); }
  };
  const remove = async (id) => {
    try {
      await api.deleteHistoryItem(id);
      setItems((it) => it.filter((x) => x.id !== id));
      setOpen((o) => (o && o.id === id ? null : o));
      toast.success('Entry deleted');
    } catch (e) { setError(e.message); toast.error('Could not delete entry', e.message); }
  };

  return (
    <div className="page">
      <header className="page-head row">
        <div>
          <h1>Caption History</h1>
          <p>Every result with its thumbnail, descriptions and social captions. Full uploads are deleted after use.</p>
        </div>
        {items && items.length > 0 && (
          confirming ? (
            <div className="row-actions">
              <button className="btn danger" onClick={clear}><Icon name="trash" size={18} /> Yes, clear all</button>
              <button className="btn ghost" onClick={() => setConfirming(false)}>Cancel</button>
            </div>
          ) : (
            <button className="btn ghost danger" onClick={() => setConfirming(true)}><Icon name="trash" size={18} /> Clear history</button>
          )
        )}
      </header>

      {error && <div className="alert" role="alert"><Icon name="alert" size={18} /> <span>{error}</span></div>}
      {items === null && !error && (
        <div className="history-grid" aria-label="Loading history" aria-busy="true">
          {[0, 1, 2].map((i) => (
            <div className="card history-item" key={i}><div className="skeleton block" /><div className="history-body"><div className="skeleton lines"><span /><span /><span /></div></div></div>
          ))}
        </div>
      )}
      {items && items.length === 0 && (
        <div className="card empty">
          <span className="empty-icon"><Icon name="history" size={28} /></span>
          <p>No captions yet.</p>
          <small>Generate a caption and it will be saved here, social captions included.</small>
          <Link className="btn primary sm" to="/generate"><Icon name="sparkles" size={16} /> Generate a caption</Link>
        </div>
      )}

      <div className="history-grid">
        {(items || []).map((it) => {
          const main = it.captions.find((c) => c.style === 'descriptive') || it.captions[0];
          return (
            <article className="card history-item" key={it.id}>
              <button className="thumb-btn" onClick={() => setOpen(it)} aria-label={`Open thumbnail of ${it.info.filename}`}>
                <img src={it.thumbnail} alt={`Thumbnail of ${it.info.filename}`} />
              </button>
              <div className="history-body">
                <div className="history-top">
                  <strong title={it.info.filename}>{it.info.filename}</strong>
                  <button className="icon-btn" aria-label="Delete this entry" onClick={() => remove(it.id)}><Icon name="trash" size={16} /></button>
                </div>
                <time className="muted" dateTime={it.created_at}>{formatDateTime(it.created_at)}</time>
                <div className="chips">
                  <span className="chip">{it.info.width}×{it.info.height}</span>
                  <span className="chip">{it.info.size_readable}</span>
                  <span className="chip">{it.total_seconds}s</span>
                  {it.variation && <span className="chip solid">alternative</span>}
                  {it.social ? <span className="chip solid">social captions</span> : <span className="chip">no social captions</span>}
                </div>
                {main && <p className="history-text">{main.text}</p>}
                <div className="row-actions wrap">
                  <button className="btn primary sm" onClick={() => setOpen(it)}><Icon name="eye" size={16} /> View results</button>
                  <CopyButton text={entryToText(it)} label="Copy all" toastMessage="Captions copied" />
                </div>
              </div>
            </article>
          );
        })}
      </div>

      {open && <ResultDialog item={open} onClose={() => setOpen(null)} onDelete={() => remove(open.id)} />}
    </div>
  );
}

function ResultDialog({ item, onClose, onDelete }) {
  const closeRef = useRef(null);
  useEffect(() => {
    const prevFocus = document.activeElement;
    closeRef.current?.focus();
    const onKey = (e) => e.key === 'Escape' && onClose();
    document.addEventListener('keydown', onKey);
    document.body.style.overflow = 'hidden';
    return () => {
      document.removeEventListener('keydown', onKey);
      document.body.style.overflow = '';
      prevFocus?.focus?.();
    };
  }, [onClose]);

  return (
    <div className="modal-scrim" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal card" role="dialog" aria-modal="true" aria-label={`Results for ${item.info.filename}`}>
        <header className="modal-head">
          <div><h2>{item.info.filename}</h2><time className="muted">{formatDateTime(item.created_at)} · {item.info.width}×{item.info.height} · {item.info.size_readable}</time></div>
          <button ref={closeRef} className="icon-btn" aria-label="Close results" onClick={onClose}><Icon name="x" /></button>
        </header>
        <div className="modal-body">
          <img className="modal-img" src={item.thumbnail} alt={`Thumbnail of ${item.info.filename}`} />
          <div className="round">
            <div className="round-title">Image descriptions</div>
            {item.captions.map((c) => (
              <article className={`caption style-${c.style}`} key={c.style}>
                <div className="caption-head"><span className="style-badge">{STYLE_LABELS[c.style] || c.style}</span><span className="gen-time"><Icon name="clock" size={13} /> {c.seconds}s</span></div>
                <p>{c.text}</p>
                <div className="caption-actions"><CopyButton text={c.text} toastMessage={`${STYLE_LABELS[c.style]} caption copied`} /></div>
              </article>
            ))}
          </div>
          <div className="round">
            <div className="round-title">Social Media Caption Studio{item.social && <span className="tag">{item.social.engine === 'llm' ? 'LLM' : 'template'}</span>}</div>
            {item.social ? <SocialPlatforms social={item.social} /> : <p className="muted">This result was saved without social captions.</p>}
          </div>
        </div>
        <footer className="modal-foot">
          <CopyButton text={entryToText(item)} label="Copy everything" className="primary" toastMessage="Everything copied" />
          <button className="btn ghost danger" onClick={onDelete}><Icon name="trash" size={16} /> Delete entry</button>
        </footer>
      </div>
    </div>
  );
}
