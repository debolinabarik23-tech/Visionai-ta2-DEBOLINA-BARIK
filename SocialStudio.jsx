import { useId, useState } from 'react';
import Icon from './Icons';
import { CopyButton } from './CaptionResults';
import { useToast } from './Toast';
import { LENGTHS, PLATFORMS, TONES } from '../constants';
import { copyText, socialToText, useCaption } from '../context';

const toneLabel = (id) => TONES.find((t) => t.id === id)?.label || id;

function optionsText(platform, o) {
  if (!o) return '';
  const emoji = platform === 'linkedin' ? 'no emojis on LinkedIn' : o.emoji ? 'with emojis' : 'without emojis';
  return `${toneLabel(o.tone)} · ${o.length} · ${emoji}`;
}

/** Tabs + platform card + hashtag generator. Used by the live studio and (read-only) by History. */
export function SocialPlatforms({ social, busy = null, onRegenerate = null }) {
  const uid = useId();
  const available = PLATFORMS.filter((p) => social.platforms?.[p.id]);
  const [active, setActive] = useState(available[0]?.id);
  const current = available.find((p) => p.id === active) || available[0];
  if (!current) return null;
  const post = social.platforms[current.id];
  const isBusy = busy === 'all' || busy === current.id;
  const onKey = (e) => {
    const i = available.findIndex((p) => p.id === current.id);
    const next = e.key === 'ArrowRight' ? i + 1 : e.key === 'ArrowLeft' ? i - 1 : null;
    if (next === null) return;
    e.preventDefault();
    const target = available[(next + available.length) % available.length];
    setActive(target.id);
    document.getElementById(`${uid}-tab-${target.id}`)?.focus();
  };

  return (
    <>
      <div className="platform-tabs" role="tablist" aria-label="Social platforms" onKeyDown={onKey}>
        {available.map((p) => (
          <button key={p.id} id={`${uid}-tab-${p.id}`} role="tab" aria-selected={p.id === current.id}
            aria-controls={`${uid}-panel`} tabIndex={p.id === current.id ? 0 : -1}
            className={`platform-tab platform-${p.id} ${p.id === current.id ? 'on' : ''}`} onClick={() => setActive(p.id)}>
            <Icon name={p.icon} size={18} /> {p.label}
          </button>
        ))}
      </div>

      <div className={`post-card platform-${current.id}`} role="tabpanel" id={`${uid}-panel`} aria-labelledby={`${uid}-tab-${current.id}`} aria-busy={isBusy}>
        <div className="post-head">
          <span className="post-avatar"><Icon name={current.icon} size={18} /></span>
          <div><strong>{current.label} caption</strong><small>{current.note}</small></div>
          {!isBusy && <span className="chars">{post.caption.length} characters</span>}
        </div>
        {isBusy ? (
          <div className="skeleton lines tall" aria-label="Writing caption"><span /><span /><span /></div>
        ) : (
          <>
            <div className="post-text" data-testid={`post-${current.id}`}>{post.caption}</div>
            {post.hashtags?.length > 0 && (
              <div className="tag-row" aria-label="Hashtags">{post.hashtags.map((t) => <span className="hashtag" key={t}>{t}</span>)}</div>
            )}
            <div className="post-meta">{optionsText(current.id, post.options || social.options)}</div>
          </>
        )}
        <div className="caption-actions">
          <CopyButton text={post.caption} label="Copy caption" toastMessage={`${current.label} caption copied`} />
          <CopyButton text={(post.hashtags || []).join(' ')} label="Copy hashtags" icon="hash" toastMessage={`${current.label} hashtags copied`} />
          {onRegenerate && (
            <button className="btn ghost sm" onClick={() => onRegenerate(current.id)} disabled={!!busy}>
              <Icon name="refresh" size={16} /> {busy === current.id ? 'Writing…' : 'Regenerate caption'}
            </button>
          )}
        </div>
      </div>

      {social.hashtags?.length > 0 && (
        <div className="hashtag-card">
          <div className="hashtag-head">
            <div><strong>Hashtag generator</strong><small>{social.hashtags.length} tags taken from what the description actually mentions</small></div>
            <CopyButton text={social.hashtags.join(' ')} label="Copy all hashtags" icon="hash" toastMessage="All hashtags copied" />
          </div>
          <div className="tag-row">{social.hashtags.map((t) => <span className="hashtag" key={t}>{t}</span>)}</div>
        </div>
      )}
    </>
  );
}

export default function SocialStudio({ round }) {
  const { socialOptions, setSocialOptions, regenerateSocial, loading } = useCaption();
  const toast = useToast();
  const { social, socialBusy: busy } = round;
  const set = (patch) => setSocialOptions((o) => ({ ...o, ...patch }));
  const regenerate = (platform = null) => regenerateSocial(round.key, platform);
  const copyAll = async () => {
    if (await copyText(socialToText(social))) toast.success('Everything copied', 'All captions and hashtags are on your clipboard.');
    else toast.error('Copy failed', 'Your browser blocked clipboard access.');
  };

  return (
    <section className="card studio" aria-labelledby="studio-title">
      <header className="studio-head">
        <div>
          <h2 id="studio-title">Social Media Caption Studio</h2>
          <p>Ready-to-post captions written from the description of your image. Nothing is added that the description doesn’t say.</p>
        </div>
        {social && (
          <span className={`engine-badge ${social.engine}`}
            title={social.engine === 'llm' ? 'Written by the language model configured on the server.'
              : 'Written from templates around the description. Set VISIONCAPTION_LLM_* on the server to use an LLM.'}>
            <Icon name={social.engine === 'llm' ? 'sparkles' : 'layers'} size={14} /> {social.engine_label}
          </span>
        )}
      </header>

      <div className="studio-options">
        <div className="opt-group">
          <span className="opt-label" id="tone-label">Tone</span>
          <div className="seg-wrap" role="radiogroup" aria-labelledby="tone-label">
            {TONES.map((t) => (
              <button key={t.id} role="radio" aria-checked={socialOptions.tone === t.id}
                className={`pill ${socialOptions.tone === t.id ? 'on' : ''}`} onClick={() => set({ tone: t.id })}>{t.label}</button>
            ))}
          </div>
        </div>
        <div className="opt-row">
          <div className="opt-group">
            <span className="opt-label" id="length-label">Length</span>
            <div className="segmented" role="radiogroup" aria-labelledby="length-label">
              {LENGTHS.map((l) => (
                <button key={l.id} role="radio" aria-checked={socialOptions.length === l.id}
                  className={socialOptions.length === l.id ? 'on' : ''} onClick={() => set({ length: l.id })}>{l.label}</button>
              ))}
            </div>
          </div>
          <div className="opt-group">
            <span className="opt-label" id="emoji-label">Emoji</span>
            <div className="segmented" role="radiogroup" aria-labelledby="emoji-label">
              <button role="radio" aria-checked={socialOptions.emoji} className={socialOptions.emoji ? 'on' : ''} onClick={() => set({ emoji: true })}>With emojis</button>
              <button role="radio" aria-checked={!socialOptions.emoji} className={!socialOptions.emoji ? 'on' : ''} onClick={() => set({ emoji: false })}>Without emojis</button>
            </div>
          </div>
          <button className="btn primary" onClick={() => regenerate()} disabled={!!busy || loading}>
            <Icon name="wand" size={18} /> {busy === 'all' ? 'Writing…' : social ? 'Regenerate with these options' : 'Write social captions'}
          </button>
        </div>
      </div>

      {round.socialStale && social && (
        <div className="notice"><Icon name="info" size={18} /><span>You regenerated a description after these captions were written. Regenerate to base them on the new text.</span></div>
      )}

      {social ? (
        <SocialPlatforms social={social} busy={busy} onRegenerate={regenerate} />
      ) : busy ? (
        <div className="skeleton lines tall" aria-label="Writing captions"><span /><span /><span /></div>
      ) : (
        <div className="empty">
          <span className="empty-icon"><Icon name="hash" size={26} /></span>
          <p>{round.socialError ? 'The social captions could not be written.' : 'No social captions for this result yet.'}</p>
          {round.socialError && <small>{round.socialError}</small>}
        </div>
      )}

      {social && (
        <div className="studio-foot">
          <button className="btn primary" onClick={copyAll}><Icon name="copy" size={18} /> Copy everything</button>
          <small className="muted">Copies all four captions and the hashtag list.</small>
        </div>
      )}
    </section>
  );
}
