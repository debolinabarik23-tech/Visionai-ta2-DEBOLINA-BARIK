import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import Icon from '../components/Icons';
import UploadCard from '../components/UploadCard';
import { useCaption } from '../context';
import { api } from '../api';
import { STAGES } from '../constants';
import { useBackendStatus } from '../hooks';

const STAGE_ICONS = ['image', 'scan', 'eye', 'sparkles', 'hash'];

// Hand-written samples that show the output format. They are NOT live model results.
const EXAMPLES = [
  { scene: 'Beach walk', platform: 'Instagram', short: 'A dog running on the beach.',
    post: 'Quick snap! 🐶\n\nA brown dog running along a sandy beach near the water.', tags: '#dog #beach #beachvibes #seaside' },
  { scene: 'Desk setup', platform: 'LinkedIn', short: 'A laptop on a desk next to a cup of coffee.',
    post: 'Sharing a recent image: a laptop on a desk next to a cup of coffee.\n\nWhat do you make of it?', tags: '#laptop #desk #workspace #technology' },
  { scene: 'Mountain lake', platform: 'Aesthetic', short: 'A mountain with a lake in front of it.',
    post: 'A mountain with a lake in front of it, kept as a small story. ✨', tags: '#mountain #lake #mountainview' },
];

export default function Dashboard() {
  const { file, uploading, loading, generate, error, setError } = useCaption();
  const navigate = useNavigate();
  const status = useBackendStatus();
  const [history, setHistory] = useState(null);

  useEffect(() => { api.history().then((h) => setHistory(h.items)).catch(() => setHistory([])); }, []);

  const avg = history && history.length ? (history.reduce((s, h) => s + (h.total_seconds || 0), 0) / history.length).toFixed(2) : null;
  const modelText = status.state === 'offline' ? 'Offline' : status.state === 'checking' ? 'Connecting…'
    : status.model_error ? 'Failed to load' : status.model_loaded ? 'Ready' : 'Loads on first use';
  const tone = status.state === 'offline' || status.model_error ? 'bad' : status.model_loaded ? 'good' : 'warn';

  const go = () => {
    navigate('/generate');
    generate(false);
  };

  return (
    <div className="page">
      <section className="hero card">
        <div className="hero-text">
          <span className="eyebrow"><Icon name="sparkles" size={14} /> BLIP vision-language model</span>
          <h1>Turn Your Images <span className="grad">Into Stories</span></h1>
          <p>
            Upload a photo and VisionCaption AI describes it three ways, then writes ready-to-post
            captions for Instagram, Facebook and LinkedIn, plus hashtags that match what is actually in the picture.
          </p>
          <ul className="hero-points">
            <li><Icon name="check" size={16} stroke={2.4} /> Short, descriptive and detailed captions</li>
            <li><Icon name="check" size={16} stroke={2.4} /> Tone, length and emoji controls</li>
            <li><Icon name="check" size={16} stroke={2.4} /> Real timings, never staged progress</li>
          </ul>
        </div>
        <div className="hero-upload">
          <UploadCard compact />
          {error && <div className="alert" role="alert"><Icon name="alert" size={18} /> <span>{error}</span>
            <button className="icon-btn" aria-label="Dismiss" onClick={() => setError(null)}><Icon name="x" size={16} /></button></div>}
          <button className="btn primary xl" disabled={!file || uploading || loading} onClick={go}>
            <Icon name="sparkles" size={20} /> {uploading ? 'Validating image…' : 'Generate Caption'}
          </button>
          {!file && <p className="hint">Choose an image to enable caption generation.</p>}
        </div>
      </section>

      <section className="stat-grid" aria-label="Live statistics">
        <div className="card stat"><span className="stat-icon"><Icon name="cpu" /></span><div><div className="stat-label">Model status</div>
          <div className="stat-value small"><span className={`dot-inline ${tone}`} />{modelText}</div>
          <div className="stat-sub">{status.model_id ? status.model_id.split('/').slice(-1)[0] : 'BLIP'}</div></div></div>
        <div className="card stat"><span className="stat-icon"><Icon name="layers" /></span><div><div className="stat-label">Running on</div>
          <div className="stat-value">{status.device ? status.device.toUpperCase() : '–'}</div></div></div>
        <div className="card stat"><span className="stat-icon"><Icon name="zap" /></span><div><div className="stat-label">Average model time</div>
          <div className="stat-value">{avg ? `${avg}s` : '–'}</div><div className="stat-sub">{avg ? 'across saved results' : 'after your first caption'}</div></div></div>
        <div className="card stat"><span className="stat-icon"><Icon name="history" /></span><div><div className="stat-label">Results saved</div>
          <div className="stat-value">{history ? history.length : '–'}</div></div></div>
      </section>

      <section className="card pipeline">
        <h2>How it works</h2>
        <p className="section-lead">The same five stages you will see light up while your image is processed.</p>
        <ol className="flow">
          {STAGES.map((s, i) => (
            <li className="flow-step" key={s.id}>
              <span className="flow-icon"><Icon name={STAGE_ICONS[i]} size={20} /></span>
              <strong>{s.label}</strong>
              <small>{s.detail}</small>
            </li>
          ))}
        </ol>
      </section>

      <section className="card">
        <h2>What you get</h2>
        <p className="section-lead">Illustrative samples that show the format. Your own results come from the model, not from this list.</p>
        <div className="example-grid">
          {EXAMPLES.map((e) => (
            <article className="example" key={e.scene}>
              <div className="example-top"><strong>{e.scene}</strong><span className="chip solid">{e.platform}</span></div>
              <p className="example-short">“{e.short}”</p>
              <div className="example-post">{e.post}</div>
              <div className="example-tags">{e.tags}</div>
            </article>
          ))}
        </div>
      </section>
    </div>
  );
}
