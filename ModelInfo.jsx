import { useEffect, useState } from 'react';
import Icon from '../components/Icons';
import { api } from '../api';
import { useBackendStatus } from '../hooks';

export default function ModelInfo() {
  const [m, setM] = useState(null);
  const [error, setError] = useState(null);
  const health = useBackendStatus(15000);
  const engine = health.social_engine;
  useEffect(() => { api.modelInfo().then(setM).catch((e) => setError(e.message)); }, []);

  const rows = m && [
    ['Model', m.model_id],
    ['Mode', m.mode],
    ['Device', m.device],
    ['Status', m.loaded ? `Loaded${m.load_seconds ? ` in ${m.load_seconds}s` : ''}` : 'Not loaded yet (loads on first caption request)'],
    ['Parameters', m.parameters_readable || 'shown after the model loads'],
    ['Precision', m.half_precision ? 'float16 (GPU)' : 'float32'],
    ['Cached image features', String(m.feature_cache_entries ?? 0)],
    ['PyTorch', `${m.framework.torch}${m.framework.cuda_available ? ' (CUDA available)' : ' (CPU)'}`],
    ...Object.entries(m.config || {}).map(([k, v]) => [k.replace(/_/g, ' '), String(v)]),
  ];

  return (
    <div className="page">
      <header className="page-head">
        <h1>Model Information</h1>
        <p>BLIP — Bootstrapping Language-Image Pre-training (Salesforce Research).</p>
      </header>
      {error && <div className="alert" role="alert"><Icon name="alert" size={18} /> {error}</div>}
      {m?.last_error && <div className="alert" role="alert"><Icon name="alert" size={18} /> Last load error: {m.last_error}</div>}

      <section className="card">
        <h2>Pipeline</h2>
        <div className="flow">
          {[
            ['Image input', 'Pillow decodes; OpenCV analyses'],
            ['Preprocessing', 'BlipProcessor → 384×384 tensor'],
            ['Vision encoder', 'Vision Transformer (ViT), runs once per image and is reused by all styles'],
            ['Feature extraction', 'Sequence of patch embeddings'],
            ['Language decoder', 'BERT-style decoder with cross-attention'],
            ['Generated caption', 'Beam search or sampling → text'],
          ].map(([t, d], i) => (
            <div className="flow-step" key={t}><span className="flow-num">{i + 1}</span><strong>{t}</strong><small>{d}</small></div>
          ))}
        </div>
      </section>

      <div className="two-col">
        <section className="card">
          <h2>Live model details</h2>
          {!m && !error && <div className="muted"><span className="spinner dark" /> Loading…</div>}
          {rows && <dl className="kv">{rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>}
        </section>
        <section className="card">
          <h2>Caption styles</h2>
          <p className="muted">All three styles use the same pretrained weights. They differ only in how the decoder searches for words.</p>
          {m && Object.entries(m.styles).map(([name, cfg]) => (
            <div className="style-row" key={name}>
              <span className="style-badge">{name}</span>
              <code>{Object.entries(cfg).map(([k, v]) => `${k}=${v}`).join(', ')}</code>
            </div>
          ))}
          <p className="muted">“Generate alternatives” switches to nucleus sampling (top-p 0.9), so each press can give a different caption.</p>
        </section>
      </div>

      <section className="card">
        <h2>Social caption layer</h2>
        <p className="muted">BLIP is the only image-understanding model. Social captions are written by a separate text layer that only sees BLIP’s descriptions, never the pixels.</p>
        <dl className="kv">
          <div><dt>Engine in use</dt><dd>{engine ? engine.label : '…'}</dd></div>
          <div><dt>Type</dt><dd>{engine ? (engine.engine === 'llm' ? 'External LLM (configured on the server)' : 'Rule-based templates, not an LLM') : '…'}</dd></div>
        </dl>
        <p className="muted">To use an LLM, set <code>VISIONCAPTION_LLM_PROVIDER</code> and <code>VISIONCAPTION_LLM_API_KEY</code> on the server. The key is never sent to the browser. If the LLM is unreachable, the templates are used and the interface says so.</p>
      </section>

      <section className="card">
        <h2>Pretrained inference vs. fine-tuning</h2>
        <div className="two-col tight">
          <div className="callout"><h3>Pretrained inference <small>(this web app)</small></h3><p>Loads published weights and only runs them. No weights change. Needs no dataset.</p></div>
          <div className="callout alt"><h3>Fine-tuning <small>(train.py, optional)</small></h3><p>Continues training on COCO / Flickr to adapt the weights. Produces a new checkpoint you can serve by setting <code>VISIONCAPTION_MODEL</code>.</p></div>
        </div>
      </section>
    </div>
  );
}
