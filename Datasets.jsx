import { useEffect, useState } from 'react';
import Icon from '../components/Icons';
import { api } from '../api';

export default function Datasets() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => { api.datasetsInfo().then(setData).catch((e) => setError(e.message)); }, []);

  return (
    <div className="page">
      <header className="page-head">
        <h1>Dataset Information</h1>
        <p>Datasets supported by the optional fine-tuning and evaluation modules.</p>
      </header>
      <div className="notice">
        <Icon name="info" size={18} />
        <span>
          The web app does <strong>not</strong> need a dataset: it uses pretrained BLIP weights. Datasets are only for
          fine-tuning (<code>train.py</code>) and scoring (<code>evaluate.py</code>), and are never downloaded automatically.
        </span>
      </div>
      {error && <div className="alert" role="alert"><Icon name="alert" size={18} /> {error}</div>}
      <div className="dataset-grid">
        {(data?.datasets || []).map((d) => (
          <article className="card dataset" key={d.name}>
            <h2>{d.name}</h2>
            <p>{d.description}</p>
            <dl>
              <div><dt>Images</dt><dd>{d.images.toLocaleString()}</dd></div>
              <div><dt>Captions / image</dt><dd>{d.captions_per_image}</dd></div>
              <div><dt>Download size</dt><dd>{d.size}</dd></div>
              <div><dt>Splits</dt><dd>{d.official_splits}</dd></div>
            </dl>
            <a className="btn ghost sm" href={d.url} target="_blank" rel="noreferrer noopener">
              Get dataset <Icon name="arrow" size={16} />
            </a>
          </article>
        ))}
      </div>
      <section className="card">
        <h2>Dataset preparation module (<code>dataset.py</code>)</h2>
        <ol className="plain-list">
          <li>Load image–caption pairs from the dataset’s own file format.</li>
          <li>Split by image into train / validation / test (official splits are used when available).</li>
          <li>Preprocess images (EXIF fix, RGB, resize and normalise to 384×384).</li>
          <li>Tokenize captions with the BERT tokenizer used by BLIP; padding is masked out of the loss.</li>
          <li>Feed batches to <code>train.py</code> and <code>evaluate.py</code>.</li>
        </ol>
        <pre className="code">{`python dataset.py --dataset flickr8k --root /path/to/flickr8k --inspect
python train.py   --dataset flickr8k --root /path/to/flickr8k --epochs 3
python evaluate.py --dataset flickr8k --root /path/to/flickr8k --model <checkpoint>`}</pre>
      </section>
    </div>
  );
}
