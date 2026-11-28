import { useRef, useState } from 'react';
import Icon from './Icons';
import { useCaption } from '../context';
import { formatBytes } from '../api';

/** Drag-and-drop / browse uploader with a large preview, file details and replace/remove actions. */
export default function UploadCard({ compact = false }) {
  const { file, preview, info, uploading, loading, selectFile, reset } = useCaption();
  const inputRef = useRef(null);
  const [drag, setDrag] = useState(false);

  const onDrop = (e) => {
    e.preventDefault();
    setDrag(false);
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) selectFile(f);
  };
  const browse = () => inputRef.current && inputRef.current.click();
  const onKey = (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      browse();
    }
  };

  const input = (
    <input ref={inputRef} type="file" hidden accept=".jpg,.jpeg,.png,image/jpeg,image/png"
      data-testid="file-input"
      onChange={(e) => { selectFile(e.target.files[0]); e.target.value = ''; }} />
  );

  if (!file) {
    return (
      <div className={`dropzone ${drag ? 'drag' : ''} ${compact ? 'compact' : ''}`}
        role="button" tabIndex={0} aria-label="Upload an image: drag and drop or press Enter to browse"
        onClick={browse} onKeyDown={onKey}
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)} onDrop={onDrop}>
        {input}
        <span className="dz-icon"><Icon name="upload" size={28} /></span>
        <h3>Drop an image to begin</h3>
        <p>or <span className="link">browse your computer</span></p>
        <div className="chips center">
          <span className="chip">JPG</span><span className="chip">JPEG</span><span className="chip">PNG</span>
          <span className="chip">up to 10 MB</span>
        </div>
      </div>
    );
  }

  return (
    <div className="preview-card" onDragOver={(e) => e.preventDefault()} onDrop={onDrop}>
      {input}
      <div className={`preview-frame ${loading ? 'scanning' : ''}`}>
        <img src={preview} alt={`Preview of ${file.name}`} />
        {loading && (
          <div className="scan" aria-hidden="true">
            <span className="scan-grid" />
            <span className="scan-line" />
            <span className="corner tl" /><span className="corner tr" /><span className="corner bl" /><span className="corner br" />
          </div>
        )}
        {uploading && <div className="preview-overlay"><span className="spinner" /> Validating…</div>}
      </div>
      <div className="file-meta">
        <div className="file-name" title={file.name}><Icon name="image" size={16} /> {file.name}</div>
        <div className="chips">
          {info ? (
            <>
              <span className="chip solid">{info.width} × {info.height} px</span>
              <span className="chip solid">{info.size_readable}</span>
              <span className="chip solid">{info.format}</span>
              {!compact && <span className="chip" title="Mean gray level (OpenCV)">brightness {info.brightness}</span>}
              {!compact && <span className="chip" title="Variance of Laplacian (OpenCV)">sharpness {info.sharpness}</span>}
            </>
          ) : (
            <span className="chip solid">{formatBytes(file.size)}</span>
          )}
        </div>
        <div className="row-actions">
          <button className="btn ghost sm" onClick={browse} disabled={loading}><Icon name="swap" size={16} /> Replace image</button>
          <button className="btn ghost sm danger" onClick={reset} disabled={loading}><Icon name="trash" size={16} /> Remove</button>
        </div>
      </div>
    </div>
  );
}
