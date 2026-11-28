import Icon from '../components/Icons';
import UploadCard from '../components/UploadCard';
import CaptionResults from '../components/CaptionResults';
import ProcessingView from '../components/ProcessingView';
import SocialStudio from '../components/SocialStudio';
import { useCaption } from '../context';

export default function Generate() {
  const { file, uploading, loading, rounds, generate, error, setError } = useCaption();

  return (
    <div className="page">
      <header className="page-head">
        <h1>Generate Caption</h1>
        <p>Upload an image to get three descriptions and ready-to-post social captions.</p>
      </header>

      {error && (
        <div className="alert" role="alert">
          <Icon name="alert" size={18} /> <span>{error}</span>
          <button className="icon-btn" aria-label="Dismiss" onClick={() => setError(null)}><Icon name="x" size={16} /></button>
        </div>
      )}

      <div className="two-col workbench">
        <section className="card">
          <h2>Your image</h2>
          <UploadCard />
          <button className="btn primary xl" disabled={!file || uploading || loading}
            onClick={() => generate(false)}>
            <Icon name="sparkles" size={20} />
            {loading ? 'Generating…' : rounds.length ? 'Regenerate captions' : 'Generate Caption'}
          </button>
        </section>

        <section className="card">
          <h2>Image descriptions</h2>
          {loading ? (
            <ProcessingView />
          ) : rounds.length === 0 ? (
            <div className="empty">
              <span className="empty-icon"><Icon name="sparkles" size={28} /></span>
              <p>Your captions will appear here.</p>
              <small>Short, descriptive and detailed, followed by captions for Instagram, Facebook, LinkedIn and an aesthetic one-liner.</small>
            </div>
          ) : (
            <CaptionResults />
          )}
        </section>
      </div>

      {!loading && rounds.length > 0 && <SocialStudio round={rounds[0]} />}
    </div>
  );
}
