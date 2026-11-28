import { useEffect, useState } from 'react';
import { HashRouter, Route, Routes, Navigate, useLocation } from 'react-router-dom';
import Sidebar from './components/Sidebar';
import Icon from './components/Icons';
import { ToastProvider } from './components/Toast';
import { CaptionProvider } from './context';
import Dashboard from './pages/Dashboard';
import Generate from './pages/Generate';
import History from './pages/History';
import Datasets from './pages/Datasets';
import ModelInfo from './pages/ModelInfo';
import About from './pages/About';

/** Re-keys the page on navigation so every route fades in (see .page in styles.css). */
function AnimatedRoutes() {
  const location = useLocation();
  useEffect(() => { window.scrollTo({ top: 0 }); }, [location.pathname]);
  return (
    <Routes location={location} key={location.pathname}>
      <Route path="/" element={<Dashboard />} />
      <Route path="/generate" element={<Generate />} />
      <Route path="/history" element={<History />} />
      <Route path="/datasets" element={<Datasets />} />
      <Route path="/model" element={<ModelInfo />} />
      <Route path="/about" element={<About />} />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}

export default function App() {
  const [open, setOpen] = useState(false);
  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => e.key === 'Escape' && setOpen(false);
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [open]);

  return (
    <HashRouter>
      <ToastProvider>
        <CaptionProvider>
          <div className="shell">
            <Sidebar open={open} onClose={() => setOpen(false)} />
            <div className="main">
              <header className="topbar">
                <button className="icon-btn" aria-label="Open menu" onClick={() => setOpen(true)}><Icon name="menu" /></button>
                <span className="brand-logo sm"><Icon name="sparkles" size={16} stroke={2} /></span>
                <strong>VisionCaption <span className="grad">AI</span></strong>
              </header>
              <main>
                <AnimatedRoutes />
              </main>
              <footer className="footer">
                <div className="footer-brand">
                  <span className="brand-logo sm"><Icon name="sparkles" size={14} stroke={2} /></span>
                  <strong>VisionCaption <span className="grad">AI</span></strong>
                </div>
                <p>Images in, stories out. Descriptions come from a pretrained BLIP model running on your own backend.</p>
              </footer>
            </div>
          </div>
        </CaptionProvider>
      </ToastProvider>
    </HashRouter>
  );
}
