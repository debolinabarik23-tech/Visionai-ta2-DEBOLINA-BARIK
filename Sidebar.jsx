import { NavLink } from 'react-router-dom';
import Icon from './Icons';
import { useBackendStatus } from '../hooks';

const NAV = [
  { to: '/', label: 'Dashboard', icon: 'dashboard', end: true },
  { to: '/generate', label: 'Generate Caption', icon: 'sparkles' },
  { to: '/history', label: 'Caption History', icon: 'history' },
  { to: '/datasets', label: 'Dataset Information', icon: 'database' },
  { to: '/model', label: 'Model Information', icon: 'cpu' },
  { to: '/about', label: 'About Project', icon: 'info' },
];

export default function Sidebar({ open, onClose }) {
  const s = useBackendStatus();
  const label =
    s.state === 'offline' ? 'Backend offline'
    : s.state === 'checking' ? 'Connecting…'
    : s.model_loaded ? `Model ready · ${s.device}`
    : s.model_error ? 'Model failed to load'
    : 'Backend online · model loads on first use';
  const tone = s.state === 'offline' || s.model_error ? 'bad' : s.model_loaded ? 'good' : 'warn';

  return (
    <>
      <div className={`scrim ${open ? 'show' : ''}`} onClick={onClose} />
      <aside className={`sidebar ${open ? 'open' : ''}`} aria-label="Main navigation">
        <div className="brand">
          <span className="brand-logo"><Icon name="sparkles" size={20} stroke={2} /></span>
          <div>
            <div className="brand-name">VisionCaption <span>AI</span></div>
            <div className="brand-sub">Images into stories</div>
          </div>
        </div>
        <nav>
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} end={n.end} onClick={onClose}
              className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}>
              <Icon name={n.icon} />
              <span>{n.label}</span>
            </NavLink>
          ))}
        </nav>
        <div className={`status-card ${tone}`} title={s.model_error || ''}>
          <span className="dot" />
          <div>
            <div className="status-title">{label}</div>
            <div className="status-sub">{s.model_id ? s.model_id.split('/').slice(-1)[0] : 'Flask API'}</div>
          </div>
        </div>
      </aside>
    </>
  );
}
