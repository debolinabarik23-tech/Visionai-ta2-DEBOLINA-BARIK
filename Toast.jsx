import { createContext, useCallback, useContext, useMemo, useRef, useState } from 'react';
import Icon from './Icons';

const ToastCtx = createContext({ push() {}, success() {}, error() {}, info() {} });
export const useToast = () => useContext(ToastCtx);

const ICONS = { success: 'check', error: 'alert', info: 'info' };

export function ToastProvider({ children }) {
  const [items, setItems] = useState([]);
  const counter = useRef(0);

  const dismiss = useCallback((id) => setItems((list) => list.filter((t) => t.id !== id)), []);
  const push = useCallback(
    ({ type = 'info', title, message, ms = 3400 }) => {
      const id = ++counter.current;
      setItems((list) => [...list.slice(-3), { id, type, title, message }]);
      setTimeout(() => dismiss(id), type === 'error' ? Math.max(ms, 6000) : ms);
    },
    [dismiss]
  );
  const api = useMemo(
    () => ({
      push,
      success: (title, message) => push({ type: 'success', title, message }),
      error: (title, message) => push({ type: 'error', title, message }),
      info: (title, message) => push({ type: 'info', title, message }),
    }),
    [push]
  );

  return (
    <ToastCtx.Provider value={api}>
      {children}
      <div className="toasts" role="region" aria-label="Notifications" aria-live="polite">
        {items.map((t) => (
          <div className={`toast ${t.type}`} key={t.id} role={t.type === 'error' ? 'alert' : 'status'}>
            <span className="toast-icon"><Icon name={ICONS[t.type]} size={18} /></span>
            <div className="toast-body">
              <strong>{t.title}</strong>
              {t.message && <span>{t.message}</span>}
            </div>
            <button className="icon-btn" aria-label="Dismiss notification" onClick={() => dismiss(t.id)}>
              <Icon name="x" size={16} />
            </button>
          </div>
        ))}
      </div>
    </ToastCtx.Provider>
  );
}
