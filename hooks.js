import { useEffect, useState } from 'react';
import { api } from './api';

/** Polls /api/health so the sidebar and dashboard show the same live backend/model status. */
export function useBackendStatus(intervalMs = 8000) {
  const [status, setStatus] = useState({ state: 'checking' });
  useEffect(() => {
    let alive = true;
    const check = () =>
      api
        .health()
        .then((h) => alive && setStatus({ state: 'online', ...h }))
        .catch(() => alive && setStatus({ state: 'offline' }));
    check();
    const t = setInterval(check, intervalMs);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [intervalMs]);
  return status;
}

export function formatDateTime(iso) {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  return `${d.toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' })} · ${d.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' })}`;
}
