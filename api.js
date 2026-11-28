// Thin wrapper around the Flask API. Every function throws an Error with a human-readable message.
const BASE = import.meta.env.VITE_API_URL || '';
const NET_MSG = 'Cannot reach the server. Make sure the Flask backend is running (python app.py).';

async function request(path, options = {}) {
  let res;
  try {
    res = await fetch(`${BASE}${path}`, options);
  } catch {
    throw new Error(NET_MSG);
  }
  let data = null;
  try {
    data = await res.json();
  } catch {
    /* non-JSON response */
  }
  if (!res.ok) {
    throw new Error((data && data.error) || `Request failed (HTTP ${res.status}).`);
  }
  return data;
}

export const api = {
  health: () => request('/api/health'),
  modelInfo: () => request('/api/model-info'),
  datasetsInfo: () => request('/api/datasets-info'),
  history: () => request('/api/history'),
  clearHistory: () => request('/api/history', { method: 'DELETE' }),
  deleteHistoryItem: (id) => request(`/api/history/${id}`, { method: 'DELETE' }),
  patchHistoryItem: (id, body) =>
    request(`/api/history/${id}`, { method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),

  upload(file) {
    const form = new FormData();
    form.append('image', file);
    return request('/api/upload', { method: 'POST', body: form });
  },
  deleteUpload: (id) => request(`/api/upload/${id}`, { method: 'DELETE' }),

  caption({ uploadId, filename, variation = false, styles = ['short', 'descriptive', 'detailed'], saveHistory = true, social = null }) {
    return request('/api/caption', { method: 'POST', body: captionForm({ uploadId, filename, variation, styles, saveHistory, social }) });
  },

  /** Social captions from existing descriptions (the text layer; BLIP is not involved). */
  social({ descriptions, tone, length, emoji, platforms, seed }) {
    return request('/api/social', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ descriptions, tone, length, emoji, platforms, seed }),
    });
  },

  /**
   * Streams the real pipeline stages ({event:'stage'|'caption'|'done'|'error'}) as the server
   * works, and resolves with the final result. Falls back to the plain endpoint if the browser
   * cannot read streams (the UI then shows an honest, indeterminate loader).
   */
  async captionStream(args, onEvent = () => {}) {
    let res;
    try {
      res = await fetch(`${BASE}/api/caption/stream`, { method: 'POST', body: captionForm({ ...args, saveHistory: true }) });
    } catch {
      throw new Error(NET_MSG);
    }
    if (!res.ok) {
      let data = null;
      try { data = await res.json(); } catch { /* non-JSON */ }
      throw new Error((data && data.error) || `Request failed (HTTP ${res.status}).`);
    }
    if (!res.body || !res.body.getReader) {
      onEvent({ event: 'indeterminate' });
      return api.caption({ ...args, social: args.social });
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let result = null;
    const handle = (line) => {
      if (!line.trim()) return;
      const ev = JSON.parse(line);
      if (ev.event === 'error') throw new Error(ev.error || 'The server could not process this image.');
      if (ev.event === 'done') result = ev.result;
      onEvent(ev);
    };
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop();
        lines.forEach(handle);
      }
      handle(buffer);
    } catch (e) {
      if (e instanceof TypeError) throw new Error(NET_MSG);
      throw e;
    }
    if (!result) throw new Error('The server closed the connection before the captions were finished.');
    return result;
  },
};

function captionForm({ uploadId, filename, variation, styles, saveHistory = true, social }) {
  const form = new FormData();
  form.append('upload_id', uploadId);
  form.append('filename', filename);
  form.append('variation', String(variation));
  form.append('styles', (styles || ['short', 'descriptive', 'detailed']).join(','));
  form.append('save_history', String(saveHistory));
  if (social) {
    form.append('social', 'true');
    form.append('tone', social.tone);
    form.append('length', social.length);
    form.append('emoji', String(social.emoji));
  }
  return form;
}

export const ALLOWED_TYPES = ['image/jpeg', 'image/png'];
export const ALLOWED_EXT = ['jpg', 'jpeg', 'png'];
export const MAX_BYTES = 10 * 1024 * 1024;

export function validateFile(file) {
  const ext = file.name.split('.').pop().toLowerCase();
  if (!ALLOWED_EXT.includes(ext) || (file.type && !ALLOWED_TYPES.includes(file.type))) {
    return 'Unsupported file type. Please choose a JPG, JPEG or PNG image.';
  }
  if (file.size === 0) return 'This file is empty.';
  if (file.size > MAX_BYTES) {
    return `File is too large (${(file.size / 1048576).toFixed(1)} MB). Maximum size is 10 MB.`;
  }
  return null;
}

export function formatBytes(n) {
  if (n < 1024) return `${n} B`;
  if (n < 1048576) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1048576).toFixed(2)} MB`;
}
