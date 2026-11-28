import { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react';
import { api, validateFile } from './api';
import { DEFAULT_SOCIAL_OPTIONS, PLATFORMS } from './constants';
import { useToast } from './components/Toast';

const Ctx = createContext(null);
export const useCaption = () => useContext(Ctx);

export const STYLE_LABELS = { short: 'Short', descriptive: 'Descriptive', detailed: 'Detailed' };

/**
 * Folds one streamed backend event into the processing state. Nothing here is simulated:
 * a stage only becomes active when the server reports that it has started, and its duration is
 * the real time between two server events.
 */
function advance(proc, ev) {
  if (ev.event === 'indeterminate') return { ...proc, indeterminate: true };
  if (ev.event !== 'stage') return proc;
  if (ev.stage === 'model_load') return { ...proc, loadingModel: true };
  const now = performance.now();
  let idx = proc.idx;
  let decodes = proc.decodes;
  let style = proc.style;
  if (ev.stage === 'preprocess') idx = 0;
  else if (ev.stage === 'encode') idx = 1;
  else if (ev.stage === 'decode') {
    idx = decodes === 0 ? 2 : 3;
    decodes += 1;
    style = ev.style;
  } else if (ev.stage === 'finalize') idx = 4;
  const marks = { ...proc.marks };
  if (marks[idx] === undefined) marks[idx] = now;
  const cached = ev.cached ? { ...proc.cached, [idx]: true } : proc.cached;
  return { ...proc, idx, decodes, style, marks, cached, loadingModel: false };
}

const labelOf = (id) => PLATFORMS.find((p) => p.id === id)?.label || id;

/** Remember which options each platform's caption was written with (they can differ after a single regenerate). */
function tagOptions(social) {
  const platforms = Object.fromEntries(
    Object.entries(social.platforms).map(([k, v]) => [k, { ...v, options: v.options || social.options }])
  );
  return { ...social, platforms };
}

/** Holds the current image + generated captions so Dashboard and Generate pages share them. */
export function CaptionProvider({ children }) {
  const toast = useToast();
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [uploadId, setUploadId] = useState(null);
  const [info, setInfo] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [loading, setLoading] = useState(false);
  const [processing, setProcessing] = useState(null); // live pipeline state while generating
  const [error, setError] = useState(null);
  const [rounds, setRounds] = useState([]); // newest first
  const [socialOptions, setSocialOptions] = useState(DEFAULT_SOCIAL_OPTIONS);
  const previewRef = useRef(null);
  const uploadIdRef = useRef(null);
  const fileRef = useRef(null);
  const roundsRef = useRef([]);
  const optionsRef = useRef(DEFAULT_SOCIAL_OPTIONS);
  useEffect(() => { roundsRef.current = rounds; }, [rounds]);
  useEffect(() => { optionsRef.current = socialOptions; }, [socialOptions]);

  const revoke = () => {
    if (previewRef.current) URL.revokeObjectURL(previewRef.current);
    previewRef.current = null;
  };
  useEffect(() => revoke, []);

  const reset = useCallback(() => {
    if (uploadIdRef.current) api.deleteUpload(uploadIdRef.current).catch(() => {});
    uploadIdRef.current = null;
    fileRef.current = null;
    revoke();
    setFile(null);
    setPreview(null);
    setUploadId(null);
    setInfo(null);
    setRounds([]);
    setError(null);
    setLoading(false);
    setProcessing(null);
    setUploading(false);
  }, []);

  const selectFile = useCallback(
    async (f) => {
      if (!f) return;
      const problem = validateFile(f);
      if (problem) {
        setError(problem);
        toast.error('Image not accepted', problem);
        return;
      }
      if (uploadIdRef.current) api.deleteUpload(uploadIdRef.current).catch(() => {});
      uploadIdRef.current = null;
      revoke();
      previewRef.current = URL.createObjectURL(f);
      fileRef.current = f;
      setFile(f);
      setPreview(previewRef.current);
      setRounds([]);
      setInfo(null);
      setUploadId(null);
      setError(null);
      setUploading(true);
      try {
        const res = await api.upload(f); // server-side validation + file info
        uploadIdRef.current = res.upload_id;
        setUploadId(res.upload_id);
        setInfo(res.info);
      } catch (e) {
        setError(e.message);
        toast.error('Upload failed', e.message);
        revoke();
        fileRef.current = null;
        setFile(null);
        setPreview(null);
      } finally {
        setUploading(false);
      }
    },
    [toast]
  );

  const updateRound = useCallback((key, fn) => {
    setRounds((prev) => prev.map((r) => (r.key === key ? fn(r) : r)));
  }, []);

  const generate = useCallback(
    async (variation = false) => {
      const id = uploadIdRef.current;
      const f = fileRef.current;
      if (!id || !f) {
        setError('Please choose an image first.');
        return;
      }
      setLoading(true);
      setError(null);
      setProcessing({ startedAt: performance.now(), idx: -1, decodes: 0, style: null, marks: {}, cached: {}, loadingModel: false });
      const t0 = performance.now();
      try {
        const res = await api.captionStream(
          { uploadId: id, filename: f.name, variation, social: optionsRef.current },
          (ev) => setProcessing((p) => (p ? advance(p, ev) : p))
        );
        const round = {
          key: res.history_id || String(Date.now()),
          historyId: res.history_id || null,
          label: variation ? 'Alternative' : 'Original',
          captions: res.captions,
          total_seconds: res.total_seconds,
          preprocess_seconds: res.preprocess_seconds,
          encode_seconds: res.encode_seconds,
          features_cached: res.features_cached,
          round_trip_seconds: (performance.now() - t0) / 1000,
          device: res.device,
          model_id: res.model_id,
          social: res.social ? tagOptions(res.social) : null,
          socialError: res.social_error || null,
          socialBusy: null,
          socialStale: false,
        };
        setRounds((prev) => [round, ...prev]);
        if (res.social_error) toast.info('Social captions unavailable', res.social_error);
        else toast.success('Captions ready', `Generated in ${res.total_seconds}s`);
      } catch (e) {
        setError(e.message);
        toast.error('Could not generate captions', e.message);
      } finally {
        setLoading(false);
        setProcessing(null);
      }
    },
    [toast]
  );

  /** Regenerate ONE description (short / descriptive / detailed) with sampling and save it. */
  const regenerateCaption = useCallback(
    async (roundKey, style) => {
      const id = uploadIdRef.current;
      const f = fileRef.current;
      if (!id || !f) return false;
      try {
        const res = await api.caption({ uploadId: id, filename: f.name, variation: true, styles: [style], saveHistory: false });
        const fresh = res.captions[0];
        updateRound(roundKey, (r) => ({
          ...r,
          captions: r.captions.map((c) => (c.style === style ? { ...fresh, regenerated: true } : c)),
          socialStale: !!r.social,
        }));
        const round = roundsRef.current.find((r) => r.key === roundKey);
        if (round?.historyId) {
          api.patchHistoryItem(round.historyId, { captions: [{ style, text: fresh.text, seconds: fresh.seconds }] }).catch(() => {});
        }
        toast.success(`${STYLE_LABELS[style]} caption regenerated`, `${fresh.seconds}s`);
        return true;
      } catch (e) {
        toast.error('Could not regenerate', e.message);
        return false;
      }
    },
    [toast, updateRound]
  );

  /** Regenerate social captions for one platform (or all) using the selected tone/length/emoji. */
  const regenerateSocial = useCallback(
    async (roundKey, platform = null) => {
      const round = roundsRef.current.find((r) => r.key === roundKey);
      if (!round) return false;
      const descriptions = Object.fromEntries(round.captions.filter((c) => c.text).map((c) => [c.style, c.text]));
      updateRound(roundKey, (r) => ({ ...r, socialBusy: platform || 'all', socialError: null }));
      try {
        const res = await api.social({
          descriptions,
          ...optionsRef.current,
          platforms: platform ? [platform] : PLATFORMS.map((p) => p.id),
          seed: Math.floor(Math.random() * 1e9) + 1,
        });
        const fresh = tagOptions(res);
        let merged = fresh;
        if (platform && round.social) {
          merged = {
            ...round.social,
            ...fresh,
            platforms: { ...round.social.platforms, ...fresh.platforms },
            hashtags: round.social.engine === fresh.engine ? round.social.hashtags : fresh.hashtags,
          };
        }
        updateRound(roundKey, (r) => ({ ...r, social: merged, socialBusy: null, socialStale: platform ? r.socialStale : false }));
        if (round.historyId) api.patchHistoryItem(round.historyId, { social: merged }).catch(() => {});
        toast.success(platform ? `${labelOf(platform)} caption regenerated` : 'Social captions regenerated', res.engine_label);
        if (res.llm_error) toast.info('LLM unavailable, used templates', res.llm_error);
        return true;
      } catch (e) {
        updateRound(roundKey, (r) => ({ ...r, socialBusy: null, socialError: e.message }));
        toast.error('Could not write social captions', e.message);
        return false;
      }
    },
    [toast, updateRound]
  );

  const value = {
    file, preview, uploadId, info, uploading, loading, processing, error, rounds,
    socialOptions, setSocialOptions,
    setError, selectFile, generate, reset, regenerateCaption, regenerateSocial,
  };
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

/** Plain-text export of one social result (used by Copy Everything and Download). */
export function socialToText(social, indent = '') {
  if (!social) return '';
  const lines = [];
  PLATFORMS.forEach(({ id, label }) => {
    const p = social.platforms?.[id];
    if (!p) return;
    lines.push(`${indent}${label}`, ...p.caption.split('\n').map((l) => indent + l));
    if (p.hashtags?.length) lines.push(indent + p.hashtags.join(' '));
    lines.push('');
  });
  if (social.hashtags?.length) lines.push(`${indent}All hashtags`, indent + social.hashtags.join(' '));
  return lines.join('\n').trim();
}

export function captionsToText(file, info, rounds) {
  const lines = ['VisionCaption AI - generated captions', '======================================'];
  if (info) {
    lines.push(`Image: ${info.filename}`, `Dimensions: ${info.width} x ${info.height} px`,
      `File size: ${info.size_readable}`, `Format: ${info.format}`);
  } else if (file) {
    lines.push(`Image: ${file.name}`);
  }
  if (rounds[0]) lines.push(`Model: ${rounds[0].model_id}`);
  lines.push('');
  [...rounds].reverse().forEach((r, i) => {
    lines.push(`${r.label}${r.label === 'Alternative' ? ` #${i}` : ''} (model time ${r.total_seconds}s)`);
    r.captions.forEach((c) => lines.push(`  [${STYLE_LABELS[c.style] || c.style}] ${c.text}`));
    if (r.social) {
      lines.push('', `  Social Media Caption Studio (${r.social.engine_label})`, socialToText(r.social, '    '));
    }
    lines.push('');
  });
  return lines.join('\n');
}

export function downloadText(filename, text) {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' }));
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try {
      ok = document.execCommand('copy');
    } catch {
      ok = false;
    }
    ta.remove();
    return ok;
  }
}
