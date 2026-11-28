// Shared option lists and the real pipeline stages used by the UI.
export const TONES = [
  { id: 'aesthetic', label: 'Aesthetic' },
  { id: 'funny', label: 'Funny' },
  { id: 'professional', label: 'Professional' },
  { id: 'emotional', label: 'Emotional' },
  { id: 'casual', label: 'Casual' },
  { id: 'inspirational', label: 'Inspirational' },
  { id: 'minimalist', label: 'Minimalist' },
];

export const LENGTHS = [
  { id: 'short', label: 'Short' },
  { id: 'medium', label: 'Medium' },
  { id: 'long', label: 'Long' },
];

export const PLATFORMS = [
  { id: 'instagram', label: 'Instagram', icon: 'camera', note: 'Hook, emojis and hashtags' },
  { id: 'facebook', label: 'Facebook', icon: 'users', note: 'Friendly and a little descriptive' },
  { id: 'linkedin', label: 'LinkedIn', icon: 'briefcase', note: 'Professional, no emojis' },
  { id: 'aesthetic', label: 'Aesthetic', icon: 'feather', note: 'One short, expressive line' },
];

// Each stage is switched on by a real event streamed from the backend (see /api/caption/stream).
export const STAGES = [
  { id: 'preprocess', label: 'Image preprocessing', detail: 'Fix orientation, resize and normalise the pixels' },
  { id: 'encode', label: 'Visual feature extraction', detail: 'The vision transformer turns the image into patch features' },
  { id: 'understand', label: 'Object and scene understanding', detail: 'The language decoder reads those features and writes the short caption' },
  { id: 'generate', label: 'Caption generation', detail: 'Descriptive and detailed captions are decoded' },
  { id: 'finalize', label: 'Final results preparation', detail: 'Social captions are written and the result is saved' },
];

export const DEFAULT_SOCIAL_OPTIONS = { tone: 'aesthetic', length: 'medium', emoji: true };
