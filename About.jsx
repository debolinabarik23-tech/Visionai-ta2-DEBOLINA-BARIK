const STACK = [
  ['Frontend', 'React, HTML, CSS, JavaScript (Vite)'],
  ['Backend', 'Python, Flask REST API'],
  ['Deep learning', 'PyTorch'],
  ['NLP / model hub', 'Hugging Face Transformers'],
  ['Model', 'BLIP image captioning (pretrained)'],
  ['Social captions', 'Template engine, or an optional LLM configured by environment variables'],
  ['Image processing', 'Pillow and OpenCV'],
  ['Datasets', 'MS COCO, Flickr8k, Flickr30k'],
  ['Evaluation', 'BLEU and METEOR (NLTK)'],
];

export default function About() {
  return (
    <div className="page">
      <header className="page-head">
        <h1>About Project</h1>
        <p>VisionCaption AI — an end-to-end image captioning system.</p>
      </header>
      <section className="card prose">
        <h2>Problem statement</h2>
        <p>Computers see images as grids of numbers. Image captioning bridges Computer Vision and Natural Language Processing by turning an image into a fluent sentence, which supports accessibility (alt text), image search and content organisation.</p>
        <h2>Objectives</h2>
        <ul>
          <li>Build a working web application that captions uploaded images with a real deep-learning model.</li>
          <li>Use a pretrained BLIP model for inference, and provide an optional fine-tuning pipeline.</li>
          <li>Support MS COCO, Flickr8k and Flickr30k for training and evaluation.</li>
          <li>Evaluate generated captions against human references with BLEU and METEOR.</li>
        </ul>
        <h2>Architecture</h2>
        <p>The React interface sends images to a Flask API. The API validates them, runs the BLIP vision encoder and language decoder in PyTorch, and streams its real processing stages back, and returns captions as JSON. A separate text layer then turns BLIP’s descriptions into Instagram, Facebook, LinkedIn and aesthetic captions with hashtags. History stores small thumbnails, captions and social captions; uploaded files are deleted after use.</p>
      </section>
      <section className="card">
        <h2>Technology stack</h2>
        <dl className="kv">{STACK.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
      </section>
    </div>
  );
}
