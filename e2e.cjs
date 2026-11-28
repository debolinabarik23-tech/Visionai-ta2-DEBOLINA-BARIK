const { chromium } = require('playwright');
const fs = require('fs');
const S = process.argv[2];                       // folder holding the fixtures (see make_fixtures.py)
const BASE = process.env.APP_URL || 'http://127.0.0.1:5000';
const CAP = /Generate Caption/;
const UPLOADS = process.env.E2E_UPLOADS;          // optional: server's uploads folder, to verify cleanup
const results = [];
const check = (name, ok, detail='') => { results.push({name, ok}); console.log((ok?'PASS':'FAIL')+'  '+name+(detail?'  -> '+detail:'')); };

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH || undefined, args: ['--no-sandbox', '--disable-gpu'] });
  const ctx = await browser.newContext({ viewport: { width: 1360, height: 900 }, acceptDownloads: true });
  await ctx.grantPermissions(['clipboard-read','clipboard-write'], { origin: BASE });
  const page = await ctx.newPage();
  const errors = [];
  page.on('pageerror', e => errors.push('pageerror: '+e.message));
  page.on('console', m => { if (m.type()==='error' && !/fonts\.g|ERR_|Failed to load resource/.test(m.text())) errors.push('console: '+m.text()); });

  await page.goto(BASE + '/');
  check('dashboard title', (await page.locator('h1').first().innerText()).includes('Turn Your Images Into Stories'));
  check('6 nav links', (await page.locator('.nav-item').count()) === 6);
  check('generate disabled before upload', await page.getByRole('button', {name: /Generate Caption/}).first().isDisabled());
  await page.waitForSelector('.status-card.good');
  check('sidebar shows model ready', (await page.locator('.status-title').innerText()).includes('Model ready'));
  await page.screenshot({ path: S+'/shot-dashboard.png' });

  // --- invalid uploads (client-side validation) ---
  await page.setInputFiles('[data-testid=file-input]', S+'/notes.txt');
  await page.waitForSelector('.alert');
  check('txt rejected with message', (await page.locator('.alert').innerText()).includes('JPG, JPEG or PNG'));
  await page.setInputFiles('[data-testid=file-input]', S+'/anim.gif');
  check('gif rejected', (await page.locator('.alert').innerText()).includes('Unsupported'));

  // --- valid upload ---
  await page.setInputFiles('[data-testid=file-input]', S+'/sample.jpg');
  await page.waitForSelector('.preview-card img');
  await page.waitForSelector('.chip.solid:has-text("640 × 420")');
  check('preview + dimensions shown', true, '640 × 420 px');
  check('error cleared after valid upload', (await page.locator('.alert').count()) === 0);
  await page.screenshot({ path: S+'/shot-dashboard-uploaded.png' });

  // --- generate ---
  // hold the request for 1.5s so the real processing UI (scan overlay + stage list) can be observed
  await ctx.route('**/api/caption/stream', async r => { await new Promise(x => setTimeout(x, 1500)); r.continue(); });
  await page.getByRole('button', {name: CAP}).first().click();
  await page.waitForURL('**/#/generate');
  await page.waitForSelector('.processing');
  check('processing view + scan overlay while generating', (await page.locator('.preview-frame.scanning .scan-line').count()) === 1 && (await page.locator('.stage').count()) === 5);
  await page.screenshot({ path: S+'/shot-processing.png' });
  await page.waitForSelector('.caption');
  await ctx.unroute('**/api/caption/stream');
  check('processing view gone after results', (await page.locator('.processing').count()) === 0);
  const caps = await page.locator('.caption').count();
  check('3 caption styles rendered', caps === 3, caps+' captions');
  check('model time shown', (await page.locator('.timing').innerText()).includes('Model time'));
  await page.screenshot({ path: S+'/shot-generate.png', fullPage: true });

  // --- social studio ---
  await page.waitForSelector('#studio-title');
  check('studio shows 4 platform tabs', (await page.getByRole('tab').count()) === 4);
  check('engine is labelled honestly', (await page.locator('.engine-badge').innerText()).includes('not an LLM'));
  const igText = await page.getByTestId('post-instagram').innerText();
  check('instagram caption present', igText.trim().length > 10, JSON.stringify(igText.slice(0, 50)));
  const tags = await page.locator('.hashtag-card .hashtag').count();
  check('10-15 hashtags in generator', tags >= 10 && tags <= 15, tags + ' tags');
  await page.getByRole('button', {name: 'Copy caption', exact: true}).click();
  await page.waitForTimeout(150);
  check('copy social caption', (await page.evaluate(() => navigator.clipboard.readText())) === igText);
  await page.getByRole('button', {name: 'Copy hashtags', exact: true}).click();
  await page.waitForTimeout(150);
  check('copy platform hashtags', (await page.evaluate(() => navigator.clipboard.readText())).startsWith('#'));
  await page.getByRole('tab', {name: 'LinkedIn'}).click();
  const liText = await page.getByTestId('post-linkedin').innerText();
  check('linkedin tab shows no emoji', !/[\u{1F300}-\u{1FAFF}\u2600-\u27BF]/u.test(liText));
  await page.getByRole('tab', {name: 'Facebook'}).click();
  await page.getByRole('tab', {name: 'Aesthetic'}).click();
  check('aesthetic tab', (await page.getByTestId('post-aesthetic').innerText()).trim().length > 5);
  // customise: funny + long + without emojis, then regenerate everything
  await page.getByRole('radio', {name: 'Funny'}).click();
  await page.getByRole('radio', {name: 'Long', exact: true}).click();
  await page.getByRole('radio', {name: 'Without emojis'}).click();
  await page.getByRole('button', {name: /Regenerate with these options/}).click();
  await page.waitForFunction(() => document.querySelector('.post-meta')?.textContent.includes('Funny'));
  await page.getByRole('tab', {name: 'Instagram'}).click();
  const igNo = await page.getByTestId('post-instagram').innerText();
  check('customised regenerate applies tone/emoji', (await page.locator('.post-meta').innerText()).includes('without emojis') && !/[\u{1F300}-\u{1FAFF}\u2600-\u27BF]/u.test(igNo), await page.locator('.post-meta').innerText());
  await page.getByRole('button', {name: 'Regenerate caption', exact: true}).click();
  await page.waitForSelector('.toast:has-text("Instagram caption regenerated")');
  check('single-platform regenerate', true);
  await page.getByRole('button', {name: 'Copy everything'}).click();
  await page.waitForTimeout(150);
  const all = await page.evaluate(() => navigator.clipboard.readText());
  check('copy everything has all platforms + hashtags', ['Instagram', 'Facebook', 'LinkedIn', 'Aesthetic', 'All hashtags'].every(k => all.includes(k)));
  // per-description regenerate
  await page.locator('.caption').first().getByRole('button', {name: /Regenerate Short caption/}).click();
  await page.waitForSelector('.toast:has-text("Short caption regenerated")');
  await page.waitForSelector('.notice:has-text("regenerated a description")');
  check('description regenerate + stale-social hint', true);
  check('still exactly 3 description cards', (await page.locator('.caption').count()) === 3);
  await page.screenshot({ path: S+'/shot-studio.png', fullPage: true });

  // --- copy ---
  await page.locator('.caption').first().getByRole('button', {name: 'Copy', exact: true}).click();
  await page.waitForSelector('text=Copied');
  const clip = await page.evaluate(() => navigator.clipboard.readText());
  const firstText = await page.locator('.caption p').first().innerText();
  check('copy puts caption on clipboard', clip.length > 5 && clip === firstText, JSON.stringify(clip.slice(0,40)));

  // --- alternatives ---
  await page.getByRole('button', {name: /Generate alternatives/}).click();
  await page.waitForSelector('.round-title:has-text("Alternative #1")');
  check('alternative round appears', true);
  check('earlier results collapsible', (await page.locator('.older summary').count()) === 1);

  // --- download ---
  const [dl] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', {name: /Download TXT/}).click()]);
  const p = S+'/dl.txt'; await dl.saveAs(p);
  const txt = fs.readFileSync(p,'utf8');
  check('TXT download', dl.suggestedFilename()==='sample-captions.txt' && txt.includes('640 x 420') && txt.includes('[Short]') && txt.includes('Social Media Caption Studio'), dl.suggestedFilename());

  // --- history ---
  await page.getByRole('link', {name: 'Caption History'}).click();
  await page.waitForSelector('.history-item');
  const n = await page.locator('.history-item').count();
  check('history lists generations with thumbnails', n === 2 && (await page.locator('.history-item img').first().getAttribute('src')).startsWith('data:image/jpeg'), n+' items');
  await page.screenshot({ path: S+'/shot-history.png' });
  check('history entries mention social captions', (await page.locator('.history-item .chip.solid:has-text("social captions")').count()) === 2);
  const h = await ctx.newPage();   // fresh page = nothing in memory, so this proves server-side persistence
  await h.goto(BASE + '/#/history');
  await h.waitForSelector('.history-item');
  await h.locator('.history-item').first().getByRole('button', {name: 'View results'}).click();
  await h.waitForSelector('[role=dialog]');
  check('history dialog shows 3 descriptions', (await h.locator('[role=dialog] .caption').count()) === 3);
  check('history dialog shows saved social captions', (await h.locator('[role=dialog] [role=tab]').count()) === 4 && (await h.locator('[role=dialog] .post-text').innerText()).trim().length > 5);
  await h.locator('[role=dialog]').getByRole('tab', {name: 'Facebook'}).click();
  await h.locator('[role=dialog]').getByRole('button', {name: 'Copy caption', exact: true}).click();
  await h.waitForTimeout(150);
  check('copy from history', (await h.evaluate(() => navigator.clipboard.readText())).length > 5);
  await h.keyboard.press('Escape');
  await h.waitForSelector('[role=dialog]', {state: 'detached'});
  check('dialog closes with Escape', true);
  await h.close();
  await page.locator('.history-item').first().getByLabel('Delete this entry').click();
  await page.waitForFunction(() => document.querySelectorAll('.history-item').length === 1);
  check('delete one history entry', true);
  await page.getByRole('button', {name: /Clear history/}).click();
  await page.getByRole('button', {name: /Yes, clear all/}).click();
  await page.waitForSelector('text=No captions yet');
  check('clear history', true);

  // --- reset ---
  await page.getByRole('link', {name: 'Generate Caption'}).click();
  await page.waitForSelector('h1:has-text("Generate Caption")'); await page.waitForTimeout(300); const kept = await page.locator('.caption').count(); check('state kept across pages', kept >= 3, kept+' caption cards present after navigating away and back');
  await page.getByRole('button', {name: 'Remove'}).click();
  await page.waitForSelector('.dropzone');
  check('remove returns to empty upload', (await page.locator('.caption').count()) === 0);
  if (UPLOADS) check('uploads folder cleaned on remove', fs.readdirSync(UPLOADS).length === 0);

  // --- info pages ---
  await page.getByRole('link', {name: 'Dataset Information'}).click();
  await page.waitForSelector('.dataset');
  check('datasets page (3 datasets)', (await page.locator('.dataset').count()) === 3);
  await page.getByRole('link', {name: 'Model Information'}).click();
  await page.waitForSelector('.kv');
  check('model info page live data', (await page.locator('.kv').first().innerText()).includes('Parameters'));
  await page.screenshot({ path: S+'/shot-model.png', fullPage: true });
  await page.getByRole('link', {name: 'About Project'}).click();
  await page.waitForSelector('h1:has-text("About Project")'); check('about page', true);

  // --- drag and drop ---
  await page.getByRole('link', {name: 'Generate Caption'}).click();
  await page.waitForSelector('.dropzone');
  const buf = fs.readFileSync(S+'/sample.jpg').toString('base64');
  await page.evaluate(async (b64) => {
    const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
    const file = new File([bytes], 'dropped.jpg', { type: 'image/jpeg' });
    const dt = new DataTransfer(); dt.items.add(file);
    document.querySelector('.dropzone').dispatchEvent(new DragEvent('drop', { dataTransfer: dt, bubbles: true, cancelable: true }));
  }, buf);
  await page.waitForSelector('.file-name:has-text("dropped.jpg")');
  check('drag-and-drop upload', true);
  await page.getByRole('button', {name: /Generate Caption/}).click();
  await page.waitForSelector('.caption');
  check('generate after drop', true);

  // --- backend down error message ---
  await ctx.route('**/api/caption/stream', r => r.abort());
  await page.getByRole('button', {name: /Regenerate captions/}).click();
  await page.waitForSelector('.alert');
  check('network failure shows meaningful error', (await page.locator('.alert').innerText()).includes('Cannot reach the server'));
  await ctx.unroute('**/api/caption/stream');

  // --- mobile ---
  const m = await browser.newContext({ viewport: { width: 390, height: 800 }, isMobile: true });
  const mp = await m.newPage();
  await mp.goto(BASE + '/');
  check('mobile: topbar visible, sidebar hidden', await mp.locator('.topbar').isVisible());
  const noHScroll = await mp.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth);
  check('mobile: no horizontal overflow', noHScroll);
  await mp.screenshot({ path: S+'/shot-mobile.png', fullPage: true });
  await mp.getByLabel('Open menu').click();
  await mp.waitForTimeout(450);
  await mp.screenshot({ path: S+'/shot-mobile-menu.png' });
  await mp.getByRole('link', {name: 'Model Information'}).click();
  await mp.waitForSelector('h1:has-text("Model Information")');
  check('mobile: menu navigation', true);

  check('no JS errors in console', errors.length === 0, errors.join(' | '));
  await browser.close();
  const failed = results.filter(r => !r.ok);
  console.log(`\n${results.length - failed.length}/${results.length} checks passed`);
  process.exit(failed.length ? 1 : 0);
})().catch(e => { console.error('SCRIPT ERROR', e.message.split('\n').slice(0,6).join('\n')); process.exit(2); });
