import * as api from './api.js';
import { describe, withoutClip, withoutSkeleton } from './glb.js';
import { exportPose, save } from './export.js';
import { createViewer } from './viewer.js';

const el = id => document.getElementById(id);
const FIRST = { Walk: 'An object walks forward.', Wave: 'A person waves hello with the right hand.' };
const FIRST_CRAWL = { Slither: 'An object slithers forward.', Rest: 'An object rests with its head up.' }; // for a snake or a worm, whose clips are computed
const IDEAS = { Idle: 'An object stands idle and breathes.', Run: 'An object runs.', Jump: 'An object jumps up.', Attack: 'An object attacks with a swing of its arm.', Dance: 'An object dances happily.', Bow: 'A person bends over and then straightens up.' };

// The character on screen. bytes is always a whole .glb as the service returned it; the export is just that.
// bare: the same without skeleton, if known. prompts: what each clip was asked with, by name. job: whose result bytes is, null for
// an opened file. gone: clips of that result that were removed here.
let model = null, before = null;
// The job that is waited for: { id, step, text, since, next: what the model will be, play, ... }
let pending = null;
let drawn = null; // what the picture was drawn from: { prompt, pose, seed }
let image = null, cutout = null, thumbs = [], tab = 'photo';
let running = null, offered = { rig: true, animations: true };
const asked = new Map(); // how often each prompt was used: asking again gives another motion

const viewer = createViewer(el('view'), part => { if (!scrubbing) el('time').value = part; });
let scrubbing = false, current = -1;

// ---- one thing at a time, with a clock

class Quiet extends Error {}
async function run(text, work, again = () => run(text, work)) {
  if (running) return;
  const stop = new AbortController();
  running = { stop, since: Date.now(), status: '', again };
  say(null);
  step(text);
  const timer = setInterval(tick, 250);
  el('progress').hidden = false;
  refresh();
  let after = null;
  try {
    await work(stop.signal);
  } catch (e) {
    if (stop.signal.aborted) {
      if (pending) after = () => say('The service still finishes that job, so the next one may have to wait for it.');
      pending = null;
      remember();
    } else {
      console.error(e);
      const retry = e instanceof Quiet ? null : pending ? resume : running.again; // a job that goes on is not started twice
      after = () => say(e.message, true, retry);
    }
  } finally {
    clearInterval(timer);
    running = null;
    el('progress').hidden = true;
    after?.();
    refresh();
  }
}
function tick() {
  const s = Math.max(0, (Date.now() - running.since) / 1000);
  el('elapsed').textContent = s.toFixed(0) + ' s';
  el('progress-note').textContent = { queued: 'Waiting for another job to finish.', waiting_for_gpu: 'Waiting for the graphics card, which is taken by other work.', unreachable: 'No connection to the service; still trying.' }[running.status]
    ?? (s > 25 ? 'Slower than usual; the graphics card may be busy or the service is still loading.' : '');
}
const step = text => { el('progress-text').textContent = text; tick(); };
function say(text, bad = false, again = null) {
  el('notice').hidden = !text;
  el('notice').classList.toggle('bad', bad);
  el('notice-text').textContent = text ?? '';
  el('retry').hidden = !again;
  el('retry').onclick = again;
}

// ---- the model

async function put(next, keep, play) {
  next.about = describe(next.bytes);
  await viewer.show(next.bytes, next.front || next.about.front, keep);
  model = next;
  document.body.classList.remove('empty');
  remember();
  choose(play ?? (next.about.clips.length ? 0 : -1));
}
const canStrip = m => !!m.bare || !m.about.joints || m.about.removable;
const bareOf = m => m.bare ??= !m.about.joints ? m.bytes : m.about.removable ? withoutSkeleton(m.bytes) : null;

// ---- what a reload or a sleeping phone must not lose: which job is waited for, and whose result is on screen. The service keeps both.

const KEY = 'flito';
const facts = ({ name, prompts, rigSeed, front, opened, crawls, job, gone }) => ({ name, prompts, rigSeed, front, opened, crawls, job, gone });
function remember() {
  try { sessionStorage.setItem(KEY, JSON.stringify({ shown: model?.job ? facts(model) : null, pending })); } catch { /* private mode: a reload starts afresh */ }
}
function remembered() {
  try { return JSON.parse(sessionStorage.getItem(KEY)) ?? {}; } catch { return {}; }
}
function expect(id, text, what) {
  pending = { id, text, since: Date.now(), ...what };
  remember();
}
async function arrival(signal) { // of the pending job's result
  const { id, text, since } = pending;
  running.since = Math.min(running.since, since);
  step(text);
  const status = s => { running.status = s; tick(); };
  try {
    const job = await api.finished(id, signal, status), bytes = await api.result(id, signal, () => status('unreachable'));
    return { job, bytes };
  } catch (e) {
    if (!signal.aborted && !e.unreachable && !(e instanceof TypeError)) { pending = null; remember(); } // nothing more to wait for
    throw e;
  } finally { running.status = ''; }
}
function resume() {
  const saved = remembered();
  if (!saved.shown && !saved.pending) return;
  run(saved.pending?.text ?? 'Bringing the character back', async signal => {
    let missing = false;
    if (!model && saved.shown) try {
      let bytes = await api.result(saved.shown.job, signal, () => { running.status = 'unreachable'; tick(); });
      for (const name of saved.shown.gone) bytes = withoutClip(bytes, describe(bytes).clips.indexOf(name));
      pending = saved.pending;
      await put({ ...saved.shown, bytes }, false);
      for (const p of Object.values(model.prompts)) asked.set(p, (asked.get(p) ?? 0) + 1);
    } catch (e) {
      if (!e.lost) throw e;
      missing = true;
    }
    running.status = '';
    running.again = null; // what the job was started with is gone
    pending = saved.pending;
    remember();
    if (pending) await STEPS[pending.step](signal);
    else if (missing) say('The last character is no longer on the service.');
  }, resume);
}

function choose(index) {
  current = index;
  viewer.play(index);
  setPlaying(true);
  refresh();
}
const seed = () => Math.min(4294967295, Math.max(0, Math.trunc(+el('seed').value) || 0));
const CRAWLS = { limbless: true, facing: 'left' }; // as it is drawn
const settings = m => ({ rig_seed: m.rigSeed, ...(m.front && { front: m.front }), ...(m.crawls && CRAWLS) });

// Adds a skeleton and these motions. Afterwards the clip called play is shown, null for the rest pose.
async function bring(text, base, next, prompts, play, signal, more) {
  const moving = offered.animations && Object.keys(prompts).length > 0, bare = bareOf(base);
  const id = moving ? await api.animate(bare, { ...settings(next), animations: prompts }, signal) : await api.rig(bare, settings(next), signal);
  expect(id, text, { step: 'moved', next: { ...facts(next), prompts: moving ? prompts : {}, job: id, gone: [] }, play, rigging: true, ...more });
  await STEPS.moved(signal);
}
const firstMotions = signal => {
  const text = 'Adding a skeleton and the first motions';
  step(text);
  return bring(text, model, model, model.crawls ? FIRST_CRAWL : FIRST, model.crawls ? 'Slither' : 'Walk', signal, { first: true });
};

// What to do when a job is done. After a reload there is nothing but `pending`, and the model if its job is still known.
const STEPS = {
  async shape(signal) {
    const { next, matting, still } = pending, { job, bytes } = await arrival(signal);
    if (image && job.cutout_url) await api.cutout(next.job, signal).then(b => setCutout(b, matting), () => {}); // only a preview
    signal.throwIfAborted();
    before = pending = null;
    asked.clear();
    await put({ ...next, bytes, bare: bytes }, false);
    if (!offered.rig || still) return; // walking would bend a vehicle; a motion can still be asked for
    running.again = () => run('Adding a skeleton and the first motions', firstMotions);
    await firstMotions(signal);
  },
  async moved(signal) {
    const base = model, p = pending;
    let bytes;
    try { ({ bytes } = await arrival(signal)); } catch (e) {
      if (!p.rigging || !base || !/cannot be animated/.test(e.reason)) throw e;
      await bring(p.text, base, p.next, {}, null, signal, { another: p.another }); // then only the skeleton
      say('This skeleton cannot be animated: ' + e.reason + '. Another skeleton may do better.');
      return;
    }
    pending = null;
    const { clips } = describe(bytes), at = p.play === null ? -1 : clips.indexOf(p.play);
    await put({ ...p.next, bytes, bare: base?.bare }, !!base, at < 0 && p.play !== null && clips.length ? 0 : at);
    before = p.another && base ? { ...base, undo: 'Back to the last skeleton' } : null;
    if (p.prompt) { asked.set(p.prompt, p.times + 1); el('prompt').value = ''; }
    if (p.first) {
      for (const prompt of Object.values(model.prompts)) asked.set(prompt, 1);
      if (matchMedia('(max-width: 760px)').matches) el('motion').scrollIntoView({ behavior: 'smooth' }); // else it is below the fold
    }
    if (p.lost?.length) say('The motions that came with the file fitted the old skeleton only and are gone: ' + p.lost.join(', ') + '.');
  },
};

function make() {
  const picked = image, matting = el('matting').value, chosen = seed(), text = 'Making the shape and its colours', still = drawn?.pose === 'vehicle', crawls = drawn?.pose === 'limbless';
  run(text, async signal => {
    const id = await api.generate(picked.blob, { seed: chosen, ...(matting && { matting }), ...(crawls && CRAWLS) }, signal);
    expect(id, text, { step: 'shape', matting, still, next: { name: picked.name, prompts: {}, rigSeed: chosen, front: '', opened: false, crawls, job: id, gone: [] } });
    await STEPS.shape(signal);
  });
}

function open(file) {
  run('Opening ' + file.name, async () => {
    let next;
    try {
      const bytes = await file.arrayBuffer();
      next = { name: file.name.replace(/\.glb$/i, ''), bytes, prompts: {}, rigSeed: seed(), front: '', opened: true, job: null, gone: [] };
      await put(next, false);
    } catch (e) { throw new Quiet('This model cannot be opened. ' + e.message); }
    before = null;
    asked.clear();
  });
}

function nameFor(prompt, taken) {
  let name = prompt.trim().replace(/^(an?|the)\s+(object|character|person|figure|man|woman|creature|animal)\s+/i, '').replace(/[.!\s]+$/, '') || prompt.trim();
  name = name[0].toUpperCase() + name.slice(1);
  if (name.length > 40) name = name.slice(0, 40).replace(/\s+\S*$/, '');
  while (new TextEncoder().encode(name).length > 58) name = [...name].slice(0, -1).join(''); // the service allows 64 bytes
  let r = name;
  for (let n = 2; taken.includes(r); n++) r = name + ' ' + n;
  return r;
}
function addMotion(prompt) {
  const m = model, name = nameFor(prompt, m.about.clips), times = asked.get(prompt) ?? 0;
  const text = m.about.joints ? 'Animating' : 'Adding a skeleton and animating';
  run(text, async signal => {
    const id = await api.animate(m.bytes, { ...settings(m), seed: 42 + times, animations: { [name]: prompt } }, signal);
    expect(id, text, { step: 'moved', next: { ...facts(m), prompts: { ...m.prompts, [name]: prompt }, job: id, gone: [] }, play: name, prompt, times });
    await STEPS.moved(signal);
  });
}
function removeClip(index) {
  const old = model, name = old.about.clips[index], prompts = { ...old.prompts };
  delete prompts[name];
  run('Removing the motion', async () => {
    const at = current;
    await put({ ...old, bytes: withoutClip(old.bytes, index), prompts, gone: [...old.gone, name] }, true, at === index ? -1 : at > index ? at - 1 : at);
    before = { ...old, undo: 'Put “' + name + '” back' };
  });
}
function rerig() {
  const old = model, fresh = !old.about.joints, text = fresh ? 'Adding a skeleton' : 'Making another skeleton';
  const next = { ...old, rigSeed: fresh ? old.rigSeed : (old.rigSeed + 1) % 4294967296 };
  // The old motions belong to the old bones, so they are made again
  run(text, signal => bring(text, old, next, old.prompts, old.about.clips[current] ?? null, signal, fresh ? {} : { another: true, lost: old.about.clips.filter(c => !(c in old.prompts)) }));
}
function undo() {
  const back = before;
  run('Going back', async () => { await put(back, true); before = null; });
}

// ---- the picture

function draw(wish) {
  const name = wish.prompt.slice(0, 40).replace(/[^\p{L}\p{N} _-]+/gu, '').trim() || 'character';
  run('Drawing the picture', async signal => {
    const blob = await api.draw(wish, signal);
    signal.throwIfAborted();
    await takeImage(new File([blob], name + '.png', { type: 'image/png' }));
    drawn = wish;
  });
}

async function takeImage(file) {
  let blob = file, bitmap;
  try { bitmap = await createImageBitmap(file); } catch { say('This browser cannot read that picture. Save it as PNG or JPEG.', true); return; }
  // The service reads PNG and JPEG but not a photo's rotation, so everything except a reasonable PNG is redrawn
  const longest = Math.max(bitmap.width, bitmap.height), canvas = document.createElement('canvas');
  const redraw = file.type !== 'image/png' || longest > 4096, scale = redraw ? Math.min(1, 2048 / longest) : Math.min(1, 256 / longest);
  canvas.width = Math.max(1, Math.round(bitmap.width * scale));
  canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  const pen = canvas.getContext('2d', { willReadFrequently: true });
  pen.imageSmoothingQuality = 'high';
  pen.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  if (redraw) blob = await new Promise(done => canvas.toBlob(done, file.type === 'image/jpeg' ? 'image/jpeg' : 'image/png', 0.95));
  const pixels = pen.getImageData(0, 0, canvas.width, canvas.height).data;
  let clear = false;
  for (let i = 3; i < pixels.length && !clear; i += 4) clear = pixels[i] < 255;
  drawn = null;
  image = { blob, name: (file.name || 'character').replace(/\.[^.]+$/, '') || 'character', clear };
  say(null);
  tab = 'photo';
  setCutout(null);
}
function setCutout(blob, matting) {
  cutout = blob && { blob, matting };
  thumbs.forEach(URL.revokeObjectURL);
  thumbs = [URL.createObjectURL(image.blob), blob ? URL.createObjectURL(blob) : ''];
  refresh();
  if (blob) trimmed(blob).then(small => {
    if (cutout?.blob !== blob) return;
    URL.revokeObjectURL(thumbs[1]);
    thumbs[1] = URL.createObjectURL(small);
    refresh();
  }, console.error);
}
async function trimmed(blob) { // only what is left of the picture, as the shape is made from that
  const bitmap = await createImageBitmap(blob), scale = Math.min(1, 1024 / Math.max(bitmap.width, bitmap.height)), canvas = document.createElement('canvas');
  const w = canvas.width = Math.max(1, Math.round(bitmap.width * scale)), h = canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  const pen = canvas.getContext('2d', { willReadFrequently: true });
  pen.drawImage(bitmap, 0, 0, w, h);
  bitmap.close();
  const { data } = pen.getImageData(0, 0, w, h);
  let [x0, y0, x1, y1] = [w, h, -1, -1];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (data[(y * w + x) * 4 + 3] > 24) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = y; }
  if (x1 < 0) return blob;
  const edge = Math.round(Math.max(x1 - x0, y1 - y0) * 0.04) + 1, kept = pen.getImageData(x0 - edge, y0 - edge, x1 - x0 + 1 + 2 * edge, y1 - y0 + 1 + 2 * edge);
  canvas.width = kept.width; canvas.height = kept.height;
  pen.putImageData(kept, 0, 0);
  return new Promise((done, failed) => canvas.toBlob(b => b ? done(b) : failed(new Error('no picture')), 'image/png'));
}
function showCutout() {
  const matting = el('matting').value;
  tab = 'cut';
  if (cutout || (image.clear && !matting)) return refresh(); // it has no background already
  run('Removing the background', async signal => {
    try { setCutout(await api.matte(image.blob, matting ? { matting } : {}, signal), matting); }
    catch (e) { tab = 'photo'; throw e; }
  });
}

// ---- the page

function refresh() {
  const busy = !!running, about = model?.about;
  document.body.classList.toggle('busy', busy);
  el('pick').hidden = !!image;
  el('picture').hidden = el('make').hidden = !image;
  el('draw-form').hidden = !offered.draw;
  el('redraw').hidden = !drawn;
  if (image) {
    const src = tab === 'cut' && cutout ? thumbs[1] : thumbs[0];
    if (el('thumb-img').src !== src) el('thumb-img').src = src;
    el('tab-photo').setAttribute('aria-pressed', tab === 'photo');
    el('tab-cut').setAttribute('aria-pressed', tab === 'cut');
  }
  for (const id of ['motion', 'rig', 'export', 'overlays']) el(id).hidden = !model;
  el('player').hidden = !model || current < 0;
  for (const b of document.querySelectorAll('#pick, #pick-other, #draw, #redraw, #make, #open-model, #add, #rerig, #undo, #tab-cut, #matting, #front, #save-glb, #static button, #clips .remove')) b.disabled = busy;
  if (!model) return;
  if (!offered.animations) el('motion-form').hidden = el('ideas').hidden = true;
  const list = el('clips');
  list.replaceChildren(...(about.clips.length ? [-1, ...about.clips.keys()] : []).map(i => {
    const li = document.createElement('li'), name = i < 0 ? 'Rest pose' : about.clips[i], b = document.createElement('button');
    b.type = 'button'; b.className = 'clip'; b.textContent = name;
    b.setAttribute('aria-pressed', i === current);
    if (model.prompts[name]) b.title = model.prompts[name];
    b.onclick = () => choose(i);
    li.append(b);
    if (i >= 0) {
      const x = document.createElement('button');
      x.type = 'button'; x.className = 'remove'; x.textContent = '✕'; x.disabled = busy;
      x.setAttribute('aria-label', 'Remove ' + name);
      x.onclick = () => removeClip(i);
      li.append(x);
    }
    return li;
  }));
  const bones = about.joints ? about.joints + ' bones' : '';
  el('rig-info').textContent = !about.joints ? 'None yet. A motion adds one too.' : canStrip(model) ? bones + '. If a part moves with the wrong bone, such as hair with an arm, try another.' : bones + ', as it came with the file.';
  el('rerig').textContent = about.joints ? 'Try another skeleton' : 'Add a skeleton';
  el('rerig').hidden = !canStrip(model) || !offered.rig;
  el('undo').hidden = !before;
  el('undo').textContent = before?.undo ?? '';
  el('front-label').hidden = !model.opened;
  el('front').value = model.front;
  const n = about.clips.length;
  el('glb-info').textContent = (about.joints ? 'Skeleton' + (n ? ' and ' + n + (n > 1 ? ' motions' : ' motion') : ', no motions') : 'No skeleton yet') + ', ' + (model.bytes.byteLength / 1e6).toFixed(1) + ' MB';
  el('show-bones').hidden = !about.joints;
}
let isPlaying = true;
function setPlaying(on) {
  isPlaying = on;
  viewer.setPlaying(on);
  el('play').classList.toggle('paused', !on);
  el('play').setAttribute('aria-label', on ? 'Pause' : 'Play');
}

function take(files) {
  const file = [...files].find(f => f.type.startsWith('image/') || /\.glb$/i.test(f.name));
  if (!file) { if (files.length) say('Only pictures and .glb models can be opened here.', true); return; }
  if (running) return; // the buttons are off as well
  if (/\.glb$/i.test(file.name)) open(file); else takeImage(file);
}
const chosen = input => { take(input.files); input.value = ''; };
el('pick').onclick = el('pick-other').onclick = () => el('image-file').click();
el('open-model').onclick = () => el('model-file').click();
el('image-file').onchange = e => chosen(e.target);
el('model-file').onchange = e => chosen(e.target);
addEventListener('paste', e => { if (e.clipboardData?.files.length) { e.preventDefault(); take(e.clipboardData.files); } });
let inside = 0;
const carriesFiles = e => e.dataTransfer?.types.includes('Files');
addEventListener('dragenter', e => { if (carriesFiles(e)) { inside++; el('drop-veil').hidden = false; } });
addEventListener('dragleave', e => { if (carriesFiles(e) && --inside <= 0) { inside = 0; el('drop-veil').hidden = true; } });
addEventListener('dragover', e => { if (carriesFiles(e)) e.preventDefault(); });
addEventListener('drop', e => { inside = 0; el('drop-veil').hidden = true; if (carriesFiles(e)) { e.preventDefault(); take(e.dataTransfer.files); } });

el('draw-form').onsubmit = e => {
  e.preventDefault();
  const prompt = el('wish').value.trim();
  if (prompt && !running) draw({ prompt, pose: el('pose').value, seed: seed() }); else el('wish').focus();
};
el('redraw').onclick = () => draw({ ...drawn, seed: (drawn.seed + 1) % 4294967296 });
el('make').onclick = make;
el('tab-photo').onclick = () => { tab = 'photo'; refresh(); };
el('tab-cut').onclick = showCutout;
el('matting').onchange = () => { if (image) { tab = 'photo'; setCutout(null); } };
el('dice').onclick = () => { el('seed').value = Math.floor(Math.random() * 1e6); };
el('cancel').onclick = () => running?.stop.abort();
el('dismiss').onclick = () => say(null);

el('motion-form').onsubmit = e => {
  e.preventDefault();
  const prompt = el('prompt').value.trim();
  if (prompt && model && !running) addMotion(prompt); else el('prompt').focus();
};
for (const [name, prompt] of Object.entries(IDEAS)) {
  const b = document.createElement('button');
  b.type = 'button'; b.textContent = name; b.title = prompt;
  b.onclick = () => { el('prompt').value = prompt; };
  el('ideas').append(b);
}
el('rerig').onclick = rerig;
el('undo').onclick = undo;
el('front').onchange = e => { model.front = e.target.value; remember(); viewer.setFront(model.front || model.about.front); };

el('play').onclick = () => setPlaying(!isPlaying);
el('speed').onchange = e => viewer.setSpeed(+e.target.value);
el('time').onpointerdown = () => { scrubbing = true; setPlaying(false); };
el('time').onchange = el('time').onpointerup = el('time').onpointercancel = () => { scrubbing = false; };
el('time').oninput = e => { setPlaying(false); viewer.seek(+e.target.value); };
for (const [id, set] of [['show-bones', viewer.showBones], ['show-wires', viewer.showWires]]) el(id).onclick = () => {
  const on = el(id).getAttribute('aria-pressed') !== 'true';
  el(id).setAttribute('aria-pressed', on);
  set(on);
};
el('reset-view').onclick = () => viewer.resetView();

el('save-glb').onclick = () => save(new Blob([model.bytes], { type: 'model/gltf-binary' }), model.name + '.glb');
for (const b of document.querySelectorAll('#static button')) b.onclick = () => run('Writing ' + b.textContent, async () => {
  try { save(await exportPose(viewer.pose(), b.dataset.format), model.name + '-pose.' + b.dataset.format); }
  catch (e) { throw new Quiet('This model cannot be written as ' + b.textContent + '. ' + e.message); }
});

api.health().then(h => {
  offered = h.runtime;
  const names = { ben3: 'BEN3 (cleaner edges)', rmbg: 'RMBG-2.0 (keeps loose hair)', drawing: 'Drawing on paper (keeps the white inside)' };
  for (const m of h.runtime.matting ?? []) el('matting').add(new Option(names[m] ?? m, m));
  refresh();
}, e => { if (!running) say(e.message, true, () => location.reload()); });
refresh();
resume();
