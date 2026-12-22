import * as api from './api.js';
import { describe, withoutClip, withoutSkeleton } from './glb.js';
import { exportPose, save } from './export.js';
import { createViewer } from './viewer.js';

const el = id => document.getElementById(id);
const FIRST = { Walk: 'An object walks forward.', Wave: 'An object waves its right hand.' };
const IDEAS = { Idle: 'An object stands idle and breathes.', Run: 'An object runs.', Jump: 'An object jumps up.', Attack: 'An object attacks with a swing of its arm.', Dance: 'An object dances happily.', Bow: 'An object bows down.' };

// The character on screen. bytes is always a whole .glb as the service returned it; the export is just that.
// bare: the same without skeleton, null if there is no way back to it. prompts: what each clip was asked with, by name.
let model = null, before = null;
let image = null, cutout = null, thumbs = [], tab = 'photo';
let running = null, offered = { rig: true, animations: true };
const asked = new Map(); // how often each prompt was used: asking again gives another motion

const viewer = createViewer(el('view'), part => { if (!scrubbing) el('time').value = part; });
let scrubbing = false, current = -1;

// ---- one thing at a time, with a clock

class Quiet extends Error {}
async function run(text, work) {
  if (running) return;
  const stop = new AbortController(), t0 = performance.now();
  running = { stop, text };
  say(null);
  step(text);
  const tick = () => {
    const s = (performance.now() - t0) / 1000;
    el('elapsed').textContent = s.toFixed(0) + ' s';
    el('progress-note').textContent = s > 25 ? 'Slower than usual; the graphics card may be busy or the service is still loading.' : '';
  };
  tick();
  const timer = setInterval(tick, 250);
  el('progress').hidden = false;
  refresh();
  try {
    await work(stop.signal);
  } catch (e) {
    if (e.name !== 'AbortError') {
      console.error(e);
      say(e.message, true, e instanceof Quiet ? null : () => run(text, work));
    }
  } finally {
    clearInterval(timer);
    running = null;
    el('progress').hidden = true;
    refresh();
  }
}
const step = text => { el('progress-text').textContent = text; };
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
  choose(play ?? (next.about.clips.length ? 0 : -1));
}
function choose(index) {
  current = index;
  viewer.play(index);
  setPlaying(true);
  refresh();
}
const seed = () => Math.min(4294967295, Math.max(0, Math.trunc(+el('seed').value) || 0));
const settings = m => ({ rig_seed: m.rigSeed, ...(m.front && { front: m.front }) });

// Adds a skeleton and these motions; if the skeleton cannot be animated, only the skeleton.
async function bring(m, bare, prompts, signal) {
  if (!offered.rig) return { ...m, bytes: bare, bare, prompts: {} };
  if (offered.animations && Object.keys(prompts).length) try {
    return { ...m, bytes: await api.animate(bare, { ...settings(m), animations: prompts }, signal), bare, prompts };
  } catch (e) {
    if (!/cannot be animated/.test(e.reason)) throw e;
    const bytes = await api.rig(bare, settings(m), signal);
    say('This skeleton cannot be animated: ' + e.reason + '. Another skeleton may do better.');
    return { ...m, bytes, bare, prompts: {} };
  }
  return { ...m, bytes: await api.rig(bare, settings(m), signal), bare, prompts: {} };
}

function make() {
  const picked = image, matting = el('matting').value, chosen = seed();
  run('Making the shape and its colours', async signal => {
    const made = await api.generate(picked.blob, { seed: chosen, ...(matting && { matting }) }, signal);
    if (made.cutout) setCutout(made.cutout, matting);
    const m = { name: picked.name, bytes: made.model, bare: made.model, prompts: {}, rigSeed: chosen, front: '', opened: false };
    before = null;
    asked.clear();
    await put(m, false);
    step('Adding a skeleton and the first motions');
    await put(await bring(m, m.bytes, FIRST, signal), true);
    for (const p of Object.values(model.prompts)) asked.set(p, 1);
    if (matchMedia('(max-width: 760px)').matches) el('motion').scrollIntoView({ behavior: 'smooth' }); // else it is below the fold
  });
}

function open(file) {
  run('Opening ' + file.name, async () => {
    let next;
    try {
      const bytes = await file.arrayBuffer(), about = describe(bytes);
      next = { name: file.name.replace(/\.glb$/i, ''), bytes, bare: !about.joints ? bytes : about.removable ? withoutSkeleton(bytes) : null, prompts: {}, rigSeed: seed(), front: '', opened: true };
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
  run(m.about.joints ? 'Animating' : 'Adding a skeleton and animating', async signal => {
    const bytes = await api.animate(m.bytes, { ...settings(m), seed: 42 + times, animations: { [name]: prompt } }, signal);
    const next = { ...m, bytes, prompts: { ...m.prompts, [name]: prompt } };
    await put(next, true, describe(bytes).clips.indexOf(name));
    asked.set(prompt, times + 1);
    before = null;
    el('prompt').value = '';
  });
}
function removeClip(index) {
  const old = model, name = old.about.clips[index], prompts = { ...old.prompts };
  delete prompts[name];
  run('Removing the motion', async () => {
    const at = current;
    await put({ ...old, bytes: withoutClip(old.bytes, index), prompts }, true, at === index ? -1 : at > index ? at - 1 : at);
    before = { ...old, undo: 'Put “' + name + '” back' };
  });
}
function rerig() {
  const old = model, fresh = !old.about.joints;
  const next = { ...old, rigSeed: fresh ? old.rigSeed : (old.rigSeed + 1) % 4294967296 };
  run(fresh ? 'Adding a skeleton' : 'Making another skeleton', async signal => {
    const at = old.about.clips[current], lost = old.about.clips.filter(c => !(c in old.prompts));
    // The old motions belong to the old bones, so they are made again
    const made = await bring(next, old.bare, old.prompts, signal), names = describe(made.bytes).clips;
    await put(made, true, at === undefined ? -1 : Math.max(names.indexOf(at), names.length ? 0 : -1));
    before = fresh ? null : { ...old, undo: 'Back to the last skeleton' };
    if (!fresh && lost.length) say('The motions that came with the file fitted the old skeleton only and are gone: ' + lost.join(', ') + '.');
  });
}
function undo() {
  const back = before;
  run('Going back', async () => { await put(back, true); before = null; });
}

// ---- the picture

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
  if (image) {
    const src = tab === 'cut' && cutout ? thumbs[1] : thumbs[0];
    if (el('thumb-img').src !== src) el('thumb-img').src = src;
    el('tab-photo').setAttribute('aria-pressed', tab === 'photo');
    el('tab-cut').setAttribute('aria-pressed', tab === 'cut');
  }
  for (const id of ['motion', 'rig', 'export', 'overlays']) el(id).hidden = !model;
  el('player').hidden = !model || current < 0;
  for (const b of document.querySelectorAll('#pick, #pick-other, #make, #open-model, #add, #rerig, #undo, #tab-cut, #matting, #front, #save-glb, #static button, #clips .remove')) b.disabled = busy;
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
  el('rig-info').textContent = !about.joints ? 'None yet. A motion adds one too.' : model.bare ? bones + '. If a part moves with the wrong bone, such as hair with an arm, try another.' : bones + ', as it came with the file.';
  el('rerig').textContent = about.joints ? 'Try another skeleton' : 'Add a skeleton';
  el('rerig').hidden = !model.bare || !offered.rig;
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
el('front').onchange = e => { model.front = e.target.value; viewer.setFront(model.front || model.about.front); };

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
  const names = { ben3: 'BEN3 (cleaner edges)', rmbg: 'RMBG-2.0 (keeps loose hair)' };
  for (const m of h.runtime.matting ?? []) el('matting').add(new Option(names[m] ?? m, m));
  refresh();
}, e => say(e.message, true, () => location.reload()));
refresh();
