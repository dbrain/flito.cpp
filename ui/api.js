// The service. Addresses are relative: the page is served by the service itself.
export class ServiceError extends Error {
  constructor(message, reason = '') { super(message); this.reason = reason; }
}

function explain(status, reason) {
  if (reason === 'queue_full') return 'The service has too much waiting. Try again in a moment.';
  if (reason.startsWith('gpu_busy_timeout')) return 'The graphics card is taken by other work. Try again in a moment.';
  if (status === 413) return 'That file is too large for the service (64 MB at most).';
  if (status === 502 || status === 503 || status === 504) return 'The service is not answering. It may be restarting; try again in a minute.';
  return reason ? reason[0].toUpperCase() + reason.slice(1) + (/[.!?]$/.test(reason) ? '' : '.') : 'The service failed (error ' + status + ').';
}

async function call(path, options) {
  let r;
  try { r = await fetch(path, options); } catch (e) {
    if (e.name === 'AbortError') throw e;
    throw new ServiceError('The service cannot be reached. It may be restarting; try again in a minute.');
  }
  if (r.ok) return r;
  const reason = await r.json().then(j => String(j.error ?? ''), () => '');
  throw new ServiceError(explain(r.status, reason), reason);
}

function post(path, part, blob, request, signal) {
  const form = new FormData();
  form.append('request', JSON.stringify(request));
  form.append(part, blob, part);
  return call(path, { method: 'POST', body: form, signal });
}

export const health = () => call('v1/health').then(r => r.json());

// A model without a skeleton. The answer's file name is the job's id, which leads to the cut-out.
export async function generate(image, request, signal) {
  const r = await post('v1/generate', 'image', image, request, signal), model = await r.arrayBuffer();
  const id = /([0-9a-f]{32})\.glb/.exec(r.headers.get('Content-Disposition') ?? '')?.[1];
  let cutout = null;
  if (id) try {
    const job = await (await call('v1/jobs/' + id, { signal })).json();
    if (job.cutout_url) cutout = await (await call('v1/jobs/' + id + '/cutout', { signal })).blob();
  } catch (e) { if (e.name === 'AbortError') throw e; } // only the preview is missing
  return { model, cutout };
}
export const matte = (image, request, signal) => post('v1/matte', 'image', image, request, signal).then(r => r.blob());
export const rig = (model, request, signal) => post('v1/rig', 'model', new Blob([model]), request, signal).then(r => r.arrayBuffer());
export const animate = (model, request, signal) => post('v1/animate', 'model', new Blob([model]), request, signal).then(r => r.arrayBuffer());
