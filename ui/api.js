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
    if (options?.signal?.aborted) throw e;
    throw Object.assign(new ServiceError('The service cannot be reached. It may be restarting; try again in a minute.'), { unreachable: true });
  }
  if (r.ok) return r;
  const reason = await r.json().then(j => String(j.error ?? ''), () => '');
  if (reason === 'job_not_found') throw Object.assign(new ServiceError('The service no longer has this job. It was probably restarted.', reason), { lost: true });
  throw Object.assign(new ServiceError(explain(r.status, reason), reason), { unreachable: r.status >= 502 && r.status <= 504 && reason !== 'queue_full' });
}

function post(path, part, blob, request, signal) {
  const form = new FormData();
  form.append('request', JSON.stringify(request));
  form.append(part, blob, part);
  return call(path, { method: 'POST', body: form, signal });
}

// Until ms have passed, or the phone wakes up or is online again
function pause(ms, signal) {
  return new Promise((done, fail) => {
    const stop = new AbortController(), end = () => { stop.abort(); clearTimeout(timer); signal.aborted ? fail(signal.reason) : done(); };
    const timer = setTimeout(end, ms);
    document.addEventListener('visibilitychange', () => { if (!document.hidden) end(); }, { signal: stop.signal });
    addEventListener('online', end, { signal: stop.signal });
    signal.addEventListener('abort', end, { signal: stop.signal });
    if (signal.aborted) end();
  });
}
// Asks again while the service is out of reach, for about a minute of being awake
async function patiently(ask, signal, trouble) {
  for (let tries = 0;; tries++) try { return await ask(); } catch (e) {
    if (signal.aborted || !(e.unreachable || e instanceof TypeError) || tries >= 30) throw e; // TypeError: cut off halfway through the answer
    trouble();
    await pause(2000, signal);
  }
}

export const health = () => call('v1/health').then(r => r.json());
export const draw = (request, signal) => call('v1/draw', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(request), signal }).then(r => r.blob());
export const matte = (image, request, signal) => post('v1/matte', 'image', image, request, signal).then(r => r.blob());

// These start a job and return its id. generate makes a model without a skeleton.
const started = answer => answer.then(r => r.json()).then(j => j.id);
export const generate = (image, request, signal) => started(post('v1/generate?wait=0', 'image', image, request, signal));
export const rig = (model, request, signal) => started(post('v1/rig?wait=0', 'model', new Blob([model]), request, signal));
export const animate = (model, request, signal) => started(post('v1/animate?wait=0', 'model', new Blob([model]), request, signal));

// Waits for a job. onStatus gets queued, waiting_for_gpu, running or unreachable.
export async function finished(id, signal, onStatus) {
  for (;;) {
    const job = await patiently(() => call('v1/jobs/' + id, { signal }).then(r => r.json()), signal, () => onStatus('unreachable'));
    if (job.status === 'completed') return job;
    if (job.status === 'failed') throw new ServiceError(explain(500, job.error ?? ''), job.error ?? '');
    onStatus(job.status);
    await pause(400, signal);
  }
}
export const result = (id, signal, trouble = () => {}) => patiently(() => call('v1/jobs/' + id + '/result', { signal }).then(r => r.arrayBuffer()), signal, trouble);
export const cutout = (id, signal) => call('v1/jobs/' + id + '/cutout', { signal }).then(r => r.blob());
