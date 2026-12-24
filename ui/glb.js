// The little that has to be known about a .glb without rendering it.
const JSON_CHUNK = 0x4E4F534A, BIN_CHUNK = 0x004E4942;

export function readGlb(buffer) {
  const view = new DataView(buffer);
  if (buffer.byteLength < 20 || view.getUint32(0, true) !== 0x46546C67) throw new Error('This is not a .glb file.');
  if (view.getUint32(4, true) !== 2) throw new Error('This .glb is not glTF version 2.');
  let doc = null, bin = new Uint8Array(0);
  for (let at = 12; at + 8 <= buffer.byteLength;) {
    const length = view.getUint32(at, true), kind = view.getUint32(at + 4, true);
    if (length > buffer.byteLength - at - 8) throw new Error('This .glb file is cut short.');
    const chunk = new Uint8Array(buffer, at + 8, length);
    if (kind === JSON_CHUNK && !doc) doc = JSON.parse(new TextDecoder().decode(chunk));
    else if (kind === BIN_CHUNK && !bin.length) bin = chunk;
    at += 8 + Math.ceil(length / 4) * 4;
  }
  if (!doc) throw new Error('This .glb file has no content.');
  return { doc, bin };
}

function writeGlb({ doc, bin }) {
  const text = new TextEncoder().encode(JSON.stringify(doc));
  const textSize = Math.ceil(text.length / 4) * 4, binSize = Math.ceil(bin.length / 4) * 4;
  const out = new Uint8Array(28 + textSize + binSize), view = new DataView(out.buffer);
  [0x46546C67, 2, out.length, textSize, JSON_CHUNK].forEach((v, i) => view.setUint32(i * 4, v, true));
  out.fill(0x20, 20, 20 + textSize);
  out.set(text, 20);
  view.setUint32(20 + textSize, binSize, true);
  view.setUint32(24 + textSize, BIN_CHUNK, true);
  out.set(bin, 28 + textSize);
  return out.buffer;
}

// front: where the model looks, by the service's own rule (front_of in src/gltf.cpp).
export function describe(buffer) {
  const { doc } = readGlb(buffer), nodes = doc.nodes ?? [], skins = doc.skins ?? [];
  return {
    joints: new Set(skins.flatMap(s => s.joints)).size,
    clips: (doc.animations ?? []).map((a, i) => a.name || 'Clip ' + (i + 1)),
    front: doc.asset?.generator !== 'flito.cpp' ? 'z' : nodes.some(n => n.extras?.forward_axis === '-Z') ? '-z' : doc.asset.extras?.forward_axis === '+Z' ? 'z' : 'x',
    // Only a skeleton that flito added can be taken off again. A person stays in the T-pose it brought.
    removable: skins.length > 0 && skins.every(s => nodes[s.skeleton]?.extras?.rig_naming_contract),
  };
}

export function withoutClip(buffer, index) {
  const glb = readGlb(buffer);
  glb.doc.animations.splice(index, 1);
  if (!glb.doc.animations.length) delete glb.doc.animations;
  return writeGlb(glb);
}

export function withoutSkeleton(buffer) {
  const glb = readGlb(buffer), { doc } = glb, gone = new Set();
  // flito writes the skinning data, and everything after it, behind the model's own
  const first = Math.min(...doc.meshes.flatMap(m => m.primitives.map(p => p.attributes.JOINTS_0 ?? Infinity)));
  if (first < doc.accessors.length) {
    const view = doc.accessors[first].bufferView;
    glb.bin = glb.bin.subarray(0, doc.bufferViews[view].byteOffset);
    doc.buffers[0].byteLength = glb.bin.length;
    doc.accessors.length = first;
    doc.bufferViews.length = view;
  }
  for (const s of doc.skins) { gone.add(s.skeleton); s.joints.forEach(j => gone.add(j)); }
  delete doc.skins;
  delete doc.animations;
  let next = 0;
  const to = doc.nodes.map((n, i) => gone.has(i) ? -1 : next++);
  const kept = list => list.filter(i => !gone.has(i)).map(i => to[i]);
  doc.nodes = doc.nodes.filter((n, i) => !gone.has(i));
  for (const n of doc.nodes) {
    delete n.skin;
    if (n.children && !(n.children = kept(n.children)).length) delete n.children;
  }
  for (const s of doc.scenes ?? []) if (s.nodes) s.nodes = kept(s.nodes);
  for (const m of doc.meshes) for (const p of m.primitives) { delete p.attributes.JOINTS_0; delete p.attributes.WEIGHTS_0; }
  return writeGlb(glb);
}
