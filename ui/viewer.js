// The 3D view: shows one .glb, plays its clips.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const SIZE = 1.8, CELL = 0.5; // every model is shown this large; the file keeps its own size
const FRONT = { x: [1, 0], z: [0, 1], '-x': [-1, 0], '-z': [0, -1] };

export function createViewer(box, onTime) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  box.append(renderer.domElement);

  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(32, 1, 0.05, 60);
  const room = new THREE.PMREMGenerator(renderer);
  scene.environment = room.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.6;
  room.dispose();
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.minDistance = 0.6;
  controls.maxDistance = 14;
  controls.maxPolarAngle = Math.PI * 0.55;

  const place = new THREE.Group(); // moves along with a character that walks
  const sun = new THREE.DirectionalLight(0xffffff, 1), ground = new THREE.Mesh(new THREE.CircleGeometry(12, 48), new THREE.ShadowMaterial({ opacity: 0.22, depthWrite: false }));
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -2.5, right: 2.5, top: 2.5, bottom: -2.5, near: 0.5, far: 14 });
  sun.shadow.normalBias = 0.02;
  sun.shadow.radius = 5;
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  place.add(sun, sun.target, ground);
  const grid = new THREE.GridHelper(12, 12 / CELL);
  grid.material.transparent = true;
  grid.position.y = -0.002;
  grid.visible = false; // until there is a model
  scene.add(place, grid);
  const dark = matchMedia('(prefers-color-scheme: dark)');
  const theme = () => { grid.material.vertexColors = false; grid.material.color.set(dark.matches ? 0xffffff : 0x000000); grid.material.opacity = dark.matches ? 0.09 : 0.1; grid.material.needsUpdate = true; stale = true; };

  let stale = true, playing = true, speed = 1;
  let holder = null, model = null, clips = [], mixer = null, action = null, root = null, bones = null, dots = null, wires = [], front = 'z';
  let showBones = false, showWires = false, follows = false;
  const start = new THREE.Vector3(), moved = new THREE.Vector3(), v = new THREE.Vector3();
  const course = new THREE.Vector3(), gone = new THREE.Vector3(); // from the start of the clip to its end; and the rounds before this one
  const clock = new THREE.Timer();
  dark.addEventListener('change', theme);
  theme();

  const rootAt = to => root ? root.getWorldPosition(to) : to.set(0, 0, 0);
  function carry() { // the camera goes with a character that walks off
    v.set(0, 0, 0);
    if (follows) { rootAt(v).sub(start); v.y = 0; v.copy(course).multiplyScalar(v.dot(course) / course.lengthSq()); } // without its swaying
    const dx = v.x - moved.x, dz = v.z - moved.z;
    if (!dx && !dz) return;
    moved.copy(v);
    for (const p of [camera.position, controls.target]) { p.x += dx; p.z += dz; }
    place.position.set(v.x, 0, v.z);
    // The floor goes on where the last round of the clip ended
    grid.position.x = v.x - THREE.MathUtils.euclideanModulo(v.x + gone.x, CELL);
    grid.position.z = v.z - THREE.MathUtils.euclideanModulo(v.z + gone.z, CELL);
  }
  function free(object) {
    object.traverse(o => {
      o.geometry?.dispose();
      o.skeleton?.dispose();
      for (const m of [o.material].flat()) if (m) { for (const t of Object.values(m)) if (t?.isTexture) { t.dispose(); t.image?.close?.(); } m.dispose(); }
    });
  }
  function resetView() {
    const [x, z] = FRONT[front], size = new THREE.Box3().setFromObject(model, true).getSize(new THREE.Vector3());
    // A little from the side, far enough for the whole model in either direction
    const direction = new THREE.Vector3(x + 0.45 * z, 0.22, z - 0.45 * x).normalize();
    const half = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)), reach = Math.max(size.y / half, Math.hypot(size.x, size.z) / half / Math.min(camera.aspect, 1.4)) / 2;
    controls.target.set(moved.x, size.y * 0.44, moved.z);
    camera.position.copy(controls.target).addScaledVector(direction, reach * 1.45 + 0.4);
    const [side, ahead] = [x * 2 + z * 2.2, z * 2 - x * 2.2];
    sun.position.set(side, 4.5, ahead);
    controls.update();
    stale = true;
  }
  function overlay() {
    if (bones) bones.visible = dots.visible = showBones;
    for (const w of wires) w.visible = showWires;
    stale = true;
  }

  // Shows a model. keep: it is the same character, so the camera stays.
  async function show(buffer, look, keep) {
    const gltf = await new GLTFLoader().parseAsync(buffer, '');
    if (!gltf.scene) throw new Error('This .glb has no scene to show.');
    const box3 = new THREE.Box3().setFromObject(gltf.scene, true), size = box3.getSize(new THREE.Vector3());
    if (box3.isEmpty() || !Number.isFinite(size.length())) { free(gltf.scene); throw new Error('This .glb has nothing to show.'); }
    if (holder) { mixer.stopAllAction(); scene.remove(holder); if (bones) { scene.remove(bones, dots); bones.dispose(); dots.geometry.dispose(); dots.material.dispose(); } free(holder); }
    model = gltf.scene; clips = gltf.animations; front = look;
    root = null; wires = []; action = null; follows = false; bones = dots = null;
    const meshes = [];
    model.traverse(o => { if (o.isMesh) meshes.push(o); if (o.isLight) o.visible = false; });
    for (const m of meshes) {
      m.castShadow = true;
      m.frustumCulled = false; // its bounds are those of the rest pose
      root ??= m.skeleton?.bones[0] ?? null;
      const material = new THREE.MeshBasicMaterial({ color: 0x35c08c, wireframe: true, transparent: true, opacity: 0.4, depthTest: true });
      const w = m.isSkinnedMesh ? new THREE.SkinnedMesh(m.geometry, material) : new THREE.Mesh(m.geometry, material);
      if (m.isSkinnedMesh) { w.bindMode = m.bindMode; w.bind(m.skeleton, m.bindMatrix); }
      w.frustumCulled = false;
      w.userData.overlay = true;
      m.add(w);
      wires.push(w);
    }
    if (root) while (root.parent?.isBone) root = root.parent;
    const scale = SIZE / Math.max(size.x, size.y, size.z), mid = box3.getCenter(new THREE.Vector3());
    holder = new THREE.Group();
    holder.add(model);
    holder.scale.setScalar(scale);
    holder.position.set(-mid.x * scale, -box3.min.y * scale, -mid.z * scale);
    scene.add(holder);
    holder.updateMatrixWorld(true);
    if (root) {
      bones = new THREE.SkeletonHelper(model);
      bones.setColors(new THREE.Color(0xffa62b), new THREE.Color(0xff5f6d));
      dots = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ color: 0xffa62b, size: 5, sizeAttenuation: false, depthTest: false, transparent: true }));
      dots.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(bones.bones.length * 3), 3));
      dots.frustumCulled = false;
      dots.renderOrder = 1;
      scene.add(bones, dots);
    }
    grid.visible = true;
    mixer = new THREE.AnimationMixer(model);
    rootAt(start);
    if (!keep) { moved.set(0, 0, 0); place.position.set(0, 0, 0); grid.position.x = grid.position.z = 0; resetView(); }
    overlay();
  }

  function play(index, at = 0) { // -1: the rest pose
    const before = action, clip = clips[index];
    action = null;
    mixer.stopAllAction();
    if (clip) {
      action = mixer.clipAction(clip);
      action.play();
      // Follow a clip that goes somewhere, but not one that only sways
      const from = new THREE.Vector3(), to = new THREE.Vector3();
      let far = 0;
      for (let i = 0; i <= 8; i++) {
        mixer.setTime(clip.duration * i / 8 * 0.999);
        model.updateMatrixWorld(true);
        rootAt(i ? to : from);
        if (i) far = Math.max(far, Math.hypot(to.x - from.x, to.z - from.z));
      }
      course.copy(to).sub(from).setY(0);
      gone.set(0, 0, 0);
      follows = far > SIZE * 0.3 && course.length() > SIZE * 0.2;
      mixer.setTime(at);
    } else follows = false;
    holder.updateMatrixWorld(true);
    carry();
    stale = true;
    onTime(action ? at / clip.duration : 0);
  }
  function seek(part) {
    if (!action) return;
    mixer.setTime(Math.min(part, 0.9999) * action.getClip().duration);
    holder.updateMatrixWorld(true);
    carry();
    stale = true;
  }

  // The pose on screen as plain meshes, in the file's own size and place.
  function pose() {
    const group = new THREE.Group(), home = holder.matrixWorld.clone().invert(), m = new THREE.Matrix4(), part = new THREE.Matrix4(), sum = new THREE.Matrix4(), n = new THREE.Vector3(), turn = new THREE.Matrix3();
    holder.updateMatrixWorld(true);
    model.traverse(o => {
      if (!o.isMesh || o.userData.overlay) return;
      const from = o.geometry, geometry = new THREE.BufferGeometry(), count = from.attributes.position.count;
      const position = new Float32Array(count * 3), normal = new Float32Array(count * 3);
      if (!from.attributes.normal) from.computeVertexNormals();
      const { skinIndex, skinWeight } = from.attributes;
      m.multiplyMatrices(home, o.matrixWorld);
      turn.getNormalMatrix(m);
      for (let i = 0; i < count; i++) {
        o.getVertexPosition(i, v).applyMatrix4(m).toArray(position, i * 3);
        n.fromBufferAttribute(from.attributes.normal, i);
        if (o.isSkinnedMesh) {
          sum.elements.fill(0);
          for (let k = 0; k < 4; k++) {
            const weight = skinWeight.getComponent(i, k), j = skinIndex.getComponent(i, k);
            if (!weight) continue;
            part.multiplyMatrices(o.skeleton.bones[j].matrixWorld, o.skeleton.boneInverses[j]);
            for (let e = 0; e < 16; e++) sum.elements[e] += part.elements[e] * weight;
          }
          n.transformDirection(sum.multiply(o.bindMatrix).premultiply(o.bindMatrixInverse));
        }
        n.applyMatrix3(turn).normalize().toArray(normal, i * 3);
      }
      geometry.setAttribute('position', new THREE.BufferAttribute(position, 3));
      geometry.setAttribute('normal', new THREE.BufferAttribute(normal, 3));
      if (from.attributes.uv) geometry.setAttribute('uv', from.attributes.uv.clone());
      if (from.index) geometry.setIndex(from.index.clone());
      const mesh = new THREE.Mesh(geometry, o.material);
      mesh.name = o.name || 'model';
      group.add(mesh);
    });
    return group;
  }

  new ResizeObserver(() => {
    const w = box.clientWidth, h = box.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    stale = true;
  }).observe(box);
  controls.addEventListener('change', () => { stale = true; });
  renderer.setAnimationLoop(now => {
    clock.update(now);
    if (action && playing) {
      const before = action.time;
      mixer.update(Math.min(clock.getDelta(), 0.1) * speed);
      if (follows && action.time < before) gone.add(course);
      holder.updateMatrixWorld(true);
      carry();
      onTime(action.time / action.getClip().duration);
      stale = true;
    }
    controls.update();
    if (!stale) return;
    stale = false;
    if (showBones && dots) {
      const at = dots.geometry.attributes.position;
      bones.bones.forEach((b, i) => { b.getWorldPosition(v); at.setXYZ(i, v.x, v.y, v.z); });
      at.needsUpdate = true;
    }
    renderer.render(scene, camera);
  });

  return {
    show, play, seek, pose, resetView,
    time: () => action ? action.time : 0,
    setPlaying(on) { playing = on; },
    setSpeed(x) { speed = x; },
    setFront(look) { front = look; resetView(); },
    showBones(on) { showBones = on; overlay(); },
    showWires(on) { showWires = on; overlay(); },
  };
}
