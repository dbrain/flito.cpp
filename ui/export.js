// The pose on screen in formats without skeleton or animation.
import * as THREE from 'three';

export async function exportPose(group, format) {
  if (format === 'usdz') {
    const { USDZExporter } = await import('three/addons/exporters/USDZExporter.js');
    group.updateMatrixWorld(true);
    return new Blob([await new USDZExporter().parseAsync(group, { maxTextureSize: 2048 })], { type: 'model/vnd.usdz+zip' });
  }
  if (format === 'obj') {
    const { OBJExporter } = await import('three/addons/exporters/OBJExporter.js');
    group.updateMatrixWorld(true);
    return new Blob([new OBJExporter().parse(group)], { type: 'model/obj' });
  }
  const { STLExporter } = await import('three/addons/exporters/STLExporter.js');
  const size = new THREE.Box3().setFromObject(group).getSize(new THREE.Vector3());
  group.rotation.x = Math.PI / 2; // printers have z up
  group.scale.setScalar(100 / Math.max(size.x, size.y, size.z));
  group.updateMatrixWorld(true);
  return new Blob([new STLExporter().parse(group, { binary: true })], { type: 'model/stl' });
}

export function save(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
}
