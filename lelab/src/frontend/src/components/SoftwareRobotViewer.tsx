import React, { useEffect, useRef, useState } from 'react';
import { Box3, BufferGeometry, Float32BufferAttribute, LineBasicMaterial, LineSegments, PerspectiveCamera, Scene, Vector3 } from 'three';
import { SVGRenderer } from 'three/examples/jsm/renderers/SVGRenderer.js';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import URDFLoader from 'urdf-loader';
import { useRealTimeJoints } from '@/hooks/useRealTimeJoints';

/** CPU-rendered URDF kinematics: no GPU context or STL downloads required. */
export default function SoftwareRobotViewer() {
  const container = useRef<HTMLDivElement>(null);
  const jointTarget = useRef<{ setJointValue: (name: string, value: number) => void } | null>(null);
  const { isConnected } = useRealTimeJoints({ viewerRef: jointTarget });
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const host = container.current;
    if (!host) return;
    const abort = new AbortController();
    let cleanup = () => {};
    async function load() {
      try {
        const response = await fetch('/so-101-urdf/urdf/so101_new_calib.urdf', { signal: abort.signal });
        if (!response.ok) throw new Error(`模型加载失败 (${response.status})`);
        const xml = await response.text();
        if (abort.signal.aborted) return;
        const loader = new URDFLoader();
        loader.parseVisual = false;
        loader.parseCollision = false;
        const robot = loader.parse(xml);
        robot.updateMatrixWorld(true);
        const joints = Object.values(robot.joints);
        if (!joints.length) throw new Error('模型中没有关节');
        const scene = new Scene();
        scene.add(robot);
        const geometry = new BufferGeometry();
        geometry.setAttribute('position', new Float32BufferAttribute(new Float32Array(joints.length * 6), 3));
        const material = new LineBasicMaterial({ color: '#facc15', linewidth: 6 });
        scene.add(new LineSegments(geometry, material));
        const camera = new PerspectiveCamera(45, 1, .001, 100);
        camera.up.set(0, 0, 1);
        const renderer = new SVGRenderer();
        renderer.setClearColor('#080e19', 1);
        renderer.domElement.setAttribute('aria-label', 'SO101 实时关节连杆视图');
        renderer.domElement.style.touchAction = 'none';
        host.replaceChildren(renderer.domElement);
        const controls = new OrbitControls(camera, renderer.domElement);
        controls.enableDamping = false;
        const points = joints.map(joint => joint.getWorldPosition(new Vector3()));
        points.push(robot.getWorldPosition(new Vector3()));
        const box = new Box3().setFromPoints(points);
        const center = box.getCenter(new Vector3());
        const size = Math.max(box.getSize(new Vector3()).length(), .2);
        camera.position.copy(center).add(new Vector3(1, -1, .7).multiplyScalar(size * 1.8));
        controls.target.copy(center);
        controls.update();
        const draw = () => {
          robot.updateMatrixWorld(true);
          const positions = geometry.getAttribute('position');
          joints.forEach((joint, i) => {
            const from = (joint.parent || robot).getWorldPosition(new Vector3());
            const to = joint.getWorldPosition(new Vector3());
            positions.setXYZ(i * 2, from.x, from.y, from.z);
            positions.setXYZ(i * 2 + 1, to.x, to.y, to.z);
          });
          positions.needsUpdate = true;
          geometry.computeBoundingSphere();
          renderer.render(scene, camera);
        };
        let dirty = true;
        jointTarget.current = { setJointValue(name, value) {
          if (!Number.isFinite(value)) return;
          robot.setJointValue(name, value);
          dirty = true;
        } };
        const resize = () => {
          const width = Math.max(host.clientWidth, 1), height = Math.max(host.clientHeight, 240);
          renderer.setSize(width, height);
          camera.aspect = width / height;
          camera.updateProjectionMatrix();
          draw();
        };
        const observer = new ResizeObserver(resize);
        observer.observe(host);
        controls.addEventListener('change', draw);
        const timer = window.setInterval(() => { if (dirty) { dirty = false; draw(); } }, 100);
        cleanup = () => {
          window.clearInterval(timer);
          observer.disconnect();
          controls.dispose();
          geometry.dispose();
          material.dispose();
          jointTarget.current = null;
          host.replaceChildren();
        };
        resize();
        setLoading(false);
      } catch (cause) {
        cleanup();
        if (!abort.signal.aborted) { setError(String(cause)); setLoading(false); }
      }
    }
    void load();
    return () => { abort.abort(); cleanup(); };
  }, []);

  return <div className="relative w-full h-full min-h-[50vh] flex flex-col text-white">
    <div className="p-3 text-sm text-gray-300">
      兼容视图 · SO101 简化连杆（无外壳模型） · {isConnected ? '实时数据已连接' : '实时数据未连接'}
      <p className="text-xs mt-1">拖动旋转，滚轮缩放。此视图不需要 WebGL。</p>
    </div>
    {loading && <p className="px-3">正在加载关节模型…</p>}
    {error && <p role="alert" className="p-3 text-red-300">{error}</p>}
    <div ref={container} className="flex-1 min-h-[40vh]" />
  </div>;
}
