// @vitest-environment jsdom
import React, { act } from 'react';
import { createRoot } from 'react-dom/client';
import { expect, test, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import SoftwareRobotViewer from './SoftwareRobotViewer';
const state = vi.hoisted(() => ({ ref: null as any }));
vi.mock('@/hooks/useRealTimeJoints', () => ({ useRealTimeJoints: ({ viewerRef }: any) => {
  state.ref = viewerRef;
  return { isConnected: true };
} }));
test('renders actual SO101 kinematics without WebGL and updates from joint data', async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  vi.useFakeTimers();
  const getContext = vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(() => { throw new Error('No WebGL'); });
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} });
  const xml = readFileSync('public/so-101-urdf/urdf/so101_new_calib.urdf', 'utf8');
  vi.stubGlobal('fetch', vi.fn(async () => ({ ok: true, text: async () => xml })));
  const container = document.createElement('div');
  const root = createRoot(container);
  try {
    await act(async () => root.render(<SoftwareRobotViewer />));
    expect(container.querySelector('[role="alert"]')).toBeNull();
    const svg = container.querySelector('svg');
    expect(svg).not.toBeNull();
    expect(svg!.querySelectorAll('path').length).toBeGreaterThan(0);
    const before = svg!.innerHTML;
    await act(async () => { state.ref.current.setJointValue('Rotation', .5); await vi.advanceTimersByTimeAsync(100); });
    expect(svg!.innerHTML).not.toBe(before);
    expect(getContext).not.toHaveBeenCalled();
  } finally {
    await act(async () => root.unmount());
    expect(state.ref.current).toBeNull();
    vi.useRealTimers(); vi.unstubAllGlobals(); vi.restoreAllMocks();
  }
});
