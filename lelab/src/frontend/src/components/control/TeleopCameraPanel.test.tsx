// @vitest-environment jsdom
import React, { act } from 'react';
import { createRoot } from 'react-dom/client';
import { expect, test, vi } from 'vitest';
import TeleopCameraPanel from './TeleopCameraPanel';
const mocks = vi.hoisted(() => ({ fetcher: vi.fn() }));
vi.mock('@/contexts/ApiContext', () => ({ useApi: () => ({ baseUrl: 'http://test', fetchWithHeaders: mocks.fetcher }) }));
vi.mock('@/hooks/useRobots', () => ({ useRobots: () => ({ selectedRecord: { cameras: [{ id: 'old', name: '3', device_id: 'old-browser-id' }] }, isLoading: false }) }));
vi.mock('./CameraFeed', () => ({ default: ({ deviceId }: { deviceId: string }) => <div data-feed={deviceId} /> }));
test('uses shared server identities instead of stale browser camera IDs', async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  mocks.fetcher.mockResolvedValue({ ok: true, json: async () => ({ preview_backend: 'wsl', cameras: [
    { role: 'head', deviceId: 'wsl-camera:head' }, { role: 'wrist', deviceId: 'wsl-camera:wrist' },
    { role: null, deviceId: 'wsl-camera:laptop' },
  ] }) });
  const container = document.createElement('div');
  const root = createRoot(container);
  try {
    await act(async () => root.render(<TeleopCameraPanel />));
    expect(container.querySelector('[data-feed]')).toBeNull();
    await act(async () => (container.querySelector('[role="switch"]') as HTMLButtonElement).click());
    expect(Array.from(container.querySelectorAll('[data-feed]'), e => e.getAttribute('data-feed'))).toEqual(['wsl-camera:head', 'wsl-camera:wrist']);
  } finally { await act(async () => root.unmount()); }
});
