// @vitest-environment jsdom
import React, { act, useEffect } from 'react';
import { createRoot } from 'react-dom/client';
import { expect, test, vi } from 'vitest';
import VisualizerPanel from './VisualizerPanel';

vi.mock('../UrdfViewer', () => ({ default: () => {
  useEffect(() => { throw new Error('Error creating WebGL context.'); }, []);
  return <div>viewer</div>;
} }));
vi.mock('../SoftwareRobotViewer', () => ({ default: () => <div>Software joint view</div> }));
vi.mock('@/components/Logo', () => ({ default: () => <span>LeLab</span> }));

test('WebGL effect failure preserves the stop button and camera panel', async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  const consoleError = vi.spyOn(console, 'error').mockImplementation(() => {});
  const container = document.createElement('div');
  const root = createRoot(container);
  const stop = vi.fn();
  try {
    await act(async () => root.render(<VisualizerPanel onGoBack={stop} rightSlot={<div>Camera panel</div>} />));
    expect(container.textContent).toContain('Software joint view');
    expect(container.textContent).toContain('Camera panel');
    const button = container.querySelector('button[aria-label="停止遥操作并返回"]') as HTMLButtonElement;
    expect(button).not.toBeNull();
    await act(async () => button.click());
    expect(stop).toHaveBeenCalledTimes(1);
  } finally {
    await act(async () => root.unmount());
    consoleError.mockRestore();
  }
});
