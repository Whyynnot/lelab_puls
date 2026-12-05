// @vitest-environment jsdom
import React, { act, useEffect } from 'react';
import { createRoot } from 'react-dom/client';
import { expect, test, vi } from 'vitest';
import AppErrorBoundary from './AppErrorBoundary';

test('keeps diagnostics visible even when provider initialization crashes', async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  const log = vi.spyOn(console, 'error').mockImplementation(() => {});
  const host = document.createElement('div');
  const root = createRoot(host);
  function BrokenProvider() {
    useEffect(() => { throw new Error('Provider initialization failed'); }, []);
    return <div>app</div>;
  }
  try {
    await act(async () => root.render(<AppErrorBoundary><BrokenProvider /></AppErrorBoundary>));
    expect(host.textContent).toContain('Provider initialization failed');
    expect(host.querySelector('button')?.textContent).toBe('重新加载');
  } finally {
    await act(async () => root.unmount());
    log.mockRestore();
  }
});
