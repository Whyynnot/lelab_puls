import React from 'react';
import { createRoot } from 'react-dom/client';
import AppErrorBoundary from './components/AppErrorBoundary';
import './index.css';

const container = document.getElementById('root')!;
const root = createRoot(container);
root.render(<p style={{ padding: 32 }}>正在加载 LeLab…</p>);

// Keep module initialization (including optional 3D dependencies) inside a
// catchable promise. Static App imports can fail before React mounts anything.
void import('./App').then(({ default: App }) => {
  root.render(<AppErrorBoundary><App /></AppErrorBoundary>);
}).catch((error: unknown) => {
  root.render(<main style={{ padding: 32 }}>
    <h1>LeLab 启动失败</h1>
    <p>页面资源或组件初始化失败。请确认机械臂状态后再刷新，并保留以下错误详情。</p>
    <pre style={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>{String(error instanceof Error ? error.stack : error)}</pre>
    <button onClick={() => window.location.reload()}>重新加载</button>
  </main>);
});
