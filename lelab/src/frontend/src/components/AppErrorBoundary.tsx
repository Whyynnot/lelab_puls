import React from 'react';

export default class AppErrorBoundary extends React.Component<
  { children: React.ReactNode }, { error: Error | null }
> {
  state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) { return { error }; }
  componentDidCatch(error: Error, info: React.ErrorInfo) {
    console.error('LeLab page crashed', error, info.componentStack);
  }
  render() {
    if (!this.state.error) return this.props.children;
    return <main style={{ background: '#111827', color: 'white', minHeight: '100vh', padding: 32 }}>
      <h1>LeLab 页面加载失败</h1>
      <p>页面异常不代表机械臂已停止。请确认机械臂状态后再重新加载。</p>
      <p>请将下面的错误详情发给我，以便定位具体原因。</p>
      <pre style={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>{String(this.state.error.stack || this.state.error)}</pre>
      <button onClick={() => window.location.reload()}>重新加载</button>
    </main>;
  }
}
