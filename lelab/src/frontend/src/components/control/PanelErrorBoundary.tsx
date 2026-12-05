import React from "react";

/** Keep optional visualizations from unmounting the control page. */
export default class PanelErrorBoundary extends React.Component<
  { children: React.ReactNode; title: string; fallback?: React.ReactNode },
  { error: Error | null }
> {
  state = { error: null as Error | null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo) {
    console.error(this.props.title, error, info.componentStack);
  }

  render() {
    if (!this.state.error) return this.props.children;
    if (this.props.fallback) return this.props.fallback;
    return (
      <div role="alert" className="p-6 text-white space-y-3">
        <p className="font-semibold">{this.props.title}</p>
        <p className="text-sm text-gray-300">
          这只影响页面显示，不代表机械臂已停止。需要退出时，请使用左上角返回按钮停止遥操作。
        </p>
        <p className="text-sm text-gray-300">
          若错误涉及 WebGL，请检查浏览器图形加速，或使用支持 WebGL 的浏览器。
        </p>
        <details className="text-xs text-gray-400">
          <summary>错误详情</summary>
          <pre className="whitespace-pre-wrap break-words">{String(this.state.error.message || this.state.error)}</pre>
        </details>
      </div>
    );
  }
}
