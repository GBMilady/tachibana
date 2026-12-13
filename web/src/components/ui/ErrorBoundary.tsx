// Resettable React ErrorBoundary for isolating individual workbench panes (3D WebGL
// Observatory, React Flow DAG canvas, or any active view) so a single runtime exception
// never crashes the entire Tachibana shell.

import { Component } from "react";
import type { ErrorInfo, ReactNode } from "react";

export interface ErrorBoundaryProps {
  /** Human-readable pane or view name shown in the recovery card. */
  label: string;
  /** Changing this key resets any caught error automatically (e.g. route change). */
  resetKey?: string | number;
  /** Optional fallback navigation callback (e.g. return to Playground). */
  onHome?: () => void;
  children: ReactNode;
}

interface ErrorBoundaryState {
  error: Error | null;
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  override state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  override componentDidCatch(_error: Error, _info: ErrorInfo): void {
    // Error details are captured in component state for the recovery UI.
  }

  override componentDidUpdate(prevProps: ErrorBoundaryProps): void {
    if (this.state.error && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ error: null });
    }
  }

  private handleReset = () => {
    this.setState({ error: null });
  };

  override render(): ReactNode {
    const { error } = this.state;
    if (!error) return this.props.children;
    const { label, onHome } = this.props;
    return (
      <div className="eb-card" role="alert">
        <div className="eb-head">
          <span className="eb-badge mono">CRASH ISOLATED</span>
          <strong className="eb-title">{label} encountered an unexpected error</strong>
        </div>
        <p className="eb-msg mono">{error.message || "Unknown render exception"}</p>
        <div className="eb-actions">
          <button type="button" className="plat-btn primary" onClick={this.handleReset}>
            Retry {label}
          </button>
          {onHome ? (
            <button
              type="button"
              className="plat-btn"
              onClick={() => {
                this.handleReset();
                onHome();
              }}
            >
              Return to Playground
            </button>
          ) : null}
        </div>
      </div>
    );
  }
}
