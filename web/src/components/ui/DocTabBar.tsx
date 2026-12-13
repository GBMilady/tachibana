// Multi-document tab strip for auto-saved Lab DAGs and Notebooks: displays open tabs,
// unsaved dirty dots, close controls, a new-tab button, and an auto-save status indicator.

import { ScrollCue } from "./ScrollCue";

export interface DocTabItem {
  tabId: string;
  title: string;
  dirty: boolean;
}

export function DocTabBar({
  label,
  tabs,
  activeTabId,
  lastSavedAt,
  onSelect,
  onClose,
  onNew,
}: {
  label: string;
  tabs: DocTabItem[];
  activeTabId: string;
  lastSavedAt: number | null;
  onSelect: (tabId: string) => void;
  onClose: (tabId: string) => void;
  onNew: () => void;
}) {
  const anyDirty = tabs.some((t) => t.dirty);
  const savedLabel = anyDirty ? "Unsaved" : lastSavedAt ? "Synced" : "Clean";
  const savedTitle = anyDirty
    ? "Draft auto-saved locally — click Save to persist to the server library"
    : "All open tabs synced";

  return (
    <div className="doc-tabbar" role="region" aria-label={label}>
      <ScrollCue trackClassName="doc-tab-list" surface="raised" role="tablist" ariaLabel={label}>
        {tabs.map((tab) => {
          const active = tab.tabId === activeTabId;
          return (
            <div key={tab.tabId} className={`doc-tab${active ? " active" : ""}`}>
              <button
                type="button"
                role="tab"
                aria-selected={active}
                className="doc-tab-btn"
                title={tab.dirty ? `${tab.title} (unsaved changes)` : tab.title}
                onClick={() => onSelect(tab.tabId)}
              >
                {tab.dirty ? <span className="doc-tab-dirty" aria-label="Unsaved changes" /> : null}
                <span className="cut">{tab.title || "Untitled"}</span>
              </button>
              {tabs.length > 1 ? (
                <button
                  type="button"
                  className="doc-tab-close"
                  aria-label={`Close ${tab.title}`}
                  title={`Close ${tab.title}`}
                  onClick={() => onClose(tab.tabId)}
                >
                  ×
                </button>
              ) : null}
            </div>
          );
        })}
      </ScrollCue>
      <div className="doc-tab-actions">
        <button type="button" className="plat-btn doc-tab-new" title="New document tab" onClick={onNew}>
          + New
        </button>
        <span className={`doc-tab-status${anyDirty ? " dirty" : ""}`} title={savedTitle}>
          {savedLabel}
        </span>
      </div>
    </div>
  );
}
