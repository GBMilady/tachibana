// All keys: generated from the action table (the rows with `help`), the view in front
// first, then what holds everywhere, then the other views. A key is shown as a browser on
// this platform takes it; where that is not the terminal's key, the terminal's follows. The
// page's own workspaces are not in the table: their keys are the view registry's.

import { Fragment } from "react";
import { platform, shownKeys } from "../actions/keys";
import { Rows } from "../controls/Rows";
import { keyReference } from "../store/tables";
import type { Sources } from "./readout";
import { listWebViews, webViewForKey } from "./viewRegistry";

export function KeyReference({ sources }: { sources: Sources }) {
  const on = platform();
  const groups = keyReference(sources.describe, sources.view);
  return (
    <Rows className="keyref">
      {groups.map((group) => (
        <Fragment key={group.title || "everywhere"}>
          <dt className="wide head">{group.title || "Everywhere"}</dt>
          {group.lines.map((a, i) => {
            const here = shownKeys(a, on);
            const none = a.web?.none === true;
            return (
              <Fragment key={`${a.id} ${a.shown} ${i}`}>
                <dt className="mono">{none ? "" : here || a.shown}</dt>
                <dd>
                  {a.help}
                  {none ? <span className="muted"> (no key in a browser: the Help menu)</span> : here && here !== a.shown ? <span className="muted"> (in a terminal: {a.shown})</span> : null}
                </dd>
              </Fragment>
            );
          })}
        </Fragment>
      ))}
      <dt className="wide head">Workspaces of the page</dt>
      {listWebViews()
        .filter((v) => webViewForKey(v.key)?.id === v.id)
        .map((v) => (
          <Fragment key={v.id}>
            <dt className="mono">{v.key}</dt>
            <dd>{v.title}</dd>
          </Fragment>
        ))}
    </Rows>
  );
}
