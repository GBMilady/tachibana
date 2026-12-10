// About: the version, the models root and where it comes from, the settings file, the
// profile, how many operations and models there are. Every value is the core's.

import { Row, Rows } from "../controls/Rows";
import { models, runnable } from "../store/models";
import { useStore } from "../store/store";
import type { ThemeDef } from "../types/common";
import { problemsOf } from "../types/settings";
import type { Sources } from "./readout";

/** The palettes that are not the project's own, each with its themes and its licence, as
    the theme table names them: the credits. */
function credits(themes: ThemeDef[]): { palette: string; licence: string; themes: string[] }[] {
  const own = themes[0]?.source ?? "";
  const out: { palette: string; licence: string; themes: string[] }[] = [];
  for (const t of themes) {
    if (t.source === own) continue;
    const at = out.find((c) => c.palette === t.source);
    if (at) at.themes.push(t.label);
    else out.push({ palette: t.source, licence: t.licence, themes: [t.label] });
  }
  return out;
}

export function About({ sources }: { sources: Sources }) {
  const list = useStore(models, (m) => m.list);
  const about = sources.describe.about;
  const set = sources.settings;
  const problems = problemsOf(set);
  const palettes = credits(sources.describe.themes.themes);
  return (
    <Rows>
      <Row label="version">
        {about.name} {about.version}
      </Row>
      <Row label="models root" mono>
        {about.root}
        <span className="muted">   ({about.root_source}{about.strict_root ? ", strict" : ""})</span>
      </Row>
      <Row label="settings file" mono>
        {set?.file ?? "none: built-in settings, nothing is saved"}
      </Row>
      <Row label="profile">{set?.profile ?? "none"}</Row>
      <Row label="operations">{about.operations} in the registry</Row>
      <Row label="models">
        {list.length} found, {list.filter(runnable).length} runnable
      </Row>
      <Row label="themes">
        {sources.describe.themes.themes.length}, {palettes.reduce((n, c) => n + c.themes.length, 0)} of them from community palettes:
      </Row>
      {palettes.map((c) => (
        <Row key={c.palette} label={c.palette}>
          {c.themes.join(", ")}
          <span className="muted">   {c.licence}</span>
        </Row>
      ))}
      <Row label="built with">React</Row>
      <Row label="this page">served by {about.name} web on this machine only; it makes no request to any other host</Row>
      {problems.length ? (
        <Row label="settings" className="warn">
          {problems.join("; ")}
        </Row>
      ) : null}
    </Rows>
  );
}
