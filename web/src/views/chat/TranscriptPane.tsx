// Extracted Chat Transcript pane: renders multi-turn streaming conversation, per-turn
// token/speed/seed stats, flag buttons, and replaced-turn preference-pair capture.

import { lazy, Suspense, useEffect, useRef } from "react";
import type { ReactNode } from "react";
import { TextButton } from "../../controls/TextButton";
import { tip } from "../../controls/tip";
import { ACTION } from "../../gen/ids";
import { FlagButtons } from "../../panels/Inspector";
import { shownTurns } from "../../store/chat";
import type { ChatMirror } from "../../store/chat";

const LazyRichMarkdown = lazy(() => import("../../components/ui/RichMarkdown"));

const RICH_MD_PATTERNS: readonly RegExp[] = [
  /```/,
  /^#{1,6}\s+\S/m,
  /^\s*(?:[-*+]\s+\S|\d+\.\s+\S)/m,
  /^\s*>\s+\S/m,
  /\*\*[^*\n]+\*\*/,
  /__[^_\n]+__/,
  /(?:^|[\s(])\*[^*\s][^*\n]*?\*(?=[\s.,!?;:)]|$)/,
  /`[^`\n]+`/,
  /\|.+\|\s*\n\s*\|?[\s:-]+\|/,
  /\[[^\]\n]+\]\([^)\n]+\)/,
  /\$\$[\s\S]+?\$\$/,
  /(?<!\$)\$(?!\s)[^$\n]+?(?<!\s)\$(?!\$)/,
];

/** Returns true when a completed reply contains Markdown or KaTeX math syntax. */
export function hasRichMarkdown(text: string): boolean {
  if (!text) return false;
  return RICH_MD_PATTERNS.some((re) => re.test(text));
}

function Reply({ text, mood, raw, streaming }: { text: string; mood: string; raw: boolean; streaming: boolean }) {
  const rich = !raw && !streaming && hasRichMarkdown(text);
  return (
    <span className="said-wrap">
      {!raw && mood ? <span className="mood">[{mood}] </span> : null}
      <span className="said">
        {rich ? (
          <Suspense fallback={<span className="md-fallback">{text}</span>}>
            <LazyRichMarkdown text={text} />
          </Suspense>
        ) : (
          text
        )}
        {streaming ? <span className="cursor" /> : null}
      </span>
    </span>
  );
}

export function TranscriptPane({
  m,
  raw,
  onFlagTurn,
  onRecordPair,
}: {
  m: ChatMirror;
  raw: boolean;
  onFlagTurn: (place: number, label: "good" | "bad") => void;
  onRecordPair: () => void;
}) {
  const box = useRef<HTMLDivElement>(null);
  const follow = useRef(true);
  const turns = shownTurns(m);
  const flags = m.state?.panel?.flags ?? [];
  const replaced = m.state?.panel?.replaced;
  const reply = m.reply;
  const size = turns.length + (reply ? reply.raw.length : 0);

  useEffect(() => {
    const el = box.current;
    if (el && follow.current) el.scrollTop = el.scrollHeight;
  }, [size, m.running]);

  return (
    <div
      ref={box}
      className="scroll"
      onScroll={() => {
        const el = box.current;
        if (el) follow.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
      }}
    >
      <div className="transcript" aria-live="off">
        {turns.length === 0 ? (
          <p className="placeholder muted">
            {m.phase === "opening"
              ? "Opening the conversation."
              : m.phase === "failed"
                ? `No conversation is open: ${m.error}`
                : "Type a message and press Send."}
          </p>
        ) : null}
        {turns.map((t) => {
          const mark = flags.find((f) => f.turn === t.place)?.label ?? "";
          const stats = t.turn?.stats;
          let under: ReactNode;
          if (t.open) {
            const prime = reply?.prime;
            under = prime ? (
              <span>
                priming <b>{prime.done}</b> of <b>{prime.total}</b>, <b>{prime.reused}</b> reused
              </span>
            ) : (
              <>
                <span>
                  <b>{reply?.tokens ?? 0}</b> tokens
                </span>
                {reply && reply.macTps !== null ? (
                  <span>
                    <b>{reply.macTps.toFixed(0)}</b> tok/s
                  </span>
                ) : null}
                {m.state?.panel?.reply && m.state.panel.reply.queued > 0 ? (
                  <span>
                    <b>{m.state.panel.reply.queued}</b> queued
                  </span>
                ) : null}
              </>
            );
          } else if (t.turn?.notice) {
            under = <span className="warn">{t.turn.notice}</span>;
          } else {
            under = (
              <>
                <FlagButtons small flagged={mark === "pair" ? "bad" : mark} onFlag={(label) => onFlagTurn(t.place, label)} />
                {mark === "pair" ? <span>pair recorded</span> : null}
                {t.turn?.scripted ? (
                  <span>scripted reply</span>
                ) : (
                  <>
                    <span>
                      <b>{stats?.generated ?? 0}</b> tokens
                    </span>
                    {typeof stats?.gen_tps === "number" && stats.gen_tps > 0 ? (
                      <span>
                        <b>{stats.gen_tps.toFixed(0)}</b> tok/s
                      </span>
                    ) : null}
                    {typeof stats?.seed === "number" ? (
                      <span>
                        seed <b>{stats.seed}</b>
                      </span>
                    ) : null}
                    <span>{t.turn?.stop ?? ""}</span>
                  </>
                )}
              </>
            );
          }
          return (
            <div key={t.place} className="turn">
              <div className="said-row">
                <span className="muted">you ▸</span>
                <span className="said">{t.user}</span>
              </div>
              <div className="said-row">
                <span className="muted">model ▸</span>
                <Reply text={raw ? t.raw : t.visible} mood={t.mood} raw={raw} streaming={t.open} />
              </div>
              <div className="under">{under}</div>
            </div>
          );
        })}
        {replaced && !m.running ? (
          <div className="under offer">
            <TextButton className="small" tip={tip.action(ACTION.flags_pair)} onPress={onRecordPair}>
              record the pair
            </TextButton>
            <span>the reply that was replaced and yours, as a correction</span>
          </div>
        ) : null}
      </div>
    </div>
  );
}
