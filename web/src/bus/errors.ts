// How a call fails: the three kinds of the core, a cancel, and what only a transport can add.

export type ErrorKind = "bad_args" | "resource_refused" | "cancelled" | "forbidden" | "failed";

/** A call that did not return a result. `kind` is the core's; `status` is set when the
    request never reached the operation (the server refused it, or is not there). */
export class BusError extends Error {
  readonly kind: ErrorKind;
  /** The memory guard's numbers, on a refusal. */
  readonly assessment: unknown;
  /** The HTTP status when the server refused the request itself; 0 when it did not answer. */
  readonly status: number | null;

  constructor(kind: ErrorKind, message: string, assessment?: unknown, status: number | null = null) {
    super(message);
    this.name = "BusError";
    this.kind = kind;
    this.assessment = assessment;
    this.status = status;
  }
}

export function isBusError(e: unknown): e is BusError {
  return e instanceof BusError;
}

/** The text of anything thrown, for the status line. */
export function errorText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}
