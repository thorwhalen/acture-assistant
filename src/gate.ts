/**
 * The confirmation gate (the pattern from acture's assistant runtime guide).
 *
 * A `destructive` or `external` command dispatched on the `assistant` channel, does not run:
 * it returns `confirmation_required` with `{command, params}` as errors-as-data, which the
 * chat renders as an approval card. When the person approves, the UI (never the model)
 * mints a one-use token bound to that exact `{command, params}` and re-dispatches.
 */
import { err, type Registry, type Result, type Context } from 'acture';
/** What a command can do; `destructive` and `external` need the person's approval. */
export type Risk = 'read' | 'write' | 'destructive' | 'external';

export const ASSISTANT_CHANNEL = 'assistant';
export const CONFIRMATION_REQUIRED = 'confirmation_required';

export interface Proposal {
  command: string;
  params: unknown;
}

/** Stable key for `{command, params}`, so a token cannot be replayed with other arguments. */
export function proposalKey(command: string, params: unknown): string {
  const canon = (v: unknown): unknown =>
    v && typeof v === 'object' && !Array.isArray(v)
      ? Object.fromEntries(Object.keys(v as object).sort().map((k) => [k, canon((v as Record<string, unknown>)[k])]))
      : v;
  return `${command}\u0000${JSON.stringify(canon(params ?? {}))}`;
}

export interface ApprovalStore {
  /** Mint a one-use token for this exact proposal (called by the UI after a click). */
  approve(proposal: Proposal): string;
  /** Spend the token if it matches; true at most once. */
  consume(token: string | undefined, command: string, params: unknown): boolean;
}

export function createApprovalStore(): ApprovalStore {
  const tokens = new Map<string, string>();
  return {
    approve({ command, params }) {
      const token = crypto.randomUUID();
      tokens.set(token, proposalKey(command, params));
      return token;
    },
    consume(token, command, params) {
      if (!token || tokens.get(token) !== proposalKey(command, params)) return false;
      tokens.delete(token);
      return true;
    },
  };
}

/** Wrap `registry.dispatch` so risky assistant dispatches need an approval token. */
export function installGate(
  registry: Registry,
  { risk, approvals }: { risk: Map<string, Risk>; approvals: ApprovalStore },
): () => void {
  const inner = registry.dispatch.bind(registry);
  const gated = (async (id: string, params?: unknown, ctx?: Context, options?: unknown) => {
    const c = (ctx ?? {}) as Context & { channel?: string; approvalToken?: string };
    const r = risk.get(id) ?? 'external';
    const needsApproval = c.channel === ASSISTANT_CHANNEL && (r === 'destructive' || r === 'external');
    if (needsApproval && !approvals.consume(c.approvalToken, id, params)) {
      const proposal: Proposal = { command: id, params };
      return err(
        CONFIRMATION_REQUIRED,
        `"${id}" changes things, so the user must approve it. It is shown to them now; wait for their answer.`,
        proposal,
      ) as Result<never>;
    }
    return inner(id, params, ctx, options as never);
  }) as Registry['dispatch'];
  (registry as { dispatch: Registry['dispatch'] }).dispatch = gated;
  return () => {
    (registry as { dispatch: Registry['dispatch'] }).dispatch = inner;
  };
}
