/**
 * The assistant runtime: owns the transcript and runs one model turn per `send` through a
 * pluggable `ChatBackend`. Tool calls go through the acture registry (the same path the
 * palette uses); gated commands come back as `confirmation_required`, become pending
 * approvals, and run only after `approve`, which mints the one-use token.
 *
 * Everything app-specific is injected, so this module knows no app.
 */
import type { ModelMessage } from 'ai';
import type { AnyCommandRecord, Registry } from 'acture';
import { toAITools, toToolNameMap } from 'acture-ai-vercel';
import { ASSISTANT_CHANNEL, CONFIRMATION_REQUIRED, type ApprovalStore } from './gate';
import { createVercelChatBackend, type ChatBackend } from './backend';
import { PROVIDERS } from './providers';
import type { AssistantSettings, ChatMessage, ProviderId, PendingApproval, ToolTrace } from './types';

const uid = (prefix: string) => `${prefix}_${globalThis.crypto?.randomUUID?.() ?? Math.random().toString(36).slice(2)}`;

type LooseResult = { ok: boolean; value?: unknown; error?: { code: string; message: string; details?: unknown } };

function describeOk(cmdId: string, value: unknown): string {
  const v = (value ?? {}) as Record<string, unknown>;
  const name = typeof v.name === 'string' ? v.name : undefined;
  return name ? `${cmdId} (${name})` : cmdId;
}

const isProviderId = (p: string): p is ProviderId => Object.hasOwn(PROVIDERS, p);

const isEmptyAssistantTurn = (m: ChatMessage) => m.role === 'assistant' && !m.text.trim() && !(m.traces?.length ?? 0);

export interface AssistantSessionBaseOptions<P extends string = ProviderId> {
  registry: Registry;
  approvals: ApprovalStore;
  systemPrompt: () => string;
  /** One line appended to "Done: <title>." after an approved command ran; default: none. */
  summarize?: (value: unknown) => string;
  /** Builds the backend for a turn; the default is the in-browser Vercel AI SDK. */
  makeBackend?: (settings: AssistantSettings<P>, apiKey: string, tools: AssistantSession<P>['buildTools']) => ChatBackend;
}

/**
 * The key seam. By default a turn needs the user's key (`getKey`). A backend that has none
 * (a local agent CLI on a subscription, a scripted replay) declares `needsKey: false`: then
 * `getKey` is optional, `makeBackend` is required (the built-in one needs a key) and the
 * session's provider type `P` may be any string (`new AssistantSession<string>(...)`).
 */
export type AssistantKeyOptions<P extends string = ProviderId> =
  | { needsKey?: true; /** The user's key for a provider (the BYO-key seam). */ getKey: (provider: P) => Promise<string | null> }
  | { needsKey: false; getKey?: (provider: P) => Promise<string | null>; makeBackend: NonNullable<AssistantSessionBaseOptions<P>['makeBackend']> };

export type AssistantSessionOptions<P extends string = ProviderId> = AssistantSessionBaseOptions<P> & AssistantKeyOptions<P>;

export class AssistantSession<P extends string = ProviderId> extends EventTarget {
  private _messages: ChatMessage[] = [];
  private _pending: PendingApproval[] = [];
  private _busy = false;
  private _error: string | null = null;
  private abort: AbortController | null = null;

  constructor(private opts: AssistantSessionOptions<P>) {
    super();
  }

  get messages(): ReadonlyArray<ChatMessage> {
    return this._messages;
  }
  get pendingApprovals(): ReadonlyArray<PendingApproval> {
    return this._pending;
  }
  get busy(): boolean {
    return this._busy;
  }
  get error(): string | null {
    return this._error;
  }

  private emit(): void {
    this.dispatchEvent(new CustomEvent('change'));
  }

  /** The registry as model tools, every dispatch tagged with the assistant channel. */
  buildTools = (onDispatched: (cmd: AnyCommandRecord, result: unknown) => void) =>
    toAITools(this.opts.registry, { tiers: 'all', context: { channel: ASSISTANT_CHANNEL }, onDispatched });

  private toolNameToId(toolName: string): string {
    return toToolNameMap(this.opts.registry, { tiers: 'all' })[toolName] ?? toolName;
  }

  clear(): void {
    this._messages = [];
    this._pending = [];
    this._error = null;
    this.emit();
  }

  async send(text: string, settings: AssistantSettings<P>): Promise<void> {
    const trimmed = text.trim();
    if (!trimmed || this._busy) return;
    const needsKey = this.opts.needsKey !== false;
    if (!this.opts.makeBackend && !isProviderId(settings.provider)) {
      this._error = `Unknown provider '${settings.provider}': pass makeBackend for a backend that is not one of ${Object.keys(PROVIDERS).join(', ')}.`;
      this.emit();
      return;
    }
    const apiKey = (await this.opts.getKey?.(settings.provider)) ?? '';
    if (needsKey && !apiKey) {
      this._error = `No API key set for ${settings.provider}. Add one in the assistant settings.`;
      this.emit();
      return;
    }
    this._error = null;
    const assistantMsg: ChatMessage = { id: uid('a'), role: 'assistant', text: '', pending: true, traces: [] };
    this._messages = [...this._messages, { id: uid('u'), role: 'user', text: trimmed }, assistantMsg];
    this._busy = true;
    this.emit();

    const modelMessages: ModelMessage[] = this._messages
      .filter((m) => !m.pending && m.text.trim() !== '')
      .map((m) => ({ role: m.role, content: m.text }));
    this.abort = new AbortController();
    const makeBackend =
      this.opts.makeBackend ??
      ((s, key, buildTools) => {
        return createVercelChatBackend({ provider: s.provider as ProviderId, model: s.model, apiKey: key, buildTools });
      });
    try {
      await makeBackend(settings, apiKey, this.buildTools).runTurn(
        { system: this.opts.systemPrompt(), messages: modelMessages, signal: this.abort.signal },
        {
          onTextDelta: (delta) => {
            assistantMsg.text += delta;
            this.touch(assistantMsg);
          },
          onDispatch: (cmd, result) => this.handleDispatch(assistantMsg, cmd, result),
          onToolError: (toolName, error) =>
            this.pushTrace(assistantMsg, {
              id: uid('t'),
              command: this.toolNameToId(toolName),
              ok: false,
              detail: error instanceof Error ? error.message : String(error),
            }),
          onError: (e) => {
            this._error = e.message;
            this.emit();
          },
        },
      );
    } catch (e) {
      this._error = e instanceof Error ? e.message : String(e);
    } finally {
      assistantMsg.pending = false;
      this._busy = false;
      this.abort = null;
      if (isEmptyAssistantTurn(assistantMsg)) {
        this._messages = this._messages.filter((m) => m.id !== assistantMsg.id);
        this.emit();
      } else {
        this.touch(assistantMsg);
      }
    }
  }

  private touch(msg: ChatMessage): void {
    this._messages = this._messages.map((m) => (m.id === msg.id ? { ...msg } : m));
    this.emit();
  }

  private handleDispatch(assistantMsg: ChatMessage, cmd: AnyCommandRecord, result: unknown): void {
    const r = result as LooseResult;
    if (!r.ok && r.error?.code === CONFIRMATION_REQUIRED) {
      const details = (r.error.details ?? {}) as { command?: string; params?: unknown };
      const command = details.command ?? cmd.id;
      const key = JSON.stringify([command, details.params ?? null]);
      if (!this._pending.some((p) => JSON.stringify([p.command, p.params ?? null]) === key)) {
        this._pending = [...this._pending, { id: uid('p'), command, params: details.params, title: cmd.title ?? command }];
      }
    }
    this.pushTrace(assistantMsg, {
      id: uid('t'),
      command: cmd.id,
      ok: r.ok,
      detail: r.ok
        ? describeOk(cmd.id, r.value)
        : r.error?.code === CONFIRMATION_REQUIRED
          ? 'waiting for your approval'
          : (r.error?.message ?? 'error'),
    });
  }

  private pushTrace(assistantMsg: ChatMessage, trace: ToolTrace): void {
    assistantMsg.traces = [...(assistantMsg.traces ?? []), trace];
    this.touch(assistantMsg);
  }

  /** Approve a pending command: the UI mints a one-use token and re-dispatches. */
  async approve(id: string): Promise<unknown> {
    const p = this._pending.find((x) => x.id === id);
    if (!p) return undefined;
    this._pending = this._pending.filter((x) => x.id !== id);
    this.emit();
    const token = this.opts.approvals.approve({ command: p.command, params: p.params });
    const result = (await this.opts.registry.dispatch(p.command, p.params, {
      channel: ASSISTANT_CHANNEL,
      approvalToken: token,
    })) as LooseResult;
    const text = result.ok
      ? `Done: ${p.title}.${this.opts.summarize?.(result.value) ?? ''}`
      : `Couldn't complete "${p.title}": ${result.error?.message ?? 'failed'}`;
    this._messages = [...this._messages, { id: uid('a'), role: 'assistant', text }];
    this.emit();
    return result;
  }

  deny(id: string): void {
    const p = this._pending.find((x) => x.id === id);
    if (!p) return;
    this._pending = this._pending.filter((x) => x.id !== id);
    this._messages = [...this._messages, { id: uid('a'), role: 'assistant', text: `Cancelled: ${p.title}.` }];
    this.emit();
  }

  stop(): void {
    this.abort?.abort();
  }
}
