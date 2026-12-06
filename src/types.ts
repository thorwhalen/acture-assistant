/**
 * The assistant's data model: chat messages, the tool-call trace shown inline, pending
 * approvals, and its settings. React-free so the runtime and tests import it in Node.
 */

export type ProviderId = 'anthropic' | 'openai' | 'google';

/** The assistant's user-facing settings (keys are kept apart, in the key store). */
export interface AssistantSettings {
  /** A built-in provider, or any string for a backend that brings its own (`needsKey: false`). */
  provider: ProviderId | (string & {});
  model: string;
}

export const DEFAULT_ASSISTANT_SETTINGS: AssistantSettings = {
  provider: 'anthropic',
  model: 'claude-sonnet-5-5',
};

export type ChatRole = 'user' | 'assistant';

/** One command the assistant dispatched during a turn. */
export interface ToolTrace {
  id: string;
  command: string;
  ok: boolean;
  detail: string;
}

export interface ChatMessage {
  id: string;
  role: ChatRole;
  text: string;
  traces?: ToolTrace[];
  pending?: boolean;
}

/** A gated command the assistant proposed, waiting for the person's approval. */
export interface PendingApproval {
  id: string;
  command: string;
  params: unknown;
  title: string;
}
