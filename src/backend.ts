/**
 * The model-call seam. `ChatBackend.runTurn` runs one assistant turn; the default runs the
 * Vercel AI SDK in the browser with the user's key. A server-side backend (a metered
 * proxy, for people without a key) implements the same interface; tests inject a script.
 */
import { streamText, isStepCount, type ModelMessage, type Tool } from 'ai';
import type { AnyCommandRecord } from 'acture';
import { PROVIDERS } from './providers';
import type { ProviderId } from './types';

export interface AssistantTurnInput {
  system: string;
  messages: ModelMessage[];
  signal?: AbortSignal;
}

export interface AssistantTurnCallbacks {
  onTextDelta(delta: string): void;
  onDispatch(command: AnyCommandRecord, result: unknown): void;
  /** A call that never reached the registry (unknown tool, arguments the schema rejects). */
  onToolError(toolName: string, error: unknown): void;
  onError(error: Error): void;
}

export interface AssistantTurnResult {
  /** The messages the turn produced (text, tool calls, tool results), for the next turn's history. */
  responseMessages?: ModelMessage[];
}

export interface ChatBackend {
  /** A backend that returns nothing keeps only the turn's text in the history. */
  runTurn(input: AssistantTurnInput, callbacks: AssistantTurnCallbacks): Promise<AssistantTurnResult | void>;
}

/** Enough steps for "list, create, theme, build, plan" and a reply. */
export const DFLT_MAX_STEPS = 12;

export type ToolBuilder = (onDispatched: (command: AnyCommandRecord, result: unknown) => void) => Record<string, Tool>;

const toError = (e: unknown): Error => (e instanceof Error ? e : new Error(String(e)));

export function createVercelChatBackend(opts: {
  provider: ProviderId;
  model: string;
  apiKey: string;
  buildTools: ToolBuilder;
  maxSteps?: number;
}): ChatBackend {
  return {
    async runTurn(input, callbacks) {
      const model = await PROVIDERS[opts.provider].createModel(opts.apiKey, opts.model);
      const finished: ModelMessage[] = [];
      const result = streamText({
        onStepFinish: (step) => void finished.push(...step.response.messages),
        model,
        system: input.system,
        messages: input.messages,
        tools: opts.buildTools(callbacks.onDispatch),
        stopWhen: isStepCount(opts.maxSteps ?? DFLT_MAX_STEPS),
        abortSignal: input.signal,
      });
      for await (const part of result.stream) {
        if (part.type === 'text-delta') callbacks.onTextDelta(part.text);
        else if (part.type === 'tool-error') callbacks.onToolError(part.toolName, part.error);
        else if (part.type === 'error') callbacks.onError(toError(part.error));
      }
      // An aborted or failed turn rejects: the steps that did finish still happened.
      try {
        return { responseMessages: await result.responseMessages };
      } catch {
        return { responseMessages: finished };
      }
    },
  };
}
