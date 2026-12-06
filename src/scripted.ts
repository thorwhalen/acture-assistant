/**
 * A backend that plays a script instead of calling a model: no key, no provider, no spend.
 * It serves tests of an assistant UI and evaluation baselines ("what does the transcript
 * look like when the model does exactly this?"). Calls go through the registry on the
 * assistant channel, so the confirmation gate behaves as it does for a real model. Differences
 * from a model: arguments are not validated before dispatch (a bad input comes back as a failed
 * result through `onDispatch`, not `onToolError`), and the turn counter belongs to the returned
 * factory, so use one factory per session and note that `session.clear()` does not reset it.
 */
import type { Registry } from 'acture';
import { ASSISTANT_CHANNEL } from './gate';
import type { ChatBackend } from './backend';

/** One scripted step: a tool call (by command id) or some text. */
export type ScriptStep = { call: string; input?: unknown } | { text: string };

/** A fixed script, or a function of the turn number (0 for the first turn). */
export type Script = readonly ScriptStep[] | ((turn: number) => readonly ScriptStep[]);

/**
 * Returns a `makeBackend` for `AssistantSession` (pair it with `needsKey: false`). Each
 * `send` plays the script once; the turn counter lives in the returned factory.
 */
export function createScriptedBackend(registry: Registry, script: Script): () => ChatBackend {
  let turn = 0;
  return () => ({
    async runTurn(input, callbacks) {
      const steps = typeof script === 'function' ? script(turn) : script;
      turn += 1;
      for (const step of steps) {
        if (input.signal?.aborted) return;
        if ('text' in step) {
          callbacks.onTextDelta(step.text);
          continue;
        }
        const command = registry.get(step.call);
        if (!command) {
          callbacks.onToolError(step.call, new Error(`no command '${step.call}'`));
          continue;
        }
        callbacks.onDispatch(command, await registry.dispatch(step.call, step.input ?? {}, { channel: ASSISTANT_CHANNEL }));
      }
    },
  });
}
