/**
 * `ask.user`: a command the model calls to put a question to the person in the middle of a
 * turn. It lives in a registry of its own, not the app's: it is not a command of the app
 * (no palette entry, no gate), and only a UI that renders `pendingQuestions` can answer it.
 */
import { createRegistry, defineCommand, err, ok, type Registry } from 'acture';
import { z } from 'zod';

export const ASK_USER_ID = 'ask.user';

/** A question waiting for the person's answer. */
export interface PendingQuestion {
  id: string;
  question: string;
  /** Suggested answers; the person may also type another. */
  options: string[];
}

/** Why a question got no answer. */
export type Unanswered = 'declined' | 'stopped';

export type AskUser = (question: string, options: string[]) => Promise<{ answer: string } | { unanswered: Unanswered }>;

export function createAskRegistry(ask: AskUser): Registry {
  const registry = createRegistry() as Registry;
  registry.register(
    defineCommand({
      id: ASK_USER_ID,
      title: 'Ask the user',
      description:
        'Ask the user one question and wait for the answer. Use it when you need a decision or a missing value to go on; do not use it to ask permission for a command.',
      params: z.object({ question: z.string().min(1), options: z.array(z.string()).optional() }),
      async execute({ question, options }: { question: string; options?: string[] }) {
        const reply = await ask(question, options ?? []);
        if ('answer' in reply) return ok({ answer: reply.answer });
        return err(reply.unanswered, reply.unanswered === 'declined' ? 'The user declined to answer.' : 'The turn was stopped.');
      },
    }) as never,
  );
  return registry;
}
