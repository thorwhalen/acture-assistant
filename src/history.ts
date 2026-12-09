/**
 * The model-side history: what is sent to the model as the conversation so far, kept
 * beside the display transcript. It holds each turn's tool calls and results, so the next
 * turn knows what was read and done. Pure functions over `ModelMessage[]`.
 */
import type { ModelMessage } from 'ai';
import { CONFIRMATION_REQUIRED, proposalKey } from './gate';

type Part = Record<string, unknown>;

const pictureNote = (n: number) =>
  `(${n} ${n === 1 ? 'picture' : 'pictures'} seen in that turn, not sent again; ask for them again if needed)`;

const isPicture = (p: Part) =>
  p.type === 'image-data' || p.type === 'image-url' || ((p.type === 'file' || p.type === 'file-data') && String(p.mediaType).startsWith('image'));

/** A copy of a tool output without its pictures: content parts, or `media` in a command's JSON value. */
function withoutPictures(output: Part): Part {
  if (output.type === 'content' && Array.isArray(output.value)) {
    const parts = output.value as Part[];
    const kept = parts.filter((p) => !isPicture(p));
    if (kept.length === parts.length) return output;
    return { ...output, value: [...kept, { type: 'text', text: pictureNote(parts.length - kept.length) }] };
  }
  const result = output.value as { value?: { media?: unknown } } | undefined;
  const media = result?.value?.media;
  if (output.type !== 'json' || !Array.isArray(media) || media.length === 0) return output;
  return { ...output, value: { ...result, value: { ...result!.value, media: pictureNote(media.length) } } };
}

function mapToolResults(messages: readonly ModelMessage[], f: (part: Part) => Part): ModelMessage[] {
  return messages.map((m) =>
    Array.isArray(m.content)
      ? ({ ...m, content: (m.content as unknown as Part[]).map((p) => (p.type === 'tool-result' ? f(p) : p)) } as unknown as ModelMessage)
      : m,
  );
}

/** The messages with every picture in a tool result replaced by a line saying it was seen. */
export function stripPictures(messages: readonly ModelMessage[]): ModelMessage[] {
  return mapToolResults(messages, (p) => ({ ...p, output: withoutPictures(p.output as Part) }));
}

const DUPLICATE = {
  ok: false,
  error: { code: 'duplicate_call', message: 'The same call as an earlier one; the user was asked once.' },
};

/**
 * Put `outcome` where the gate answered `confirmation_required` for this proposal (a
 * {@link proposalKey}), so the model sees what became of the call it made. A call made
 * more than once gets the outcome once: it ran once. `found` is false when no such result
 * is in the history (a backend that returns no response messages).
 */
export function settleProposal(
  messages: readonly ModelMessage[],
  key: string,
  outcome: unknown,
): { messages: ModelMessage[]; found: boolean } {
  let found = false;
  const next = mapToolResults(messages, (p) => {
    const output = p.output as { value?: { error?: { code?: string; details?: { command?: string; params?: unknown } } } };
    const error = output?.value?.error;
    if (error?.code !== CONFIRMATION_REQUIRED || !error.details?.command) return p;
    if (proposalKey(error.details.command, error.details.params) !== key) return p;
    const value = found ? DUPLICATE : outcome;
    found = true;
    return { ...p, output: withoutPictures({ type: 'json', value }) };
  });
  return { messages: next, found };
}
