import { describe, expect, it } from 'vitest';
import { z } from 'zod';
import { createRegistry, defineCommand, ok, type Registry } from 'acture';
import type { ModelMessage } from 'ai';
import {
  AssistantSession,
  createApprovalStore,
  installGate,
  proposalKey,
  stripPictures,
  type AssistantTurnCallbacks,
  type AssistantTurnInput,
  type ChatBackend,
  type Risk,
} from '../src';
import { settleProposal } from '../src/history';

type Tools = ReturnType<AssistantSession<string>['buildTools']>;
type Turn = (call: (name: string, args: unknown) => Promise<unknown>, input: AssistantTurnInput, cb: AssistantTurnCallbacks) => Promise<void>;

const settings = { provider: 'fake', model: 'm' };

/** A session over a backend that behaves like the SDK: it returns the tool calls and results as messages. */
function setup(turns: Turn[], { askUser = false } = {}) {
  const registry = createRegistry() as Registry;
  const risk = new Map<string, Risk>([['app.deploy', 'external'], ['app.read', 'read']]);
  for (const id of risk.keys())
    registry.register(
      defineCommand({ id, title: id, params: z.object({ name: z.string().optional() }), execute: async () => ok({ done: id }) }) as never,
    );
  const approvals = createApprovalStore();
  installGate(registry, { risk, approvals });
  const sent: ModelMessage[][] = [];
  let n = 0;
  const makeBackend = (_s: unknown, _k: string, buildTools: (d: AssistantTurnCallbacks['onDispatch']) => Tools): ChatBackend => ({
    async runTurn(input, cb) {
      sent.push(input.messages);
      const tools = buildTools(cb.onDispatch);
      const produced: ModelMessage[] = [];
      const turn = turns[n++];
      await turn?.(
        async (name, args) => {
          const toolCallId = `${name}-${produced.length}`;
          const value = await (tools[name] as unknown as { execute: (a: unknown, o: unknown) => Promise<unknown> }).execute(args, { toolCallId, messages: [] });
          produced.push(
            { role: 'assistant', content: [{ type: 'tool-call', toolCallId, toolName: name, input: args }] },
            { role: 'tool', content: [{ type: 'tool-result', toolCallId, toolName: name, output: { type: 'json', value: value as never } }] },
          );
          return value;
        },
        input,
        cb,
      );
      return { responseMessages: produced };
    },
  });
  const session = new AssistantSession<string>({ registry, approvals, needsKey: false, systemPrompt: () => '', makeBackend, askUser });
  const outputs = (messages: ModelMessage[]) =>
    messages.flatMap((m) => (m.role === 'tool' ? (m.content as unknown as { output: { value: unknown } }[]).map((p) => p.output.value) : []));
  return { session, sent, outputs };
}

describe('history across turns', () => {
  it('sends the earlier tool calls and results, and clear() forgets them', async () => {
    const { session, sent, outputs } = setup([(call) => call('app_read', {}).then(() => {})]);
    await session.send('read', settings);
    await session.send('again', settings);
    expect(sent[1]!.map((m) => m.role)).toEqual(['user', 'assistant', 'tool', 'user']);
    expect(outputs(sent[1]!)).toEqual([{ ok: true, value: { done: 'app.read' } }]);
    session.clear();
    await session.send('fresh', settings);
    expect(sent[2]).toEqual([{ role: 'user', content: 'fresh' }]);
  });

  it.each([
    ['approve', { ok: true, value: { done: 'app.deploy' }, approvedByUser: true }],
    ['deny', { ok: false, error: { code: 'denied_by_user' } }],
  ] as const)('replaces the gate’s answer after %s', async (verb, expected) => {
    const { session, sent, outputs } = setup([(call) => call('app_deploy', { name: 'a' }).then(() => {})]);
    await session.send('ship', settings);
    await session[verb](session.pendingApprovals[0]!.id);
    await session.send('and now?', settings);
    expect(outputs(sent[1]!)).toMatchObject([expected]);
    expect(sent[1]).toHaveLength(4); // no extra line: the result itself says what happened
  });

  it('settles an approval made while the turn is still running', async () => {
    const t = setup([
      async (call) => {
        await call('app_deploy', { name: 'a' });
        await t.session.approve(t.session.pendingApprovals[0]!.id);
      },
    ]);
    await t.session.send('ship', settings);
    await t.session.send('next', settings);
    expect(t.outputs(t.sent[1]!)).toMatchObject([{ ok: true, approvedByUser: true }]);
  });

  it('keeps the text when a backend returns no messages, and notes an approval as a line', async () => {
    const registry = createRegistry() as Registry;
    registry.register(defineCommand({ id: 'app.deploy', title: 'Deploy', params: z.object({}), execute: async () => ok(1) }) as never);
    const approvals = createApprovalStore();
    installGate(registry, { risk: new Map(), approvals });
    const sent: ModelMessage[][] = [];
    const session = new AssistantSession<string>({
      registry,
      approvals,
      needsKey: false,
      systemPrompt: () => '',
      makeBackend: () => ({
        async runTurn(input, cb) {
          sent.push(input.messages);
          if (sent.length > 1) return;
          cb.onDispatch(registry.get('app.deploy')!, await registry.dispatch('app.deploy', {}, { channel: 'assistant' } as never));
          cb.onTextDelta('hi');
        },
      }),
    });
    await session.send('hello', settings);
    await session.approve(session.pendingApprovals[0]!.id);
    await session.send('more', settings);
    expect(sent[1]!.map((m) => m.content)).toEqual(['hello', 'hi', 'Done: Deploy.', 'more']);
  });

  it('answers a call made twice once, whatever the key order, and keeps its pictures out', async () => {
    const t = setup([
      async (call) => {
        await call('app_deploy', { name: 'a' });
        await call('app_deploy', { name: 'a' });
      },
    ]);
    await t.session.send('ship', settings);
    expect(t.session.pendingApprovals).toHaveLength(1);
    await t.session.approve(t.session.pendingApprovals[0]!.id);
    await t.session.send('next', settings);
    expect(t.outputs(t.sent[1]!)).toMatchObject([{ approvedByUser: true }, { error: { code: 'duplicate_call' } }]);

    const gated = { ok: false, error: { code: 'confirmation_required', details: { command: 'c', params: { b: 2, a: 1 } } } };
    const messages = [{ role: 'tool', content: [{ type: 'tool-result', toolCallId: '1', toolName: 'c', output: { type: 'json', value: gated } }] }] as unknown as ModelMessage[];
    const settled = settleProposal(messages, proposalKey('c', { a: 1, b: 2 }), { ok: true, value: { media: [{ data: 'AAA' }] } });
    expect(settled.found).toBe(true);
    expect(JSON.stringify(settled.messages)).not.toContain('AAA');
  });

  it('leaves nothing behind when cleared while an approved command runs', async () => {
    const t = setup([(call) => call('app_deploy', { name: 'a' }).then(() => {})]);
    await t.session.send('ship', settings);
    const approving = t.session.approve(t.session.pendingApprovals[0]!.id);
    t.session.clear();
    await approving;
    expect(t.session.messages).toEqual([]);
    await t.session.send('fresh', settings);
    expect(t.sent[1]).toEqual([{ role: 'user', content: 'fresh' }]);
  });

  it('replaces pictures with a line, in content parts and in a command’s media', () => {
    const messages = [
      {
        role: 'tool',
        content: [
          { type: 'tool-result', toolCallId: '1', toolName: 'a', output: { type: 'content', value: [{ type: 'text', text: 't' }, { type: 'file', mediaType: 'image/jpeg', data: { type: 'data', data: 'AAA' } }] } },
          { type: 'tool-result', toolCallId: '2', toolName: 'b', output: { type: 'json', value: { ok: true, value: { n: 1, media: [{ data: 'BBB', mediaType: 'image/png' }] } } } },
        ],
      },
    ] as unknown as ModelMessage[];
    const text = JSON.stringify(stripPictures(messages));
    expect(text).not.toMatch(/AAA|BBB/);
    expect(text.match(/1 picture seen/g)).toHaveLength(2);
    expect(JSON.stringify(messages)).toContain('AAA'); // the input is not changed
  });
});

describe('ask_user', () => {
  const until = async (test: () => boolean) => {
    while (!test()) await new Promise((r) => setTimeout(r, 1));
  };
  const ask: Turn = (call) => call('ask_user', { question: 'Which base?', options: ['a', 'b'] }).then(() => {});

  it('is offered only when asked for', () => {
    expect(Object.keys(setup([]).session.buildTools(() => {}))).not.toContain('ask_user');
    expect(Object.keys(setup([], { askUser: true }).session.buildTools(() => {}))).toContain('ask_user');
  });

  it.each([
    ['answer', { ok: true, value: { answer: 'b' } }],
    ['dismiss', { ok: false, error: { code: 'declined' } }],
    ['stop', { ok: false, error: { code: 'stopped' } }],
  ] as const)('waits for the person: %s', async (verb, expected) => {
    const t = setup([ask], { askUser: true });
    const turn = t.session.send('go', settings);
    await until(() => t.session.pendingQuestions.length === 1);
    const [q] = t.session.pendingQuestions;
    expect(q).toMatchObject({ question: 'Which base?', options: ['a', 'b'] });
    if (verb === 'answer') t.session.answer(q!.id, 'b');
    else if (verb === 'dismiss') t.session.dismiss(q!.id);
    else t.session.stop();
    await turn;
    expect(t.session.pendingQuestions).toEqual([]);
    await t.session.send('next', settings);
    expect(t.outputs(t.sent[1]!)).toMatchObject([expected]);
  });
});

describe('the stopped-turn line', () => {
  it('names the commands that ran, not the questions asked', async () => {
    let session!: AssistantSession<string>;
    const t = setup(
      [
        async (call) => {
          await call('app_read', {});
          const asked = call('ask_user', { question: 'Which?' });
          session.answer(session.pendingQuestions[0]!.id, 'a');
          await asked;
          session.stop();
        },
      ],
      { askUser: true },
    );
    session = t.session;
    await session.send('go', settings);
    await session.send('again', settings);
    const line = t.sent.at(-1)!.map((m) => (typeof m.content === 'string' ? m.content : '')).find((c) => c.startsWith('(Stopped'));
    expect(line).toBe('(Stopped by the user. Commands that had run: app.read.)');
  });
});
