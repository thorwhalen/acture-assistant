import { describe, expect, it } from 'vitest';
import { z } from 'zod';
import { createRegistry, defineCommand, ok, type Registry } from 'acture';
import { AssistantSession, createApprovalStore, installGate, CONFIRMATION_REQUIRED, type ChatBackend, type Risk } from '../src';

function makeRegistry() {
  const calls: Array<[string, unknown]> = [];
  const registry = createRegistry() as Registry;
  const risk = new Map<string, Risk>();
  const add = (id: string, r: Risk) => {
    risk.set(id, r);
    registry.register(
      defineCommand({
        id,
        title: id,
        params: z.object({ name: z.string().optional() }),
        async execute(params: unknown) {
          calls.push([id, params]);
          return ok({ name: (params as { name?: string }).name });
        },
      }) as never,
    );
  };
  add('app.create', 'write');
  add('app.deploy', 'external');
  return { registry, risk, calls };
}

describe('the confirmation gate', () => {
  it('stops risky assistant dispatches until the UI approves that exact call', async () => {
    const { registry, risk, calls } = makeRegistry();
    const approvals = createApprovalStore();
    installGate(registry, { risk, approvals });

    const asked = await registry.dispatch('app.deploy', { name: 'a' }, { channel: 'assistant' } as never);
    expect(asked.ok).toBe(false);
    if (!asked.ok) expect(asked.error.code).toBe(CONFIRMATION_REQUIRED);
    expect(calls).toEqual([]);

    expect((await registry.dispatch('app.deploy', { name: 'a' }, { channel: 'ui' } as never)).ok).toBe(true);
    calls.length = 0;

    const token = approvals.approve({ command: 'app.deploy', params: { name: 'a' } });
    const other = await registry.dispatch('app.deploy', { name: 'b' }, { channel: 'assistant', approvalToken: token } as never);
    expect(other.ok).toBe(false); // bound to its params
    const run = await registry.dispatch('app.deploy', { name: 'a' }, { channel: 'assistant', approvalToken: token } as never);
    expect(run.ok).toBe(true);
    const replay = await registry.dispatch('app.deploy', { name: 'a' }, { channel: 'assistant', approvalToken: token } as never);
    expect(replay.ok).toBe(false); // one use
  });
});

describe('the assistant session', () => {
  it('turns a gated tool call into an approval, and runs it only on approve', async () => {
    const { registry, risk, calls } = makeRegistry();
    const approvals = createApprovalStore();
    installGate(registry, { risk, approvals });

    const makeBackend = (_s: unknown, _k: string, buildTools: AssistantSession['buildTools']): ChatBackend => ({
      async runTurn(_input, cb) {
        const tools = buildTools(cb.onDispatch);
        const exec = (name: string, args: unknown) =>
          (tools[name] as unknown as { execute: (a: unknown, o: unknown) => Promise<unknown> }).execute(args, {
            toolCallId: name,
            messages: [],
          });
        await exec('app_create', { name: 'demo' });
        await exec('app_deploy', { name: 'demo' });
        cb.onTextDelta('Created demo; the deploy needs your approval.');
      },
    });
    const session = new AssistantSession({
      registry,
      approvals,
      getKey: async () => 'test-key',
      systemPrompt: () => 'test',
      summarize: () => ' ok',
      makeBackend,
    });
    await session.send('make demo and ship it', { provider: 'anthropic', model: 'm' });
    expect(calls.map((c) => c[0])).toEqual(['app.create']);
    expect(session.pendingApprovals).toHaveLength(1);
    const p = session.pendingApprovals[0]!;
    expect(p.command).toBe('app.deploy');

    await session.approve(p.id);
    expect(calls.map((c) => c[0])).toEqual(['app.create', 'app.deploy']);
    expect(session.messages.at(-1)?.text).toBe('Done: app.deploy. ok');
  });

  it('asks for a key before calling a model', async () => {
    const { registry } = makeRegistry();
    const session = new AssistantSession({
      registry,
      approvals: createApprovalStore(),
      getKey: async () => null,
      systemPrompt: () => '',
    });
    await session.send('hi', { provider: 'openai', model: 'm' });
    expect(session.error).toMatch(/No API key/);
    expect(session.messages).toHaveLength(0);
  });
});
