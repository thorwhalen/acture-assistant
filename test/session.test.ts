import { describe, expect, it } from 'vitest';
import { z } from 'zod';
import { createRegistry, defineCommand, ok, type Registry } from 'acture';
import { AssistantSession, createApprovalStore, createScriptedBackend, installGate, CONFIRMATION_REQUIRED, type ChatBackend, type Risk } from '../src';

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

describe('a backend without a key', () => {
  function keyless(script: Parameters<typeof createScriptedBackend>[1], gated = false) {
    const { registry, risk, calls } = makeRegistry();
    const approvals = createApprovalStore();
    if (gated) installGate(registry, { risk, approvals });
    const session = new AssistantSession<string>({
      registry,
      approvals,
      needsKey: false,
      systemPrompt: () => '',
      makeBackend: createScriptedBackend(registry, script),
    });
    return { session, calls };
  }
  const settings = { provider: 'local-cli', model: 'm' };

  it('runs a scripted turn with no getKey and a custom provider', async () => {
    const { session, calls } = keyless([{ call: 'app.create', input: { name: 'x' } }, { text: 'done' }]);
    await session.send('go', settings);
    expect(session.error).toBeNull();
    expect(calls).toEqual([['app.create', { name: 'x' }]]);
    const reply = session.messages.at(-1)!;
    expect(reply.text).toBe('done');
    expect(reply.traces?.[0]).toMatchObject({ command: 'app.create', ok: true });
  });

  it('reports an unknown command as a failed trace, and passes the turn number to a script function', async () => {
    const { session } = keyless((turn) => (turn === 0 ? [{ call: 'nope.cmd' }] : [{ text: `turn ${turn}` }]));
    await session.send('one', settings);
    expect(session.messages.at(-1)?.traces?.[0]).toMatchObject({ command: 'nope.cmd', ok: false, detail: "no command 'nope.cmd'" });
    await session.send('two', settings);
    expect(session.messages.at(-1)?.text).toBe('turn 1');
  });

  it('still routes a gated call to an approval', async () => {
    const { session, calls } = keyless([{ call: 'app.deploy', input: { name: 'a' } }], true);
    await session.send('ship', settings);
    expect(calls).toEqual([]);
    expect(session.pendingApprovals).toHaveLength(1);
    await session.approve(session.pendingApprovals[0]!.id);
    expect(calls.map((c) => c[0])).toEqual(['app.deploy']);
  });

  it('says so for a provider that is not built in when there is no makeBackend', async () => {
    const { registry } = makeRegistry();
    // The type system requires makeBackend with needsKey: false; a JS caller could still omit it.
    const session = new AssistantSession<string>({ registry, approvals: createApprovalStore(), getKey: async () => null, systemPrompt: () => '' });
    await session.send('hi', settings);
    expect(session.error).toMatch(/Unknown provider 'local-cli'/);
  });

  it('stops playing a script when the turn is aborted', async () => {
    const { registry, calls } = makeRegistry();
    const approvals = createApprovalStore();
    let session!: AssistantSession<string>;
    registry.register(
      defineCommand({ id: 'app.stop', title: 'stop', params: z.object({}), async execute() { session.stop(); return ok({}); } }) as never,
    );
    session = new AssistantSession<string>({
      registry,
      approvals,
      needsKey: false,
      systemPrompt: () => '',
      makeBackend: createScriptedBackend(registry, [{ call: 'app.stop' }, { call: 'app.create', input: { name: 'late' } }]),
    });
    await session.send('go', settings);
    expect(calls).toEqual([]);
  });

  it('keeps an existing keyed session typed as before', () => {
    const { registry } = makeRegistry();
    const getKey = async (_p: 'anthropic' | 'openai' | 'google') => 'k';
    new AssistantSession({ registry, approvals: createApprovalStore(), getKey, systemPrompt: () => '' });
  });
});
