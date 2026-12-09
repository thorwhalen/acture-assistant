/** The real AI SDK loop with a mock model: what it returns is what the history settles. */
import { describe, expect, it } from 'vitest';
import { z } from 'zod';
import { createRegistry, defineCommand, ok, type Registry } from 'acture';
import { MockLanguageModelV4, simulateReadableStream } from 'ai/test';
import { AssistantSession, createApprovalStore, installGate, PROVIDERS, type Risk } from '../src';

const usage = { inputTokens: { total: 1 }, outputTokens: { total: 1 } };
const stream = (chunks: unknown[], reason: string) => ({
  stream: simulateReadableStream({
    chunks: [{ type: 'stream-start', warnings: [] }, ...chunks, { type: 'finish', usage, finishReason: { unified: reason } }] as never[],
  }),
});

describe('the Vercel backend', () => {
  it('remembers a command that ran in a turn the user then stopped', async () => {
    const registry = createRegistry() as Registry;
    let session!: AssistantSession;
    let runs = 0;
    registry.register(defineCommand({ id: 'app.write', title: 'Write', params: z.object({}), execute: async () => ok(++runs) }) as never);
    const model = new MockLanguageModelV4({
      doStream: (async () => {
        if (model.doStreamCalls.length === 2) session.stop();
        return model.doStreamCalls.length === 1
          ? stream([{ type: 'tool-call', toolCallId: 'c1', toolName: 'app_write', input: '{}' }], 'tool-calls')
          : stream([], 'stop');
      }) as never,
    });
    const real = PROVIDERS.anthropic.createModel;
    PROVIDERS.anthropic.createModel = async () => model as never;
    try {
      session = new AssistantSession({ registry, approvals: createApprovalStore(), getKey: async () => 'k', systemPrompt: () => 's' });
      const settings = { provider: 'anthropic' as const, model: 'm' };
      await session.send('write', settings);
      await session.send('what happened?', settings);
      expect(runs).toBe(1);
      const prompt = model.doStreamCalls.at(-1)!.prompt;
      expect(prompt.map((m) => m.role)).toEqual(['system', 'user', 'assistant', 'tool', 'assistant', 'user']);
      expect(JSON.stringify(prompt[4])).toContain('Commands that had run: app.write');
    } finally {
      PROVIDERS.anthropic.createModel = real;
    }
  });

  it('carries the tool call and the approved result into the next turn', async () => {
    const registry = createRegistry() as Registry;
    registry.register(defineCommand({ id: 'app.deploy', title: 'Deploy', params: z.object({ name: z.string() }), execute: async () => ok('live') }) as never);
    const approvals = createApprovalStore();
    installGate(registry, { risk: new Map<string, Risk>([['app.deploy', 'external']]), approvals });

    const text = (t: string) => stream([{ type: 'text-start', id: 't' }, { type: 'text-delta', id: 't', delta: t }, { type: 'text-end', id: 't' }], 'stop');
    const model = new MockLanguageModelV4({
      doStream: [
        stream([{ type: 'tool-call', toolCallId: 'c1', toolName: 'app_deploy', input: '{"name":"a"}' }], 'tool-calls'),
        text('Waiting for you.'),
        text('Done already.'),
      ] as never,
    });
    const real = PROVIDERS.anthropic.createModel;
    PROVIDERS.anthropic.createModel = async () => model as never;
    try {
      const session = new AssistantSession({ registry, approvals, getKey: async () => 'k', systemPrompt: () => 's' });
      const settings = { provider: 'anthropic' as const, model: 'm' };
      await session.send('ship a', settings);
      expect(session.error).toBeNull();
      await session.approve(session.pendingApprovals[0]!.id);
      await session.send('is it live?', settings);

      const prompt = model.doStreamCalls.at(-1)!.prompt;
      expect(prompt.map((m) => m.role)).toEqual(['system', 'user', 'assistant', 'tool', 'assistant', 'user']);
      expect(JSON.stringify(prompt[3])).toContain('"approvedByUser":true');
      expect(JSON.stringify(prompt)).not.toContain('confirmation_required');
    } finally {
      PROVIDERS.anthropic.createModel = real;
    }
  });
});
