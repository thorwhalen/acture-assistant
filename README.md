# acture-assistant

A bring-your-own-key assistant runtime for an [acture](https://github.com/thorwhalen/acture) command registry. It runs model turns in the browser, lets the model call your registry's commands, and makes `destructive` or `external` commands wait for the person's approval.

```ts
import { AssistantSession, createApprovalStore, installGate } from 'acture-assistant';

const approvals = createApprovalStore();
installGate(registry, { risk, approvals });      // risk: Map<commandId, 'read'|'write'|'destructive'|'external'>

const session = new AssistantSession({
  registry,
  approvals,
  getKey: async (provider) => myKeyStore.get(provider),   // the key seam; byok's store fits here
  systemPrompt: () => 'You help the user manage their apps.',
});
await session.send('create demo and deploy it', { provider: 'anthropic', model: 'claude-sonnet-5-5' });
session.pendingApprovals;                         // the gated calls the model proposed
await session.approve(session.pendingApprovals[0].id);  // the UI mints a one-use, params-bound token
```

The session is an `EventTarget` (`change` events), React-free, and knows no app.

## What the model remembers

`messages` is what you show. Beside it the session keeps what the model is sent: each turn's tool calls and results, with pictures replaced by a line saying they were seen. When the person approves or denies a gated call, its `confirmation_required` result becomes the real outcome, so the model does not ask again. A custom `ChatBackend` keeps this by returning `{ responseMessages }` from `runTurn`; without it only the text is remembered. Nothing trims the history: `clear()` empties it.

## Questions to the person

With `askUser: true` the model gets an `ask_user` tool. A call shows up in `session.pendingQuestions` (`{ id, question, options }`) while the turn waits; `answer(id, text)` returns it to the model, `dismiss(id)` declines, and `stop()` ends them all. Turn it on only with a UI that renders the questions.

## Seams (one option each, each with a working default)

| Option | Default |
|---|---|
| `registry` | required: the acture registry the model's tools come from |
| `approvals` | required: `createApprovalStore()` (one-use tokens bound to `{command, params}`) |
| `getKey(provider)` | required unless `needsKey: false` (a backend with no key: a local agent CLI, a scripted replay; `makeBackend` is then required and `new AssistantSession<string>` lets `settings.provider` be any string): where the user's key lives (any store; [byok](https://github.com/addaix/byok) is the intended one) |
| `systemPrompt()` | required |
| `makeBackend(settings, key, buildTools)` | the Vercel AI SDK in the browser (`createVercelChatBackend`); a metered server proxy implements `ChatBackend`; `createScriptedBackend(registry, script)` replays a script of command calls and text for tests, with no model and no key |
| `askUser` | off: see above |
| `summarize(value)` | none: one line appended to "Done: …" after an approved command |

Providers (Anthropic, OpenAI, Google) are optional peer dependencies, loaded lazily; install the `@ai-sdk/*` packages you use.

## Why a package of its own

acture ships the registry and `toAITools` but deliberately no turn loop, so the runtime has no home in it. byok owns keys, settings and the model call, not a tool-calling turn over a registry. This package is the part in between, and takes keys from either.

## Develop

`npm run ci-local` runs typecheck, tests and the build.
