/**
 * acture-assistant: a bring-your-own-key assistant runtime for an acture command registry.
 *
 * `AssistantSession` owns the transcript and runs one model turn per `send`. Tool calls go
 * through the registry; commands that are `destructive` or `external` stop at the
 * confirmation gate and run only after the person approves (`installGate`, `createApprovalStore`).
 * The key, the system prompt, the approval store and the model call are each one injected seam.
 */
export * from './types';
export * from './gate';
export * from './session';
export { ASK_USER_ID } from './ask';
export type { PendingQuestion, Unanswered } from './ask';
export { stripPictures } from './history';
export { createVercelChatBackend, DFLT_MAX_STEPS } from './backend';
export type { ChatBackend, AssistantTurnResult, AssistantTurnInput, AssistantTurnCallbacks, ToolBuilder } from './backend';
export { createScriptedBackend } from './scripted';
export type { Script, ScriptStep } from './scripted';
export { PROVIDERS, recommendedModel } from './providers';
export type { ModelChoice, ProviderSpec } from './providers';
