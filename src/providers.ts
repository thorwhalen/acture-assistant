/**
 * The AI platforms the assistant can use, as data. Each entry lazily imports its
 * Vercel AI SDK provider and builds a model; the call runs in the browser with the
 * user's own key, which goes only to that provider. To add one, install its
 * `@ai-sdk/<name>` package and add an entry. Model ids are pinned (never aliases);
 * the person can also type any other id.
 */
import type { LanguageModel } from 'ai';
import type { ProviderId } from './types';

export interface ModelChoice {
  id: string;
  label: string;
  recommended?: boolean;
}

export interface ProviderSpec {
  id: ProviderId;
  label: string;
  models: ModelChoice[];
  keyHelpUrl: string;
  keyPlaceholder: string;
  createModel(apiKey: string, modelId: string): Promise<LanguageModel>;
}

export const PROVIDERS: Record<ProviderId, ProviderSpec> = {
  anthropic: {
    id: 'anthropic',
    label: 'Anthropic',
    models: [
      { id: 'claude-sonnet-5-5', label: 'Claude Sonnet 5.5', recommended: true },
      { id: 'claude-opus-5-5', label: 'Claude Opus 5.5' },
      { id: 'claude-haiku-5-5', label: 'Claude Haiku 5.5' },
    ],
    keyHelpUrl: 'https://console.anthropic.com/settings/keys',
    keyPlaceholder: 'sk-ant-…',
    async createModel(apiKey, modelId) {
      const { createAnthropic } = await import('@ai-sdk/anthropic');
      return createAnthropic({
        apiKey,
        // The call goes straight from the browser with the user's own key.
        headers: { 'anthropic-dangerous-direct-browser-access': 'true' },
      })(modelId);
    },
  },
  openai: {
    id: 'openai',
    label: 'OpenAI',
    models: [
      { id: 'gpt-5.6-terra', label: 'GPT-5.6 Terra', recommended: true },
      { id: 'gpt-5.6-sol', label: 'GPT-5.6 Sol' },
      { id: 'gpt-5.6-luna', label: 'GPT-5.6 Luna' },
    ],
    keyHelpUrl: 'https://platform.openai.com/api-keys',
    keyPlaceholder: 'sk-…',
    async createModel(apiKey, modelId) {
      const { createOpenAI } = await import('@ai-sdk/openai');
      return createOpenAI({ apiKey })(modelId);
    },
  },
  google: {
    id: 'google',
    label: 'Google',
    models: [
      { id: 'gemini-3.5-flash', label: 'Gemini 3.5 Flash', recommended: true },
      { id: 'gemini-3.1-pro-preview', label: 'Gemini 3.1 Pro (preview)' },
    ],
    keyHelpUrl: 'https://aistudio.google.com/apikey',
    keyPlaceholder: 'AIza…',
    async createModel(apiKey, modelId) {
      const { createGoogleGenerativeAI } = await import('@ai-sdk/google');
      return createGoogleGenerativeAI({ apiKey })(modelId);
    },
  },
};

export function recommendedModel(id: ProviderId): string {
  const { models } = PROVIDERS[id];
  return (models.find((m) => m.recommended) ?? models[0])!.id;
}
