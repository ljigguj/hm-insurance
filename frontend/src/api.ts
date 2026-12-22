import type { AuthSession } from './types';
import type {
  ChatHistory,
  ChatThread,
  InsuranceCategory,
  PlanInterrupt,
  ProfileDraft,
  SavedProfile,
  Product,
} from './types';

export const API_BASE = '/api/v1';

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    credentials: 'include',
    headers: {
      'Content-Type': 'application/json',
      ...init?.headers,
    },
  });
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    const detail = typeof error?.detail === 'string' ? error.detail : error?.message;
    throw new ApiError(detail ?? '请求失败，请稍后重试', response.status);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

interface AuthResponse {
  access_token: string;
  user: {
    id: number;
    username: string;
    email: string;
    display_name?: string | null;
    displayName?: string | null;
  };
}

export async function authenticate(
  mode: 'login' | 'register',
  body: { username: string; password: string; email?: string },
): Promise<AuthSession> {
  const data = await request<AuthResponse>(`/auth/${mode}`, {
    method: 'POST',
    body: JSON.stringify(body),
  });
  if (!data.access_token || !Number.isSafeInteger(data.user?.id)) {
    throw new Error('认证服务返回了无效的登录信息');
  }
  const { id, username, email, display_name, displayName } = data.user;
  return { accessToken: data.access_token, user: { id, username, email, displayName: display_name ?? displayName ?? null } };
}

async function authorizedRequest<T>(
  path: string,
  accessToken: string,
  init?: RequestInit,
): Promise<T> {
  return request<T>(path, {
    ...init,
    headers: { ...init?.headers, Authorization: `Bearer ${accessToken}` },
  });
}

export function listProducts(
  category: InsuranceCategory | 'all',
  signal?: AbortSignal,
): Promise<Product[]> {
  const params = new URLSearchParams();
  if (category !== 'all') {
    params.set('category', category);
  }
  const query = params.toString();
  return request<Product[]>(`/products${query ? `?${query}` : ''}`, { signal });
}

export function markPlanItemInsured(
  accessToken: string,
  planId: string,
  itemId: string,
): Promise<unknown> {
  return authorizedRequest<unknown>(
    `/insurance-plans/${encodeURIComponent(planId)}/items/${encodeURIComponent(itemId)}/insured`,
    accessToken,
    { method: 'PATCH' },
  );
}

export function getInsurancePlan(accessToken: string, planId: string): Promise<unknown> {
  return authorizedRequest<unknown>(
    `/insurance-plans/${encodeURIComponent(planId)}`,
    accessToken,
  );
}

export function listChatThreads(accessToken: string): Promise<ChatThread[]> {
  return authorizedRequest<ChatThread[]>('/chat-threads', accessToken);
}

export function createChatThread(accessToken: string, title = '保险咨询'): Promise<ChatThread> {
  return authorizedRequest<ChatThread>('/chat-threads', accessToken, {
    method: 'POST',
    body: JSON.stringify({ title }),
  });
}

export function getChatHistory(accessToken: string, threadId: string): Promise<ChatHistory> {
  return authorizedRequest<ChatHistory>(`/chat-threads/${threadId}/messages`, accessToken);
}

export function renameChatThread(
  accessToken: string,
  threadId: string,
  title: string,
): Promise<ChatThread> {
  return authorizedRequest<ChatThread>(`/chat-threads/${threadId}`, accessToken, {
    method: 'PATCH',
    body: JSON.stringify({ title }),
  });
}

export async function deleteChatThread(accessToken: string, threadId: string): Promise<void> {
  await authorizedRequest<void>(`/chat-threads/${threadId}`, accessToken, {
    method: 'DELETE',
  });
}

export function listProfiles(accessToken: string) {
  return authorizedRequest<SavedProfile[]>('/memories', accessToken);
}

export function confirmProfile(accessToken: string, profile: ProfileDraft) {
  return authorizedRequest<SavedProfile>('/memories', accessToken, {
    method: 'PUT',
    body: JSON.stringify({ ...profile, confirmed: true }),
  });
}

export function deleteProfile(accessToken: string, profile: SavedProfile) {
  return authorizedRequest<void>(
    `/memories/${encodeURIComponent(profile.subject)}?revision=${encodeURIComponent(profile.revision)}`,
    accessToken, { method: 'DELETE' },
  );
}

interface StreamHandlers {
  onMessage: (chunk: string) => void;
  onAdditionalInfo?: (info: unknown) => void;
  onInterrupt?: (interrupt: PlanInterrupt) => void;
  onMemorySuggestion?: (suggestions: ProfileDraft[]) => void;
}

export async function streamChat(
  accessToken: string,
  threadId: string,
  input: { message?: string; decision?: Record<string, unknown> },
  handlers: StreamHandlers,
): Promise<void> {
  const response = await fetch(`${API_BASE}/chat`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${accessToken}`,
    },
    body: JSON.stringify({ thread_id: threadId, ...input }),
  });
  if (!response.ok || !response.body) {
    const error = await response.json().catch(() => null);
    throw new ApiError(error?.detail ?? error?.message ?? '消息发送失败，请稍后重试', response.status);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() ?? '';
    parts.forEach((eventText) => handleSseEvent(eventText, handlers));
  }
  if (buffer.trim()) {
    handleSseEvent(buffer, handlers);
  }
}

function handleSseEvent(
  eventText: string,
  handlers: StreamHandlers,
) {
  const lines = eventText.split(/\r?\n/);
  const event = lines.find((line) => line.startsWith('event:'))?.slice(6).trim();
  const data = lines
    .filter((line) => line.startsWith('data:'))
    .map((line) => line.slice(5).trimStart())
    .join('\n');
  if (!data) return;
  if (event === 'message') {
    handlers.onMessage(parseSseMessage(data));
    return;
  }
  if (event === 'memory_suggestion') {
    const drafts = parseJsonLike(data);
    if (Array.isArray(drafts)) handlers.onMemorySuggestion?.(drafts);
    return;
  }
  if (event === 'interrupt') {
    const interrupt = parseInterrupt(data);
    if (interrupt) handlers.onInterrupt?.(interrupt);
    return;
  }
  if (event === 'additional_info') {
    handlers.onAdditionalInfo?.(parseJsonLike(data) ?? data);
  }
}

function parseSseMessage(data: string): string {
  try {
    const value = JSON.parse(data) as unknown;
    return typeof value === 'string' ? value : JSON.stringify(value);
  } catch {
    return data;
  }
}

function parseInterrupt(data: string): PlanInterrupt | null {
  const parsed = parseJsonLike(data);
  const value = Array.isArray(parsed) ? parsed[0] : parsed;
  if (!value || typeof value !== 'object') return null;
  const candidate = value as Partial<PlanInterrupt>;
  if (!('plan' in candidate) || typeof candidate.confirm_info !== 'string') return null;
  return {
    plan: candidate.plan,
    confirm_info: candidate.confirm_info,
    action: Array.isArray(candidate.action)
      ? candidate.action.filter((item): item is 'approve' | 'reject' =>
          item === 'approve' || item === 'reject',
        )
      : ['approve', 'reject'],
  };
}

function parseJsonLike(data: string): unknown {
  try {
    return JSON.parse(data);
  } catch {
    return null;
  }
}
