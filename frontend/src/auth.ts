import type { AuthSession } from './types';

const SESSION_KEY = 'insurance-mall-auth-v3';

export function readSession(): AuthSession | null {
  try {
    const raw = sessionStorage.getItem(SESSION_KEY);
    if (!raw) return null;
    const data = JSON.parse(raw);
    if (typeof data?.accessToken === 'string' && data.accessToken && Number.isSafeInteger(data.user?.id)) {
      return data as AuthSession;
    }
  } catch {
    // A corrupt entry is equivalent to a signed-out tab.
  }
  clearSession();
  return null;
}

export function saveSession(session: AuthSession): void {
  sessionStorage.setItem(SESSION_KEY, JSON.stringify(session));
}

export function clearSession(): void {
  sessionStorage.removeItem(SESSION_KEY);
}
