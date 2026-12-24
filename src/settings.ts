const MOBILE_MODE_KEY = 'pickledger_mobile_mode';
const PICK_MODE_KEY = 'pickledger_pick_mode';
const THEME_KEY = 'pickledger_theme';

export type PickMode = 'team' | 'player';
export type Theme = 'light' | 'dark';

const LIGHT_QUERY = '(prefers-color-scheme: light)';

function storedTheme(): Theme | null {
  try {
    const saved = localStorage.getItem(THEME_KEY);
    return saved === 'light' || saved === 'dark' ? saved : null;
  } catch {
    return null;
  }
}

function systemTheme(): Theme {
  try {
    return matchMedia(LIGHT_QUERY).matches ? 'light' : 'dark';
  } catch {
    return 'dark';
  }
}

/**
 * An explicit saved choice wins; with none, follow the OS; dark is the final
 * fallback. Mirrors the pre-paint resolver inlined in index.html.
 */
export function resolveTheme(): Theme {
  return storedTheme() ?? systemTheme();
}

function applyTheme(theme: Theme): void {
  document.documentElement.dataset.theme = theme;
  if (theme === 'light') document.body.setAttribute('data-theme', 'light');
  else document.body.removeAttribute('data-theme');

  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', theme === 'light' ? '#ffffff' : '#131614');
  const label = document.getElementById('theme-label');
  if (label) label.textContent = theme === 'light' ? 'Off' : 'On';
  const toggle = document.querySelector('.theme-toggle');
  if (toggle) toggle.setAttribute('aria-pressed', String(theme === 'dark'));
}

export function initTheme(): void {
  applyTheme(resolveTheme());
  try {
    matchMedia(LIGHT_QUERY).addEventListener('change', event => {
      // A saved preference always outranks the OS.
      if (storedTheme()) return;
      applyTheme(event.matches ? 'light' : 'dark');
    });
  } catch {
    // Browsers without matchMedia listeners keep the theme resolved at load.
  }
}

export function toggleTheme(): void {
  const next: Theme = document.body.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
  try {
    localStorage.setItem(THEME_KEY, next);
  } catch {
    // Preference cannot be persisted, but the theme still applies for this visit.
  }
  applyTheme(next);
}

// Phones get the compact layout on their own; there is no switch for it.
const PHONE_QUERY = '(max-width: 760px)';

function applyMobileMode(enabled: boolean): void {
  document.body.classList.toggle('mobile-app-mode', enabled);
}

export function initMobileMode(): void {
  try {
    localStorage.removeItem(MOBILE_MODE_KEY);
  } catch {
    // An old saved choice is harmless if it can't be cleared.
  }
  const query = window.matchMedia?.(PHONE_QUERY);
  applyMobileMode(Boolean(query?.matches));
  query?.addEventListener?.('change', event => applyMobileMode(event.matches));
}

function applyPickMode(mode: PickMode): void {
  document.body.setAttribute('data-pick-mode', mode);
  document.querySelectorAll<HTMLButtonElement>('[data-pick-mode]').forEach(button => {
    const active = button.dataset.pickMode === mode;
    button.classList.toggle('active', active);
    button.setAttribute('aria-pressed', String(active));
  });
}

export function initPickMode(): PickMode {
  const stored = localStorage.getItem(PICK_MODE_KEY);
  const mode: PickMode = stored === 'player' ? 'player' : 'team';
  applyPickMode(mode);
  return mode;
}

export function setPickMode(mode: PickMode): void {
  if (mode !== 'team' && mode !== 'player') return;
  if (document.body.getAttribute('data-pick-mode') === mode) return;
  localStorage.setItem(PICK_MODE_KEY, mode);
  applyPickMode(mode);
  document.dispatchEvent(new CustomEvent('pickledger:modechange', { detail: { mode } }));
}

export function initSettingsUI(): void {
  Object.assign(window, {
    toggleTheme,
    setPickMode,
  });
}
