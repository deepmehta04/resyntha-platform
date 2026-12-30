/**
 * Typed access to Vite environment variables.
 *
 * Centralising env access here means the rest of the code can
 * `import { env } from "@/lib/env"` instead of sprinkling
 * `import.meta.env.VITE_*` across the codebase. The default values
 * also let non-Vite environments (Vitest) run without throwing.
 */

const isTest = typeof import.meta !== "undefined" && Boolean(import.meta.env?.MODE);

const DEV_DEFAULT_API_URL = "http://localhost:8000/api/v1";
const PLACEHOLDER_API_URL = "PENDING_BACKEND_URL";

function read(key: string, fallback?: string): string | undefined {
  // Vite injects `import.meta.env` at build time. In Vitest, that
  // object exists with VITE_* keys absent, so we fall through to
  // process.env for parity.
  const fromVite = (import.meta as ImportMeta).env?.[key];
  if (typeof fromVite === "string" && fromVite.length > 0) return fromVite;
  const maybeProcess = (
    globalThis as { process?: { env?: Record<string, string | undefined> } }
  ).process;
  if (maybeProcess?.env?.[key]) {
    return maybeProcess.env[key];
  }
  return fallback;
}

function isLocalhostHost(hostname: string): boolean {
  const lower = hostname.toLowerCase();
  return lower === "localhost" || lower === "127.0.0.1" || lower === "::1";
}

function stripTrailingSlash(value: string): string {
  return value.length > 1 ? value.replace(/\/+$/, "") : value;
}

/**
 * Resolve and validate the frontend API base URL for the active runtime mode.
 *
 * Production builds refuse silent placeholder values (``PENDING_BACKEND_URL``),
 * empty URLs, malformed URLs, or ``localhost`` targets when served from a
 * non-localhost public origin.
 */
function isVercelHost(hostname: string | undefined): boolean {
  return Boolean(hostname && hostname.toLowerCase().endsWith(".vercel.app"));
}

export function resolveApiUrl(
  configuredUrl: string | undefined,
  mode: string | undefined,
  runtimeHostname?: string,
  deploymentTarget?: string,
): string {
  const trimmed = configuredUrl?.trim() ?? "";

  if (mode === "production") {
    if (!trimmed || trimmed.toUpperCase() === PLACEHOLDER_API_URL) {
      throw new Error(
        "VITE_API_URL is required in production builds and must not be 'PENDING_BACKEND_URL'. " +
          "Set VITE_API_URL to your backend API URL (e.g. https://api.example.com/api/v1 or /api/v1).",
      );
    }

    if (trimmed.startsWith("/")) {
      if (deploymentTarget === "vercel" || isVercelHost(runtimeHostname)) {
        throw new Error(
          "Relative VITE_API_URL (e.g. '/api/v1') cannot be used on Vercel without a backend rewrite proxy. " +
            "Set VITE_API_URL to your explicit HTTPS backend URL (e.g. https://api.resyntha.app/api/v1).",
        );
      }
      return stripTrailingSlash(trimmed);
    }

    let parsed: URL;
    try {
      parsed = new URL(trimmed);
    } catch {
      throw new Error(
        `Invalid VITE_API_URL in production build: '${trimmed}'. Expected https://... or a root-relative path like /api/v1.`,
      );
    }

    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      throw new Error(
        `Unsupported VITE_API_URL protocol '${parsed.protocol}'. Expected http: or https:.`,
      );
    }

    if (
      runtimeHostname &&
      !isLocalhostHost(runtimeHostname) &&
      isLocalhostHost(parsed.hostname)
    ) {
      throw new Error(
        `VITE_API_URL points to '${parsed.hostname}', which cannot be used from public host '${runtimeHostname}'.`,
      );
    }

    return stripTrailingSlash(trimmed);
  }

  if (!trimmed) {
    return DEV_DEFAULT_API_URL;
  }

  return stripTrailingSlash(trimmed);
}

const currentMode = (import.meta as ImportMeta).env?.MODE;
const browserHostname =
  typeof window !== "undefined" ? window.location?.hostname : undefined;

export interface AppEnv {
  /** API base URL including the version prefix. */
  apiUrl: string;
  /** True when running under Vitest. */
  isTest: boolean;
  /** True when NODE_ENV / MODE is development. */
  isDev: boolean;
  /** True when NODE_ENV / MODE is production. */
  isProd: boolean;
}

export const env: AppEnv = {
  apiUrl: resolveApiUrl(
    read("VITE_API_URL"),
    currentMode,
    browserHostname,
    read("VITE_DEPLOYMENT_TARGET"),
  ),
  isTest: Boolean(isTest && currentMode === "test"),
  isDev: currentMode !== "production",
  isProd: currentMode === "production",
};
