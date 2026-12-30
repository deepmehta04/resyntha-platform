import { describe, expect, it } from "vitest";

import { resolveApiUrl } from "./env";

describe("resolveApiUrl", () => {
  it("falls back to localhost in development and test when unset", () => {
    expect(resolveApiUrl(undefined, "development")).toBe(
      "http://localhost:8000/api/v1",
    );
    expect(resolveApiUrl("", "test")).toBe("http://localhost:8000/api/v1");
  });

  it("strips trailing slashes from configured URLs", () => {
    expect(resolveApiUrl("https://api.resyntha.app/api/v1/", "production")).toBe(
      "https://api.resyntha.app/api/v1",
    );
    expect(resolveApiUrl("/api/v1/", "production")).toBe("/api/v1");
  });

  it("allows relative reverse-proxy API paths in production except on Vercel hosts", () => {
    expect(resolveApiUrl("/api/v1", "production", "app.resyntha.app")).toBe(
      "/api/v1",
    );
    expect(() =>
      resolveApiUrl("/api/v1", "production", "resyntha.vercel.app"),
    ).toThrow(/Vercel/);
    expect(() =>
      resolveApiUrl("/api/v1", "production", "app.example.com", "vercel"),
    ).toThrow(/Vercel/);
  });

  it("rejects missing URL or PENDING_BACKEND_URL placeholder in production", () => {
    expect(() => resolveApiUrl(undefined, "production")).toThrow(
      /PENDING_BACKEND_URL/,
    );
    expect(() => resolveApiUrl("", "production")).toThrow(/VITE_API_URL/);
    expect(() =>
      resolveApiUrl("PENDING_BACKEND_URL", "production"),
    ).toThrow(/PENDING_BACKEND_URL/);
  });

  it("rejects malformed or non-HTTP URLs in production", () => {
    expect(() => resolveApiUrl("not-a-url", "production")).toThrow(
      /Invalid VITE_API_URL/,
    );
    expect(() =>
      resolveApiUrl("ftp://api.resyntha.app/api/v1", "production"),
    ).toThrow(/Unsupported VITE_API_URL protocol/);
  });

  it("rejects localhost URLs when served from a non-localhost production host", () => {
    expect(() =>
      resolveApiUrl(
        "http://localhost:8000/api/v1",
        "production",
        "resyntha.vercel.app",
      ),
    ).toThrow(/localhost/);
    expect(
      resolveApiUrl(
        "http://localhost:8000/api/v1",
        "production",
        "localhost",
      ),
    ).toBe("http://localhost:8000/api/v1");
  });
});
