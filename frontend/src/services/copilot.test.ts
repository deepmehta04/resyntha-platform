import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { streamChatMessage } from "@/services/copilot";
import { useAuthStore } from "@/stores/auth";

describe("streamChatMessage", () => {
  const originalFetch = globalThis.fetch;

  beforeEach(() => {
    useAuthStore.getState().setToken("test-jwt-token");
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    useAuthStore.getState().logout();
    vi.restoreAllMocks();
  });

  it("attaches bearer token, processes SSE events, and cancels reader in finally", async () => {
    const cancelSpy = vi.fn().mockResolvedValue(undefined);
    const encoder = new TextEncoder();
    const chunks = [
      encoder.encode('data: {"type":"token","content":"Hello "}\n\n'),
      encoder.encode(
        'data: {"type":"done","message_id":"m1","conversation_id":"c1","citations":[],"suggested_questions":[],"confidence":0.9,"reasoning":""}\n\n',
      ),
    ];
    let idx = 0;

    const fakeReader = {
      read: vi.fn(async () => {
        if (idx < chunks.length) {
          return { done: false, value: chunks[idx++] };
        }
        return { done: true, value: undefined };
      }),
      cancel: cancelSpy,
    };

    const fetchMock = vi.fn(async () => ({
      ok: true,
      status: 200,
      body: {
        getReader: () => fakeReader,
      },
    }));
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const tokens: string[] = [];
    const doneSpy = vi.fn();
    const errorSpy = vi.fn();
    const controller = new AbortController();

    await streamChatMessage(
      "inv-1",
      "What happened?",
      controller.signal,
      (t) => tokens.push(t),
      doneSpy,
      errorSpy,
    );

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect((init.headers as Record<string, string>)["Authorization"]).toBe(
      "Bearer test-jwt-token",
    );
    expect(tokens).toEqual(["Hello "]);
    expect(doneSpy).toHaveBeenCalledTimes(1);
    expect(errorSpy).not.toHaveBeenCalled();
    expect(cancelSpy).toHaveBeenCalledTimes(1);
  });

  it("cancels reader when aborted mid-stream", async () => {
    const cancelSpy = vi.fn().mockResolvedValue(undefined);
    const controller = new AbortController();

    const fakeReader = {
      read: vi.fn(async () => {
        controller.abort();
        throw new DOMException("Aborted", "AbortError");
      }),
      cancel: cancelSpy,
    };

    globalThis.fetch = vi.fn(async () => ({
      ok: true,
      status: 200,
      body: {
        getReader: () => fakeReader,
      },
    })) as unknown as typeof fetch;

    await expect(
      streamChatMessage(
        "inv-1",
        "Abort me",
        controller.signal,
        vi.fn(),
        vi.fn(),
        vi.fn(),
      ),
    ).rejects.toThrow("Aborted");

    expect(cancelSpy).toHaveBeenCalledTimes(1);
  });

  it("extracts detail message and cancels body on HTTP error", async () => {
    const bodyCancelSpy = vi.fn().mockResolvedValue(undefined);
    globalThis.fetch = vi.fn(async () => ({
      ok: false,
      status: 503,
      json: async () => ({ detail: "LLM backend unavailable" }),
      body: { cancel: bodyCancelSpy },
    })) as unknown as typeof fetch;

    await expect(
      streamChatMessage(
        "inv-1",
        "Fail",
        new AbortController().signal,
        vi.fn(),
        vi.fn(),
        vi.fn(),
      ),
    ).rejects.toThrow("LLM backend unavailable");

    expect(bodyCancelSpy).toHaveBeenCalledTimes(1);
  });
});
