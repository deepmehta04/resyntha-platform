import { describe, expect, it } from "vitest";
import { Navigate, type RouteObject } from "react-router-dom";

import { appRoutes } from "../index";

function findPath(
  routes: RouteObject[],
  path: string,
): RouteObject | undefined {
  for (const route of routes) {
    if (route.path === path) return route;
    if (route.children) {
      const found = findPath(route.children, path);
      if (found) return found;
    }
  }
  return undefined;
}

describe("SPA routing", () => {
  it("redirects /api/* URLs to the dashboard instead of the 404 page", () => {
    const apiRoute = findPath(appRoutes, "api/*");
    expect(apiRoute).toBeDefined();
    expect(apiRoute?.element).toMatchObject({
      type: Navigate,
      props: { to: "/", replace: true },
    });
  });

  it("renders NotFound for genuinely unknown paths", () => {
    const fallback = findPath(appRoutes, "*");
    expect(fallback).toBeDefined();
  });
});
