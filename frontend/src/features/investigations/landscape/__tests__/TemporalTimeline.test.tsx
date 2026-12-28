import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { TemporalTimeline } from "../components/TemporalTimeline";
import type { TemporalSection } from "../types";

afterEach(cleanup);

const mockTemporal: TemporalSection = {
  years_covered: [2022, 2023, 2024],
  total_papers: 165,
  papers_per_year: { 2022: 30, 2023: 55, 2024: 80 },
};

describe("TemporalTimeline", () => {
  it("renders years", () => {
    render(<TemporalTimeline temporal={mockTemporal} />);
    expect(screen.getByText("2022")).toBeInTheDocument();
    expect(screen.getByText("2023")).toBeInTheDocument();
    expect(screen.getByText("2024")).toBeInTheDocument();
  });

  it("renders paper counts", () => {
    render(<TemporalTimeline temporal={mockTemporal} />);
    expect(screen.getAllByText(/30 papers/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/55 papers/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/80 papers/).length).toBeGreaterThanOrEqual(1);
  });

  it("renders progress bars with aria labels", () => {
    render(<TemporalTimeline temporal={mockTemporal} />);
    expect(screen.getByLabelText("30 papers in 2022")).toBeInTheDocument();
    expect(screen.getByLabelText("80 papers in 2024")).toBeInTheDocument();
  });

  it("shows empty state when no trends", () => {
    render(
      <TemporalTimeline
        temporal={{ years_covered: [], total_papers: 0, papers_per_year: {} }}
      />,
    );
    expect(
      screen.getByText("No temporal data available."),
    ).toBeInTheDocument();
  });
});
