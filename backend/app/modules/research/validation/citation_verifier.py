"""Deterministic verifier ensuring synthesis citations map to known investigation papers."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from app.contracts import (
    CitationClaimInput,
    CitationVerificationInput,
    CitationVerificationOutput,
    CitationVerificationStatus,
    ContractError,
    ExecutionContextContract,
    ResearchSynthesisOutput,
    StageOutcomeStatus,
    VerifiedCitationEntry,
)


class CitationVerifier:
    """Deterministically verifies citation IDs against persisted investigation papers.

    Note: Identifier existence confirms that every cited ``paper_id`` exists in
    the current investigation's retrieved paper set; claim-level factual
    entailment evaluation belongs to Milestone 4.
    """

    def verify(self, request: CitationVerificationInput) -> CitationVerificationOutput:
        """Validate every claim's cited paper IDs against ``known_paper_ids``."""
        known_set = set(request.known_paper_ids)
        results: list[VerifiedCitationEntry] = []
        verified_count = 0
        unsupported_count = 0
        ambiguous_count = 0

        for claim in request.claims:
            cited = list(dict.fromkeys(claim.cited_paper_ids))
            if not cited:
                ambiguous_count += 1
                results.append(
                    VerifiedCitationEntry(
                        claim_id=claim.claim_id,
                        status=CitationVerificationStatus.AMBIGUOUS,
                        matched_paper_ids=[],
                        missing_paper_ids=[],
                        confidence=0.0,
                        notes="Claim did not attach any paper_id citations",
                    )
                )
                continue

            matched = [pid for pid in cited if pid in known_set]
            missing = [pid for pid in cited if pid not in known_set]

            if missing:
                unsupported_count += 1
                results.append(
                    VerifiedCitationEntry(
                        claim_id=claim.claim_id,
                        status=CitationVerificationStatus.UNSUPPORTED,
                        matched_paper_ids=matched,
                        missing_paper_ids=missing,
                        confidence=0.0,
                        notes=(
                            f"Unknown paper_id(s) referenced outside investigation evidence: "
                            f"{[str(m) for m in missing]}"
                        ),
                    )
                )
            else:
                verified_count += 1
                results.append(
                    VerifiedCitationEntry(
                        claim_id=claim.claim_id,
                        status=CitationVerificationStatus.VERIFIED,
                        matched_paper_ids=matched,
                        missing_paper_ids=[],
                        confidence=1.0,
                        notes=None,
                    )
                )

        total_claims = len(request.claims)
        verified_rate = round(verified_count / total_claims, 4) if total_claims > 0 else 1.0

        errors: list[ContractError] = []
        if unsupported_count > 0:
            outcome = StageOutcomeStatus.FAILED
            partial = False
            errors.append(
                ContractError(
                    code="unsupported_citations",
                    message=(
                        f"{unsupported_count} synthesized claim(s) reference unknown paper_ids"
                    ),
                    retryable=False,
                    stage="validate_citations",
                )
            )
        elif ambiguous_count > 0:
            outcome = StageOutcomeStatus.PARTIAL_SUCCESS
            partial = True
        else:
            outcome = StageOutcomeStatus.SUCCESS
            partial = False

        return CitationVerificationOutput(
            status=outcome,
            partial_success=partial,
            confidence=verified_rate,
            errors=errors,
            results=results,
            total_claims=total_claims,
            verified_count=verified_count,
            unsupported_count=unsupported_count,
            ambiguous_count=ambiguous_count,
            verified_rate=verified_rate,
        )

    def verify_synthesis(
        self,
        *,
        context: ExecutionContextContract,
        synthesis: ResearchSynthesisOutput,
        known_paper_ids: Sequence[uuid.UUID],
    ) -> CitationVerificationOutput:
        """Convert a ``ResearchSynthesisOutput`` into ``CitationVerificationInput`` and verify."""
        claims = [
            CitationClaimInput(
                claim_id=c.claim_id,
                statement=c.statement,
                cited_paper_ids=[ref.paper_id for ref in c.evidence],
            )
            for c in synthesis.claims
        ]
        return self.verify(
            CitationVerificationInput(
                context=context,
                claims=claims,
                known_paper_ids=list(known_paper_ids),
            )
        )
