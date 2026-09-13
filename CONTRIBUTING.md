# Contributing

Keep changes small and explain which research requirement each behavior serves.

1. Specify the behavior and its acceptance test before implementation.
2. Add a dedicated meaningful test; use analytic or independently implemented references for numerical work.
3. Update `docs/code-map.md` when adding or changing a production responsibility.
4. Run lint, formatting, coverage tests, and the wheel build. Do not lower a numerical tolerance to hide an unexplained failure.
5. Keep physical units, masks, clock conventions, seeds, and provenance explicit.
6. Do not import unlicensed code or commit raw captures, credentials, checkpoints, or private background material.

The package's bundled `protocol.md` and `protocol002.md` must match their numbered files in `protocols/`; dedicated tests check those invariants. Amend a frozen protocol with a reason and a date. Never use final-test outcomes to revise acceptance rules.

Hardware MPS tests skip on CPU hosts; a separate dispatch test covers synchronization logic in CI. A CPU-only CI pass must never be described as accelerator validation. Keep development and confirmatory results distinct, retain failed candidates, and report incomplete solver convergence.

Coverage is a check on missing execution paths, not evidence of scientific correctness. New uncertainty models need dense or Monte Carlo references; a new optimizer needs a known solution; a new data adapter needs fixtures reflecting its real source schema.
