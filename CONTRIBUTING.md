# Contributing

Keep changes small and explain which research requirement each behavior serves.

1. Specify the behavior and its acceptance test before implementation.
2. Add a dedicated meaningful test; use analytic or independently implemented references for numerical work.
3. Update `docs/code-map.md` when adding or changing a production responsibility.
4. Run lint, formatting, coverage tests, and the wheel build. Do not lower a numerical tolerance to hide an unexplained failure.
5. Keep physical units, masks, clock conventions, seeds, and provenance explicit.
6. Record actual third-party terms and exact revisions, preserve notices, and separate source copies from adapters. Do not invent missing license grants. Keep raw captures, credentials, checkpoints and private background material out of Git.

The package's bundled `protocol.md` and `protocol002.md` must match their numbered files in `protocols/`; dedicated tests check those invariants. Amend a frozen protocol with a reason and a date. Never use final-test outcomes to revise acceptance rules.

Hardware MPS tests skip on CPU hosts; a separate dispatch test covers synchronization logic in CI. A CPU-only CI pass must never be described as accelerator validation. Keep development and confirmatory results distinct, retain failed candidates, and report incomplete solver convergence.

Coverage is a check on missing execution paths, not evidence of scientific correctness. New uncertainty models need dense or Monte Carlo references; a new optimizer needs a known solution; a new data adapter needs fixtures reflecting its real source schema.

GyroDeblurNet copies are byte-for-byte upstream assets checked against `ORIGIN.json`; do not run formatters over them. First-party coverage explicitly excludes vendor files. Changes to an adapter require source-parity and interface tests. Published-weight tests use an explicit external checkpoint and skip when absent; no random-weight test is a pretrained result.

## Development commands

From the repository root, use the locked environment:

```bash
uv sync --frozen --extra dev
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen pytest --cov=gyrorestore --cov-report=term-missing
uv run --frozen python -m build
```

To test published assets, set `IRCNN_CHECKPOINT` and/or `GYRODEBLUR_CHECKPOINT` to the
external pinned files before running pytest. These checks include MPS when available.
Do not commit weight banks, capture data, virtual environments or generated distributions.

Keep the root README short. Put runnable workflow commands in `examples/README.md`,
current evidence in `docs/results.md`, and dated experiment narratives in their existing
documentation pages. Index new protocols and reports; preserve old paths and measured
JSON records. Avoid moving numerical modules during documentation-only maintenance.

All vendored files, including IRCNN, retain their original bytes and notices. Git's vendor
line-ending exemption is required for reproducible checksum validation after checkout.
