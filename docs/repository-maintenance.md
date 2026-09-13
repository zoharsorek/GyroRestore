# Repository stabilization — 13 September 2026

The standalone Git repository is now `/Users/zoharsorek/thesis/repo`. Its full Git history,
remote configuration and CI workflow were preserved. Private background material, legacy
`version_0` and the local thesis project plan remain in the parent thesis directory.
The repository has its own locked `.venv`; the previous external `.venv-research` installation
was also repaired to reference the new source location.

The organization uses [TimesFM](https://github.com/google-research/timesfm) as a reference
for an accessible entry point, installation instructions and workflow examples. No TimesFM
code, branding or license was copied.

Changes: shorter README; indexed current versus historical documentation; a single current
results page; supported workflow examples; a corrected roadmap; protocol/report indexes;
expanded contribution commands; packaged examples and navigation tests. Historical paths,
numbered protocols and measured JSON records are preserved. Numerical source, vendor files,
asset registries, manifests and the dependency lock are unchanged.

Validation: 340 tests passed, including the available published weights and MPS tests;
100% first-party statement/branch coverage; lint and formatting passed; a fresh locked
installation ran the CLI; wheel and source distributions built. Dedicated repository tests
check navigation links and packaged guide contents. All eight Protocol 007 training-source
hashes still match the recorded experiment. No model was retrained during cleanup.

The new directory is the location to open in an editor or use for Git commands. This is a
local maintenance commit; it does not claim a GitHub push or remote CI execution.
