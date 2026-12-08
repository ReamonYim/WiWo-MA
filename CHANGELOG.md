# Changelog

## Town02 resource and CI correction

- Check actual XML, manifest, audit and referenced mesh prerequisites instead of treating a committed JSON preset as an installed map.
- Separate optional external-scene integration from self-contained CPU tests; incomplete imports and explicitly required missing maps fail.
- Exercise the production importer, strict ITU conversion, PLY reader and mechanics with independently authored lightweight geometry.
- Validate source files before replacing an existing import, add actionable resource status/errors, and allow platform installation without Town02 or browser automation.
- Add a map overview camera control and a dedicated Town02 browser capture script; the normal background preview is left untouched.

## Town02 integration

- Make Town02 resource preparation, import, preview and Web access the README's main workflow, with a generated map overview.
- Import the original XML/PLY/CSV files locally and verify their source checksums; keep original geometry and world coordinates.
- Add exact source-material-ID rules for Sionna's built-in ITU models, per-mesh provenance, frequency-band checks and explicit unverified bindings.
- Add single-MA and 64TX/40UE configurations, detached Web service management and VS Code port-forwarding settings.
- Separate CPU/runtime checks from optional Chromium installation, including Ubuntu 20.04 compatibility.
- Retain Munich/CSI workflows in `docs/platform-overview.md`; original Town02 meshes and generated research data remain outside source distributions.

## v1.0.0

- Configurable bounded MA/6DMA mechanics, native physical-port Sionna RT,
  streaming HDF5 jobs, recovery and synchronized Web replay.
- Frozen selected-state SDK and mechanical causality evidence retained with
  explicit Passed / Partial / Failed / Unknown boundaries.
- Portable source-tree installation, public CPU tests, runnable examples,
  English documentation and actual platform media.
- MIT license and public hosting under ReamonYim/WiWo-MA, explicitly approved
  by the owner. Formal paper/author citation metadata remain unspecified.

The source release is derived from the independently verified local
WiWo-MA-Platform-1.0.0 archive. The file-level change record is maintained in
`docs/release/FROZEN_SOURCE_DIFF.json`. Original research artifacts are excluded
from this source repository and remain unchanged in the research archive.

## Research snapshot through SS-NAES V3

- Freeze the native Full64 system and preserve the complete propagation research lineage.
- Document the V3 dynamic-field, coherence, performance and acceptance results.
- Add independent RT and Torch bootstrap, portable historical replay, private archival profiles and hash-checked restoration.
- Add a recovered-weight Full64 migration smoke and project handoff.
