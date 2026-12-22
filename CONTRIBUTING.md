# Contributing to `trellis.2-mlx-swift`

## Build and Test Workflow

Always build and test with `xcodebuild` (never `swift build` or
`swift test`, which do not bundle `default.metallib` for `mlx-swift`):

```bash
./run_tests.sh
```

Or invoke `xcodebuild` directly:

```bash
xcodebuild build -scheme TRELLIS2CLI -destination 'platform=macOS' -skipPackagePluginValidation CODE_SIGNING_ALLOWED=NO
xcodebuild test -scheme TRELLIS2-Package -destination 'platform=macOS' -skipPackagePluginValidation -parallel-testing-enabled NO CODE_SIGNING_ALLOWED=NO
```

Run the Python converter tests after any converter or manifest change:

```bash
python3 -m unittest scripts/test_convert_weights.py
```

## Coding Rules

1. **Zero scalar indexing on `MLXArray`**: use range slices,
   `split(parts:axis:)`, `take(_:axis:)`, or `MLX.which(_:_:_:)` in
   `Sources/TRELLIS2Runtime/` (see `docs/CODING-STANDARDS.md`).
2. **Float32 numerical safety**: promote normalization, sampler, and
   other numerically sensitive accumulation to `.float32` where the
   standards file requires it.
3. **Strict weight loading**: every checkpoint load (M1+) verifies with
   `[.shapeMismatch, .noUnusedKeys, .allModelKeysSet]`.
4. **Deterministic tests only**: no network, no live model, no real
   weights in the test suite. Live smoke tests are opt-in and reported
   separately.
5. **Documentation sync (zero-drift)**: a commit that adds, moves,
   renames, or changes a file or public API updates
   `docs/FILE-STRUCTURE.md`, the knowledge-graph pair, and the affected
   wiki pages in the same commit.
6. **No weights in the repo**: converted bundles live outside git
   (see `.gitignore`). DINOv3 and RMBG-2.0 weights are never
   redistributed here — see `NOTICE`.
