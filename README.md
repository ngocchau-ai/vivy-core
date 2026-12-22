# vivy-core

CPU inference engine (`cautreo-*`) and the support crates it builds against.

CI runs on Linux only. This tree has not been built on Windows.

This public tree is not the tree used for measurements. It is a reviewed subset with
machine-specific paths replaced, so published numbers cannot be reproduced from it alone.

## Build

    cargo build --release

Model files are not included. `VIVY_MODEL_DIR` (default `models`) and `VIVY_EVAL_DIR`
(default `eval`) are read at build time. Tests that need model files or special hardware
are skipped in CI; see `.github/workflows/ci.yml`.

## License

MIT (LICENSE-MIT) or Apache-2.0 (LICENSE-APACHE), at your option.
Third-party code: THIRD_PARTY_NOTICES.md.
