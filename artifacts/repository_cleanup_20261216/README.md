# Repository cleanup, 16 December 2026

Removed **18.94 GB (17.64 GiB)** of disposable files. See `cleanup_receipt.json` for workspace paths and `git_cleanup_receipt.json` for Git metadata paths.

## Removed

- 13 abandoned temporary Git pack files, identified as garbage by Git, older than two weeks, with no open file handles.
- Six browser asset-pack versions absent from the current manifest; all 314 current manifest assets remain present with their recorded sizes.
- Old release-staging embedding copies and generated deployment tarballs.
- Compiled browser output, pip download cache, Python bytecode and pytest cache.
- LaTeX build intermediates, intermediate manuscript-review contact sheets, and macOS metadata. Final PDFs, figures, source files and final visual-review sheets remain.
- Stray `.git/refs/.DS_Store`, which caused Git's pre-cleanup connectivity check to report an invalid reference. The post-cleanup check passes.

## Preserved and verified

All scientific inputs, raw responses, checkpointed results, model snapshots, precomputed embedding caches, environments, installed browser dependencies, current manuscript files and historical generator dependencies were retained. All 415 frozen source hashes still match. Manuscript PDF and protocol fingerprints are unchanged. Git HEAD and valid pack files were not modified by the cleanup. Recovery objects were not pruned and Git history was not rewritten.

The browser test suite passes; its output is in `browser_tests.txt`. `git diff --check` passes and no tracked files were deleted. No experiments or paid model calls were started.

## Navigation

The root README now points to the current preprint. `REPOSITORY_GUIDE.md` distinguishes the application, frozen paper results, historical dependencies and disposable build outputs. `manuscript/README.md` documents the current editable sources and build commands.
