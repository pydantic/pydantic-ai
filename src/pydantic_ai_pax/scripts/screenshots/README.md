# Screenshots

`capture.sh` renders Pax screenshots with VHS: fixed terminal size, a throwaway home, and the scripted
`demo:tour` model for sample data. It runs the checkout's Pax code and tapes as you, and a throwaway home doesn't
stop that code reading host files: capture locally only for trusted checkouts. For anything else, use a disposable sandbox
without host credentials or writable host mounts: clone the repo inside it and export only the PNG.

## A screenshot for a PR

- Run `capture.sh <tape>` for only the tape you need: with no arguments it re-renders every README image. Use the
  tape that already shows the feature, or add one under `tapes/`. Commit a new tape only if a docs page shows it
  (then add it to the default list in `capture.sh`); otherwise delete it once the shot is taken.
- For a before shot, run the same tape from a separate worktree of `main` (`git worktree add <dir> origin/main`,
  then `make install` there), never by switching or stashing the PR's checkout.
- `capture.sh` writes into `docs/images/`, overwriting the README images. Move your PNG out, then run
  `git checkout -- src/pydantic_ai_pax/docs/images && git clean -f -- src/pydantic_ai_pax/docs/images` before
  committing, so `docs/images/` matches `main`. With `PAX_SHOTS_KEEP=1`, the shot also stays in the kept temp
  directory's `shots/`.
- For the web UI, capture only the `pax --web` page, leaving out the address bar (its URL carries the launch
  token) and terminal output, with no private data in the session.
- Check the PNG for tokens and private data before publishing it.

## Publishing it

The PR description must show the image without the PNG being in the PR's diff, unless a docs page uses it. GitHub
strips inline `data:` images, so commit the PNG to the shared `pr-assets` branch, in a folder named after the PR
number (`14730/picker.png`), and link it as
`https://raw.githubusercontent.com/pydantic/pydantic-ai/<that commit's SHA>/<PR number>/<file>`. Pin the commit
SHA, not the branch, so a later push to `pr-assets` can't change what the PR shows.

Commit it from a separate worktree, never by switching the PR's. Run `git fetch origin pr-assets` first, then
`git worktree add <dir> pr-assets`; only if it doesn't exist on `origin`, `git worktree add --orphan -b pr-assets
<dir>` so it doesn't carry `main`'s history. Never force-push `pr-assets`: it is shared and earlier PRs pin its
commits.

Without push access to `pydantic/pydantic-ai` (a fork), drag the PNG into the PR description in the GitHub web UI
instead: it uploads as a `user-attachments` URL and stays out of the diff.
