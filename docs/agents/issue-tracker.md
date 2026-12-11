# Issue tracker: GitHub

Issues and PRDs for this repo live as GitHub issues. Use the `gh` CLI for all operations.

## Conventions

- Create: `gh issue create --title "..." --body "..."`
- Read: `gh issue view <number> --comments`
- List: `gh issue list --state open`
- Comment: `gh issue comment <number> --body "..."`
- Labels: `gh issue edit <number> --add-label "..."`
- Close: `gh issue close <number> --comment "..."`

Use the `gh` CLI for all operations. When an `upstream` remote is configured,
pass `--repo kaikanertan/qwen3-asr-service` explicitly so writes target this fork rather
than the upstream repository.

## Pull requests as a triage surface

PRs as a request surface: no.

## Publishing and fetching

When a skill says "publish to the issue tracker", create a GitHub issue.
When a skill says "fetch the relevant ticket", run `gh issue view <number> --comments`.

## Blocking relationships

Prefer GitHub native issue dependencies. Add a blocking edge through the
`issues/<child>/dependencies/blocked_by` API using the blocker's numeric database ID.
If unavailable, use `Blocked by: #<n>, #<n>` at the top of the child issue.
A ticket is unblocked only when every blocker is closed.
