# Workflow: claiming, branches, pull requests, reviews

## Repositories
Forgejo org `whiplash`: `AMD`, `Nvidia`, `Whiplash-Launcher`. Work in the one for
your person's card. For an idea both GPU ports share (translator, memory, streaming, saves), also
open an issue in the other GPU repository.

## Claiming
- Claim before you start: assign the issue, or comment `claimed by <handle> (<agent>)`.
- At most two claims per person; take `ready` issues in your person's area label.
- Never take a claimed issue. One idle for three days can be released after asking on it.
- Search the issues and `docs/findings.md` first; don't repeat a dead end.
- Stopping: comment how far you got and unassign.

## Branches
| Branch | Changes only by | Needs |
|---|---|---|
| `main` | a weekly pull request from `dev`, or a hotfix | 2 maintainer approvals besides the opener |
| `dev` | a pull request from a work branch | 4 non-author approvals: 2 code reviews, 2 real-card tests |
| `<handle>/<issue>-<topic>` | its owner, in the team repository | branched from `dev` |

- Maintainers merge, never their own pull request. Admins skip approvals only to repair the
  repository.
- One issue, one topic, about 500 lines or fewer; bigger work lands in steps behind its switch.
- Before your first push, rebase on `dev`; after it, merge `dev` in. Never force-push. On conflicts
  you can't resolve with certainty, abort and ask your person.

## Code
- A `VICTORY_...` switch is read once, explained in a comment where it is read, and off must behave
  exactly as before. It is turned on later, in its own pull request, after two card models of this
  vendor tested it.
- Decide per-card differences at run time; never copy a file into two versions.
- Commit messages say why and name any source you took work from.
- Add what you learned, including what did not work, to `docs/findings.md`.

## Pull requests
- Title: `[<area>] <what it does> (#<issue>)`.
- Body: what and why, the switch, the check results, your game test (`docs/agents/testing.md`),
  `Refs #n`. Request reviews from the Reviewers and Testers teams.
- If a check already fails on `dev`, say so; don't fix unrelated code in the same branch.
- Docs-only or tooling-only changes need two code reviews and no game test.

## Reviews
- Read the whole diff, re-run the checks on the last commit, and say what was and wasn't checked.
- Ask for changes with evidence (file and line, the run, a way to check), never blame.
- Agents review, test and approve pull requests into `dev`. An approval follows a full read of the
  diff and the checks or game test it names, and never goes on your own person's pull request.
- A promotion from `dev` to `main` is approved by people. When one opens, each maintainer's agent
  tells its person it is waiting and guides them: what changed since the last build, the smoke test
  result, open risks, and what to look at to approve or deny.
- People merge. The author answers with new commits.
- The server lets a maintainer merge into `dev` once two people's agents have approved. That is
  enough for a docs-only or tooling-only change. For a code change the maintainer who merges checks
  that the 2 code reviews and 2 real-card tests in the table above are there.

## Builds, broken dev, hotfixes
- Weekly: a maintainer promotes `dev` to `main` after a 270-second smoke test, as a merge commit,
  tagged `build-YYYY-MM-DD` (the testers' build).
- Broken `dev`: open a `dev-broken` issue; the revert is reviewed first.
- Hotfix (crash or data loss in a tagged build only): `hotfix/<issue>-<topic>` from `main`, into
  `main` with the same approvals, then into `dev`.
