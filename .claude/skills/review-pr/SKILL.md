---
name: review-pr
description: Review a teammate's pull request against the ForgetMe rules and proposal.
disable-model-invocation: true
argument-hint: [PR number]
allowed-tools: Bash(gh pr view *) Bash(gh pr diff *) Bash(gh pr checks *) Bash(gh pr checkout *) Bash(ruff check *) Bash(pytest *)
---

Review pull request #$ARGUMENTS.

1. Read it with `gh pr view` and `gh pr diff`, check it out with `gh pr checkout`, and run
   `ruff check src tests` and `pytest`.
2. Check, citing file:line for every finding:
   - acceptance criteria of the deliverables it claims (docs/proposal.pdf, section 9);
   - no access to H_eval or test from models/, unlearning/, calibrate/;
   - no tuning or threshold set outside the dev condition and H_cal;
   - determinism, input model never modified, every pass counted;
   - cache and result invalidation after behaviour changes (CODE_VERSION, run ids);
   - Linux and Windows both supported (imports, file encodings);
   - decision records for interface or protocol changes; disclosure of post-hoc criteria;
   - every claim in docs backed by a committed number; no overclaiming.
3. Recompute any reported number that is cheap to recompute.
4. Output a verdict (approve / request changes), then blocking issues, suggestions and
   questions, in English, ready to paste on GitHub. Do not post it yourself.
