---
name: deliverable
description: Implement one ForgetMe deliverable (H1-H7, N1-N8) from the proposal, tests first.
disable-model-invocation: true
argument-hint: [deliverable code, e.g. N7]
---

Work on deliverable $ARGUMENTS of the ForgetMe proposal.

1. Read its row in docs/proposal.pdf (sections 9.2-9.3: files, acceptance criteria, week),
   every section it references, docs/protocol.md and the decision records that touch it.
   Inspect what already exists in the files it names.
2. Stop and present a plan: files to create or change, signatures, one test per
   acceptance criterion, open questions. Wait for approval.
3. Switch to a branch `<owner>/<short-topic>` if not already on one.
4. Write the tests first on tiny synthetic data; run them and show that they fail.
5. Implement until they pass. Run `ruff check src tests` and `pytest`, plus the smoke
   config if the runner or evaluation changed.
6. Draft the PR description from .github/pull_request_template.md with one piece of
   evidence, and list anything left out. Do not commit or push without asking.
7. End with a short summary in the language of the conversation: what the code does,
   why each choice, and what a jury could question.
