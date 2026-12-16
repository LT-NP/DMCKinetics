# Agent instructions

## Scope of changes

- Modify only what the user explicitly requested.
- Ask the user before making any additional changes or extending the scope, and wait for their approval.
- Do not refactor, reorganize, clean up, or change unrelated files without approval.
- Preserve existing user changes; do not overwrite or include unrelated changes in a commit.

## Git commits

- Commit every change you make to this repository with a short, clear message explaining what was done.
- Review the diff before committing and stage only changes belonging to the requested task.
- Do not commit generated data, large computational outputs, temporary files, or secrets.
- If your changes cannot safely be separated from existing user changes, ask the user before committing.
- Do not push, rewrite history, or discard user changes unless explicitly requested.
