# Author operations helpers

The scripts in this directory automate cluster sync, array submission, and
paper-fill workflows used by the authors. **They are not required to reproduce
the paper on a local or portable GPU machine.**

For the portable path, use:

```bash
scripts/reproduce.sh smoke|prep|core|claim|defenses|all
```

documented in [`../../REPRODUCE.md`](../../REPRODUCE.md).

Do not commit tokens, absolute cluster paths, or account identifiers into the
portable release tree. If you adapt these helpers for another cluster, keep
site-specific paths in local untracked files.
