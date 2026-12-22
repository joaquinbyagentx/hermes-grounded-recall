"""Two local previews against a disposable, fictional note. No real vault needed."""
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grounded_recall.core import GroundedRecall


def examples():
    with TemporaryDirectory() as folder:
        root = Path(folder) / "Notes"
        root.mkdir()
        (root / "Backup.md").write_text(
            f"> [!info] Current state ({date.today()})\n"
            "> Orchid backup window: 04:00 UTC.\n\n"
            "## History\nOrchid backup window: 01:00 UTC.\n", encoding="utf-8")
        options = dict(roots=[str(root)], selective=True, sessions_enabled=False,
                       audit_log=False, use_ripgrep=False)
        plugin = GroundedRecall(options.get, environ={})
        for query in ("Orchid backup window", "Sourdough recipe"):
            yield query, plugin.preview(query)


if __name__ == "__main__":
    for prompt, preview in examples():
        print(f"/recall-preview {prompt}\n{preview}\n")
