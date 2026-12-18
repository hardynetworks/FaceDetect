"""`python -m facesort` opens the desktop app; `python -m facesort scan ...` runs the CLI."""
import sys


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] in {"scan", "export", "find", "people", "dupes", "devices", "models"}:
        from .cli import main as cli_main
        sys.exit(cli_main(sys.argv[1:]))
    from .ui.app import run
    sys.exit(run())


if __name__ == "__main__":
    main()
