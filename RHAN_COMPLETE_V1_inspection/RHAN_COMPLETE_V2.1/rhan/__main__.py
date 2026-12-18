"""Allow ``python -m rhan``."""

from rhan.cli_main import main

if __name__ == "__main__":
    import sys
    sys.exit(main())
