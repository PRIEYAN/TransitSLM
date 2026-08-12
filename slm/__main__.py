"""Entry point for: python -m slm <command>"""

import sys

from main import USAGE, run


def main():
    if len(sys.argv) < 2:
        print(USAGE.replace("python main.py", "python -m slm"))
        return 0
    return run(sys.argv[1], sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
