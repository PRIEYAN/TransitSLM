"""SLM — English to Hindi translation.

CLI entry point. Run with:
    python main.py prepare      Split the corpus & train the tokenizer
    python main.py train        Train the translation model
    python main.py translate    Translate English into Hindi
    python main.py benchmark    Score the model, write a report file
"""

import os
import sys


USAGE = """SLM — English to Hindi translation

Usage:
  python main.py prepare      Split the corpus & train the tokenizer
  python main.py train        Train the translation model
  python main.py translate    Translate English into Hindi
  python main.py benchmark    Score the model, write a report file

Or use: python -m slm <command>"""


def run(cmd, argv):
    """Dispatch a CLI command. Returns an exit code."""
    sys.argv = argv

    if cmd == "prepare":
        from slm.prepare_data import prepare
        prepare()

    elif cmd == "train":
        from slm.train import train
        train()

    elif cmd == "translate":
        if not os.path.exists(os.path.join("checkpoints", "best_model.pt")):
            print("No trained model found. Run:\n")
            print("  python main.py prepare")
            print("  python main.py train")
            return 1
        from slm.translate import main as translate_main
        translate_main()

    elif cmd == "benchmark":
        from slm.benchmark import main as benchmark_main
        benchmark_main()

    else:
        print(f"Unknown command: {cmd}")
        print("Run 'python main.py' for usage.")
        return 1

    return 0


def main():
    if len(sys.argv) < 2:
        print(USAGE)
        return 0
    return run(sys.argv[1], sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
