"""Entry point: ``python -m rushhour ...`` (see rushhour/cli.py)."""
import sys

from .cli import main

main(sys.argv[1:])
