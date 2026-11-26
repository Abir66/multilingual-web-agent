import sys

from .cli import main

sys.stdout.reconfigure(line_buffering=True)   # progress lines show up at once, also in a log file
main()
