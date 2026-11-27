"""
Nifty 50 bot - start here.

    python nifty50_bot.py              opens the dashboard (paper bot, 5-min view, overnight, news)
    python nifty50_bot.py --help       all other commands

The code lives in the niftybot/ package; this file only starts it.
"""
import sys
import types

import niftybot as _pkg
from niftybot import *  # noqa: F401,F403  (lets older scripts and the tests use nifty50_bot.<name>)


class _Module(types.ModuleType):
    """Setting nifty50_bot.X changes X in every niftybot module, as it did when this was one file."""

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if not name.startswith("__"):
            _pkg.config.rebind(**{name: value})


sys.modules[__name__].__class__ = _Module

if __name__ == "__main__":
    main()  # noqa: F405
