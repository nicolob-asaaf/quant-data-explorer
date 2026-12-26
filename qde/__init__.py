"""Quantitative Data Explorer: understand, check, plot and clean unfamiliar data.

    import qde

    d = qde.load("prices.csv")     # or qde.explore(df)
    d.overview()                   # what is this?
    d.issues()                     # what is wrong?
    d.clean()                      # apply the safe fixes
    d.df                           # the cleaned DataFrame

``qde.help()`` lists every command.
"""

from .api import Explorer, check_merge, compare, concat, explore, help, load, schemas  # noqa: A004
from .loading import LoadError
from .operations import OperationError

__version__ = "2.0.0"
__all__ = ["Explorer", "LoadError", "OperationError", "check_merge", "compare", "concat", "explore", "help", "load", "schemas"]
