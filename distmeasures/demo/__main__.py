# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""``python -m distmeasures.demo``: start the interactive menu.

The demo is a package with this file, not a single module, because the
distmeasures package imports the demo on startup. ``python -m`` runs its target
as ``__main__``; when the target was that same module, runpy found it already
in ``sys.modules``, printed a RuntimeWarning before the menu, and executed a
second copy of it. A package's ``__main__`` is never imported by anything else.
"""

from . import demo

demo()
