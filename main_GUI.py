"""
main_GUI.py

Launch the matplotlib GUI viewer for the aircraft 3D-2D reconstruction.

This is the entry point for the interactive app (the viewer itself lives in
``GUI/viewer.py``). It is equivalent to the old ``python GUI/viewer.py``:

    python main_GUI.py [PATH_TO_JSON]

With no argument it opens the default document (the latest output if present,
else the sample input). See also:
    main.py                     -- the solver / algorithm library + a solve CLI
    main_compare_algorithms.py  -- the Monte-Carlo algorithm comparison
"""

import os
import sys

# Make the GUI package importable, then delegate to the viewer's own entry
# point (it reads the optional JSON path from sys.argv and calls plt.show()).
_HERE = os.path.dirname(os.path.abspath(__file__))
_GUI = os.path.join(_HERE, "GUI")
if _GUI not in sys.path:
    sys.path.insert(0, _GUI)

from viewer import main  # noqa: E402


if __name__ == "__main__":
    main()
