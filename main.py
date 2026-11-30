"""
main.py
=======
Startpunkt för det fristående delningsfilterprogrammet.
"""

import sys
from PyQt6.QtWidgets import QApplication
from ui import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Passivt Delningsfilter - Realtidssimulator")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())