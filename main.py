# -*- coding: utf-8 -*-
"""
Pendule de Foucault — point d'entrée du projet PyCharm.

▶  Lancer : clic droit sur main.py > Run 'main'  (ou Maj+F10)
   ou choisir la configuration « Pendule de Foucault » en haut à droite.

Au premier lancement, NumPy et Matplotlib sont installés automatiquement
dans l'environnement virtuel du projet (.venv) s'ils sont absents.
La simulation elle-même se trouve dans foucault_pendule.py.
"""
import importlib.util
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REQUIREMENTS = os.path.join(HERE, "requirements.txt")


def _utf8_console():
    """Accents, φ, °… lisibles dans la console PyCharm sous Windows."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _ensure_dependencies():
    missing = [m for m in ("numpy", "matplotlib") if importlib.util.find_spec(m) is None]
    if not missing:
        return
    print(f"Bibliothèques manquantes : {', '.join(missing)}")
    print(f"Installation dans l'environnement du projet : {sys.executable}\n")
    cmd = [sys.executable, "-m", "pip", "install"]
    cmd += ["-r", REQUIREMENTS] if os.path.exists(REQUIREMENTS) else missing
    try:
        subprocess.check_call(cmd)
    except Exception as exc:
        print("\nÉchec de l'installation automatique :", exc)
        print("Dans le terminal PyCharm (Alt+F12), tapez :  pip install -r requirements.txt")
        sys.exit(1)
    importlib.invalidate_caches()
    print("\nInstallation terminée.\n")


def _check_tkinter():
    if "--verif" in sys.argv or "--capture" in sys.argv:
        return
    if importlib.util.find_spec("tkinter") is None:
        print("Attention : tkinter est absent de cette installation de Python.\n"
              "Réinstallez Python depuis python.org en cochant « tcl/tk and IDLE »,\n"
              "ou installez PyQt6 (pip install PyQt6) pour obtenir la fenêtre interactive.")


if __name__ == "__main__":
    _utf8_console()
    _ensure_dependencies()
    _check_tkinter()
    import foucault_pendule
    foucault_pendule.main()
