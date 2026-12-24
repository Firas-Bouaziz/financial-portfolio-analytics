"""Vérifie que l'environnement du projet est correctement installé.

Le script contrôle deux choses :
1. Chaque bibliothèque nécessaire est installée (et affiche sa version).
2. yfinance arrive réellement à télécharger des données depuis Yahoo Finance.

Usage (depuis la racine du projet, venv activé) :
    python scripts/check_environment.py
"""

import sys
from importlib.metadata import PackageNotFoundError, version

# Bibliothèques indispensables au projet
REQUIRED_PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "statsmodels",
    "yfinance",
    "matplotlib",
    "plotly",
    "streamlit",
    "pytest",
    "ruff",
    "mypy",
]


def check_packages() -> list[str]:
    """Affiche la version de chaque bibliothèque et renvoie la liste des manquantes."""
    missing: list[str] = []
    for package in REQUIRED_PACKAGES:
        try:
            print(f"  [OK]      {package:<12} {version(package)}")
        except PackageNotFoundError:
            print(f"  [MANQUE]  {package:<12} non installé")
            missing.append(package)
    return missing


def check_yfinance_download() -> bool:
    """Télécharge 5 jours de prix de l'ETF SPY pour vérifier l'accès aux données."""
    import yfinance as yf

    try:
        data = yf.download("SPY", period="5d", auto_adjust=True, progress=False)
    except Exception as error:  # noqa: BLE001 - on veut afficher toute erreur réseau
        print(f"  [ERREUR]  Téléchargement impossible : {error}")
        return False

    if data is None or data.empty:
        print("  [ERREUR]  Aucune donnée reçue (réseau ou limite de Yahoo Finance).")
        return False

    print(f"  [OK]      {len(data)} jours reçus pour SPY. Derniers prix de clôture :")
    print(data["Close"].tail(3).to_string())
    return True


def main() -> int:
    """Lance toutes les vérifications. Renvoie 0 si tout va bien, 1 sinon."""
    print(f"Python {sys.version.split()[0]}")
    print(f"Exécutable : {sys.executable}\n")

    print("1. Bibliothèques installées")
    missing = check_packages()

    print("\n2. Accès aux données de marché (yfinance)")
    download_ok = check_yfinance_download()

    print()
    if missing or not download_ok:
        print("Résultat : environnement INCOMPLET.")
        return 1
    print("Résultat : environnement prêt.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
