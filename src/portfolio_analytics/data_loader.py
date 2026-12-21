"""Collecte et préparation des données de marché.

Ce module télécharge les prix de clôture ajustés via yfinance,
les nettoie et contrôle leur qualité.

Flux principal (voir `load_prices`) :
    validation des paramètres
    -> lecture du cache local, ou téléchargement
    -> nettoyage des jours incomplets
    -> contrôle qualité (prix figés)
    -> prix prêts pour l'analyse
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# Dossier du cache, relatif au dossier depuis lequel le code est lancé
DEFAULT_CACHE_DIR = Path("data")

# Au-delà de 5 % de jours supprimés au nettoyage, on prévient l'utilisateur
MAX_DROPPED_RATIO = 0.05


class DataLoadError(Exception):
    """Levée quand les données ne peuvent pas être obtenues ou sont inutilisables."""


def validate_inputs(
    tickers: Sequence[str], start: str, end: str
) -> tuple[list[str], pd.Timestamp, pd.Timestamp]:
    """Vérifie et normalise les paramètres de téléchargement.

    Args:
        tickers: Liste de symboles boursiers, par exemple ["AAPL", "MSFT"].
        start: Date de début (incluse), format "AAAA-MM-JJ".
        end: Date de fin (exclue), format "AAAA-MM-JJ".

    Returns:
        Les tickers nettoyés (majuscules, sans espaces ni doublons)
        et les deux dates converties en Timestamp.

    Raises:
        ValueError: Si un paramètre est invalide.
    """
    # Piège classique : une chaîne est aussi une séquence ("AAPL" -> "A", "A", "P", "L")
    if isinstance(tickers, str):
        raise ValueError("tickers doit être une liste de symboles, pas une chaîne unique.")

    cleaned: list[str] = []
    for ticker in tickers:
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError(f"Ticker invalide : {ticker!r}")
        symbol = ticker.strip().upper()
        if symbol not in cleaned:  # supprime les doublons en gardant l'ordre
            cleaned.append(symbol)

    if not cleaned:
        raise ValueError("La liste des tickers est vide.")

    try:
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
    except ValueError as error:
        raise ValueError(f"Date invalide : {error}") from error

    if start_ts >= end_ts:
        raise ValueError(f"La date de début ({start}) doit précéder la date de fin ({end}).")

    return cleaned, start_ts, end_ts


def download_prices(
    tickers: list[str], start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Télécharge les prix de clôture ajustés depuis Yahoo Finance.

    Les tickers pour lesquels aucune donnée n'est reçue sont ignorés
    avec un avertissement.

    Returns:
        DataFrame indexé par date, une colonne par ticker valide.
        Peut contenir des NaN (jours fériés différents selon les marchés).

    Raises:
        DataLoadError: Si le téléchargement échoue ou si aucun ticker n'est valide.
    """
    logger.info(
        "Téléchargement de %d ticker(s) du %s au %s", len(tickers), start.date(), end.date()
    )
    try:
        raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    except Exception as error:  # noqa: BLE001 - yfinance peut lever des erreurs très variées
        raise DataLoadError(f"Échec du téléchargement : {error}") from error

    if raw is None or raw.empty:
        raise DataLoadError("Aucune donnée reçue (réseau, tickers invalides ou limite Yahoo).")

    # yfinance renvoie des colonnes à deux niveaux (donnée, ticker) : on garde "Close"
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})

    # Un ticker absent ou entièrement vide signifie un échec (symbole inexistant, etc.)
    failed = [t for t in tickers if t not in prices.columns or prices[t].isna().all()]
    if failed:
        logger.warning("Tickers ignorés (aucune donnée reçue) : %s", ", ".join(failed))

    valid = [t for t in tickers if t not in failed]
    if not valid:
        raise DataLoadError("Aucun ticker n'a pu être téléchargé.")

    prices = prices[valid]  # garde l'ordre demandé par l'utilisateur
    prices.index = pd.to_datetime(prices.index)
    prices.index.name = "Date"
    prices.columns.name = None  # retire l'étiquette "Ticker" héritée de yfinance
    return prices.sort_index()


def clean_prices(
    prices: pd.DataFrame, max_dropped_ratio: float = MAX_DROPPED_RATIO
) -> pd.DataFrame:
    """Supprime les jours où au moins un actif n'a pas de prix.

    On supprime plutôt que de remplir : recopier le prix de la veille créerait
    de faux rendements nuls, et interpoler utiliserait des prix futurs.

    Raises:
        DataLoadError: S'il reste moins de 2 jours (impossible de calculer un rendement).
    """
    n_before = len(prices)
    cleaned = prices.dropna(how="any")

    if len(cleaned) < 2:
        raise DataLoadError(
            "Moins de 2 jours communs à tous les actifs : impossible de calculer des rendements."
        )

    n_dropped = n_before - len(cleaned)
    ratio = n_dropped / n_before
    logger.info(
        "Nettoyage : %d jour(s) incomplet(s) supprimé(s) sur %d (%.1f %%)",
        n_dropped,
        n_before,
        ratio * 100,
    )
    if ratio > max_dropped_ratio:
        logger.warning(
            "Plus de %.0f %% des jours ont été supprimés : un actif a peut-être un "
            "historique plus court que la période demandée (introduction en bourse récente ?).",
            max_dropped_ratio * 100,
        )
    return cleaned


def find_stale_prices(prices: pd.DataFrame) -> dict[str, list[pd.Timestamp]]:
    """Repère les prix strictement identiques à ceux de la veille.

    Un prix figé peut indiquer une donnée manquante recopiée par la source.
    La fonction signale sans corriger : la décision revient à l'analyste.

    Returns:
        Dictionnaire {ticker: liste des dates suspectes}, uniquement pour
        les tickers concernés.
    """
    stale: dict[str, list[pd.Timestamp]] = {}
    for ticker in prices.columns:
        series = prices[ticker].dropna()
        suspect_dates = series.index[series.diff() == 0]
        if len(suspect_dates) > 0:
            stale[ticker] = list(suspect_dates)
            logger.warning(
                "%s : %d prix identique(s) à la veille (données possiblement figées).",
                ticker,
                len(suspect_dates),
            )
    return stale


def _cache_path(
    cache_dir: Path, tickers: list[str], start: pd.Timestamp, end: pd.Timestamp
) -> Path:
    """Construit le nom du fichier de cache à partir des paramètres de la requête."""
    name = f"prices_{'-'.join(sorted(tickers))}_{start.date()}_{end.date()}.csv"
    return cache_dir / name


def load_prices(
    tickers: Sequence[str],
    start: str,
    end: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Point d'entrée principal : renvoie des prix propres, prêts pour l'analyse.

    Args:
        tickers: Liste de symboles boursiers.
        start: Date de début (incluse), format "AAAA-MM-JJ".
        end: Date de fin (exclue), format "AAAA-MM-JJ".
        cache_dir: Dossier où enregistrer les données téléchargées.
        use_cache: Si False, retélécharge systématiquement.

    Returns:
        DataFrame des prix de clôture ajustés, sans valeur manquante,
        indexé par date, une colonne par ticker.

    Raises:
        ValueError: Paramètres invalides.
        DataLoadError: Données impossibles à obtenir ou inutilisables.
    """
    symbols, start_ts, end_ts = validate_inputs(tickers, start, end)
    cache_file = _cache_path(cache_dir, symbols, start_ts, end_ts)

    if use_cache and cache_file.exists():
        logger.info("Lecture du cache : %s", cache_file)
        raw_prices = pd.read_csv(cache_file, index_col="Date", parse_dates=True)
    else:
        raw_prices = download_prices(symbols, start_ts, end_ts)
        if use_cache:
            cache_dir.mkdir(parents=True, exist_ok=True)
            raw_prices.to_csv(cache_file)
            logger.info("Données enregistrées dans le cache : %s", cache_file)

    prices = clean_prices(raw_prices)
    find_stale_prices(prices)
    return prices