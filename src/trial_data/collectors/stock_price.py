"""Stock price collector using yfinance.

Fetches daily stock price data for event-window analysis around clinical
trial milestones. This is NOT a standard RawFetch collector — stock prices
are time-series data, not documents.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

from trial_data.models.extraction import StockPricePoint

logger = logging.getLogger(__name__)


def _import_yfinance():
    """Import yfinance with a helpful error message if not installed."""
    try:
        import yfinance as yf

        return yf
    except ImportError:
        raise ImportError(
            "yfinance is required for stock price collection. "
            "Install it with: uv pip install yfinance"
        )


class StockPriceCollector:
    """Collector for daily stock price data via yfinance.

    Unlike other collectors that yield RawFetch objects, this returns
    structured StockPricePoint models directly — stock prices are
    time-series data, not documents.
    """

    def get_history(
        self,
        ticker: str,
        start: date,
        end: date,
    ) -> list[StockPricePoint]:
        """Fetch daily stock prices for a date range.

        Parameters
        ----------
        ticker:
            Stock ticker symbol (e.g., "AZN" for AstraZeneca).
        start:
            Start date (inclusive).
        end:
            End date (inclusive).

        Returns
        -------
        list[StockPricePoint]
            Daily price points sorted by date ascending.
        """
        yf = _import_yfinance()

        # yfinance end date is exclusive, so add one day
        end_exclusive = end + timedelta(days=1)

        logger.info("Fetching %s stock prices from %s to %s", ticker, start, end)

        stock = yf.Ticker(ticker)
        df = stock.history(
            start=start.isoformat(),
            end=end_exclusive.isoformat(),
            auto_adjust=True,
        )

        if df.empty:
            logger.warning("No stock price data returned for %s (%s to %s)", ticker, start, end)
            return []

        points: list[StockPricePoint] = []
        for idx, row in df.iterrows():
            price_date = idx.date() if hasattr(idx, "date") else idx
            points.append(
                StockPricePoint(
                    date=price_date,
                    open=round(float(row["Open"]), 2) if "Open" in row else None,
                    close=round(float(row["Close"]), 2),
                    high=round(float(row["High"]), 2) if "High" in row else None,
                    low=round(float(row["Low"]), 2) if "Low" in row else None,
                    volume=int(row["Volume"]) if "Volume" in row else None,
                )
            )

        logger.info("Retrieved %d price points for %s", len(points), ticker)
        return points

    def get_event_window(
        self,
        ticker: str,
        event_date: date,
        window_days: int = 5,
    ) -> list[StockPricePoint]:
        """Fetch stock prices around a specific event date.

        Useful for analyzing market reaction to clinical trial readouts,
        regulatory decisions, or other catalysts.

        Parameters
        ----------
        ticker:
            Stock ticker symbol (e.g., "AZN" for AstraZeneca).
        event_date:
            The date of the event to analyze.
        window_days:
            Number of trading days before and after the event to include.
            Default is 5 (roughly one trading week each side).

        Returns
        -------
        list[StockPricePoint]
            Daily price points in the window, with the event date annotated
            if it falls on a trading day.
        """
        # Use calendar days with a buffer for weekends/holidays
        calendar_buffer = window_days * 2 + 5
        start = event_date - timedelta(days=calendar_buffer)
        end = event_date + timedelta(days=calendar_buffer)

        all_points = self.get_history(ticker, start, end)

        if not all_points:
            return []

        # Find the closest trading day to the event date
        closest_idx = 0
        min_delta = abs((all_points[0].date - event_date).days)
        for i, point in enumerate(all_points):
            delta = abs((point.date - event_date).days)
            if delta < min_delta:
                min_delta = delta
                closest_idx = i

        # Take window_days before and after the closest trading day
        start_idx = max(0, closest_idx - window_days)
        end_idx = min(len(all_points), closest_idx + window_days + 1)
        window_points = all_points[start_idx:end_idx]

        # Annotate the event date point
        for point in window_points:
            if point.date == event_date:
                point.event_description = "event_date"
            elif min_delta > 0 and point.date == all_points[closest_idx].date:
                point.event_description = f"nearest_trading_day (event: {event_date})"

        return window_points
