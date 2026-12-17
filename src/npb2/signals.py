from __future__ import annotations

import pandas as pd


def decision_frame_from_completed_indicators(indicators: pd.DataFrame) -> pd.DataFrame:
    """Align completed-bar indicators to the next session's decision timestamp.

    Row t in the returned frame contains values known at the end of t-1.
    The caller must execute those decisions against the unshifted market bar t.
    """
    if not indicators.index.is_monotonic_increasing:
        raise ValueError("Indicator index must be chronological")
    if indicators.index.has_duplicates:
        raise ValueError("Indicator index must be unique")
    return indicators.shift(1)
