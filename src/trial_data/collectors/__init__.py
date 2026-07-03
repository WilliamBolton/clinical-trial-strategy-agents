"""Data collectors from various sources."""

from trial_data.collectors.aact import AACTCollector
from trial_data.collectors.clinicaltrials import ClinicalTrialsCollector
from trial_data.collectors.dailymed import DailyMedCollector
from trial_data.collectors.dataset_ingest import DatasetIngestor
from trial_data.collectors.drugs_at_fda import DrugsAtFDACollector
from trial_data.collectors.ema import EMACollector
from trial_data.collectors.ema_epar import EMAEPARCollector
from trial_data.collectors.fda_designations import FDADesignationsCollector
from trial_data.collectors.gdelt import GDELTCollector
from trial_data.collectors.openalex import OpenAlexCollector
from trial_data.collectors.openfda import OpenFDACollector
from trial_data.collectors.patentsview import PatentsViewCollector
from trial_data.collectors.pubchem import PubChemCollector
from trial_data.collectors.pubmed import PubMedCollector
from trial_data.collectors.research import ResearchCollector
from trial_data.collectors.search_backends import (
    OpenAISearchBackend,
    SearchBackend,
    TavilySearchBackend,
    create_search_backend,
)
from trial_data.collectors.sec_edgar import SECEdgarCollector
from trial_data.collectors.stock_price import StockPriceCollector

__all__ = [
    "AACTCollector",
    "ClinicalTrialsCollector",
    "DailyMedCollector",
    "DatasetIngestor",
    "DrugsAtFDACollector",
    "EMACollector",
    "EMAEPARCollector",
    "FDADesignationsCollector",
    "GDELTCollector",
    "OpenAISearchBackend",
    "OpenAlexCollector",
    "OpenFDACollector",
    "PatentsViewCollector",
    "PubChemCollector",
    "PubMedCollector",
    "ResearchCollector",
    "SECEdgarCollector",
    "SearchBackend",
    "StockPriceCollector",
    "TavilySearchBackend",
    "create_search_backend",
]

# Lazy imports for collectors that may not be fully set up yet
def __getattr__(name: str):
    if name == "ESMOGuidelinesCollector":
        from trial_data.collectors.esmo_guidelines import ESMOGuidelinesCollector
        return ESMOGuidelinesCollector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
