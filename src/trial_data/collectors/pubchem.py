"""PubChem PUG REST collector for compound data."""

import json
from collections.abc import Iterator
from typing import Any

from rich.console import Console

from trial_data.models.asset import Asset
from trial_data.models.evidence import (
    CompoundMetadata,
    EvidenceItem,
    EvidenceType,
)
from trial_data.models.provenance import Provenance, RawFetch
from trial_data.utils.http import HttpClient
from trial_data.utils.rate_limiter import RateLimit

PUBCHEM_API_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"

console = Console()


class PubChemCollector:
    """
    Collector for PubChem PUG REST API.

    Resolves drug names to PubChem CIDs and fetches compound properties,
    synonyms, and cross-references.

    API docs: https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest

    Rate limit: Max 5 requests/second.
    """

    def __init__(self, client: HttpClient | None = None):
        self.client = client or HttpClient(
            rate_limit=RateLimit.pubchem(),
            user_agent="TrialTimelinesBot/1.0 (research; clinical-trial-timeline-builder)",
        )
        self._owns_client = client is None

    def close(self) -> None:
        """Close the HTTP client if we own it."""
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> "PubChemCollector":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def resolve_name_to_cid(self, name: str) -> tuple[int | None, Provenance | None]:
        """
        Resolve a compound name to a PubChem CID.

        Returns (cid, provenance) or (None, None) if not found.
        """
        url = f"{PUBCHEM_API_BASE}/compound/name/{name}/cids/JSON"

        try:
            data, provenance = self.client.fetch_json(url)
        except Exception as e:
            console.print(f"[yellow]Warning: PubChem CID lookup failed for '{name}': {e}[/yellow]")
            return None, None

        cid_list = data.get("IdentifierList", {}).get("CID", [])
        if not cid_list:
            return None, None

        # First CID is typically the best match
        return cid_list[0], provenance

    def get_compound_properties(
        self,
        cid: int,
    ) -> tuple[dict[str, Any] | None, Provenance | None]:
        """
        Fetch compound properties for a given CID.

        Returns (properties_dict, provenance) or (None, None) on failure.
        """
        url = f"{PUBCHEM_API_BASE}/compound/cid/{cid}/JSON"

        try:
            data, provenance = self.client.fetch_json(url)
        except Exception as e:
            console.print(
                f"[yellow]Warning: PubChem properties fetch failed for CID {cid}: {e}[/yellow]"
            )
            return None, None

        compounds = data.get("PC_Compounds", [])
        if not compounds:
            return None, None

        return compounds[0], provenance

    def get_compound_synonyms(
        self,
        cid: int,
    ) -> tuple[list[str], Provenance | None]:
        """
        Fetch all synonyms for a given CID.

        Returns (synonyms_list, provenance).
        """
        url = f"{PUBCHEM_API_BASE}/compound/cid/{cid}/synonyms/JSON"

        try:
            data, provenance = self.client.fetch_json(url)
        except Exception as e:
            console.print(
                f"[yellow]Warning: PubChem synonyms fetch failed for CID {cid}: {e}[/yellow]"
            )
            return [], None

        info_list = data.get("InformationList", {}).get("Information", [])
        if not info_list:
            return [], provenance

        return info_list[0].get("Synonym", []), provenance

    def get_compound_xrefs(
        self,
        cid: int,
    ) -> tuple[dict[str, list[str]], Provenance | None]:
        """
        Fetch cross-references (registry IDs) for a given CID.

        Returns (xrefs_dict, provenance).
        """
        url = f"{PUBCHEM_API_BASE}/compound/cid/{cid}/xrefs/RegistryID/JSON"

        try:
            data, provenance = self.client.fetch_json(url)
        except Exception as e:
            console.print(
                f"[yellow]Warning: PubChem xrefs fetch failed for CID {cid}: {e}[/yellow]"
            )
            return {}, None

        info_list = data.get("InformationList", {}).get("Information", [])
        if not info_list:
            return {}, provenance

        registry_ids = info_list[0].get("RegistryID", [])
        return {"RegistryID": registry_ids}, provenance

    def collect_for_asset(
        self,
        asset: Asset,
        max_per_query: int = 10,
        **kwargs: Any,
    ) -> Iterator[RawFetch]:
        """
        Collect PubChem compound data for an asset.

        Resolves the drug name to a CID, then fetches properties, synonyms,
        and cross-references.  Merges all data into a single RawFetch per
        unique CID.

        Yields RawFetch objects.
        """
        seen_cids: set[int] = set()

        for name in asset.get_all_names():
            console.print(f"[dim]Resolving PubChem CID for: {name}[/dim]")

            cid, cid_provenance = self.resolve_name_to_cid(name)
            if cid is None or cid in seen_cids:
                continue
            seen_cids.add(cid)

            console.print(f"[dim]Fetching PubChem compound data for CID {cid}[/dim]")

            # Fetch properties
            properties, props_provenance = self.get_compound_properties(cid)

            # Fetch synonyms
            synonyms, _ = self.get_compound_synonyms(cid)

            # Fetch cross-references
            xrefs, _ = self.get_compound_xrefs(cid)

            # Merge into a single record
            compound_record: dict[str, Any] = {
                "cid": cid,
                "resolved_name": name,
                "properties": properties or {},
                "synonyms": synonyms,
                "xrefs": xrefs,
            }

            # Use the properties provenance if available, else the CID lookup provenance
            provenance = props_provenance or cid_provenance
            if provenance is None:
                continue

            content = json.dumps(compound_record).encode("utf-8")
            yield RawFetch(
                provenance=provenance,
                content=content,
                source_type="pubchem",
            )

    def raw_to_evidence(
        self,
        raw_data: dict[str, Any],
        asset_slug: str,
        provenance: Provenance,
    ) -> EvidenceItem:
        """Convert raw PubChem compound data to EvidenceItem."""
        cid = raw_data.get("cid")
        resolved_name = raw_data.get("resolved_name", "")
        synonyms = raw_data.get("synonyms", [])
        xrefs = raw_data.get("xrefs", {})
        properties = raw_data.get("properties", {})

        # Extract key fields from the PubChem compound record.
        # The PC_Compounds structure stores properties in a list of dicts
        # keyed by "urn" labels.  We extract the most useful ones.
        iupac_name: str | None = None
        molecular_formula: str | None = None
        molecular_weight: float | None = None
        canonical_smiles: str | None = None
        inchi_key: str | None = None

        props_list = properties.get("props", [])
        if isinstance(props_list, list):
            for prop in props_list:
                urn = prop.get("urn", {})
                label = urn.get("label", "")
                name_field = urn.get("name", "")
                value = prop.get("value", {})

                if label == "IUPAC Name" and name_field == "Preferred":
                    iupac_name = value.get("sval")
                elif label == "Molecular Formula":
                    molecular_formula = value.get("sval")
                elif label == "Molecular Weight":
                    mw = value.get("fval") or value.get("sval")
                    if mw is not None:
                        try:
                            molecular_weight = float(mw)
                        except (ValueError, TypeError):
                            pass
                elif label == "SMILES" and name_field == "Canonical":
                    canonical_smiles = value.get("sval")
                elif label == "InChIKey":
                    inchi_key = value.get("sval")

        metadata = CompoundMetadata(
            pubchem_cid=cid,
            iupac_name=iupac_name,
            molecular_formula=molecular_formula,
            molecular_weight=molecular_weight,
            canonical_smiles=canonical_smiles,
            inchi_key=inchi_key,
            synonyms=synonyms[:100],  # Limit to first 100 synonyms
            xrefs=xrefs,
        )

        title = f"PubChem CID {cid}"
        if resolved_name:
            title = f"{resolved_name} (PubChem CID {cid})"

        url = f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}" if cid else ""

        return EvidenceItem.create(
            evidence_type=EvidenceType.COMPOUND_DATA,
            title=title,
            url=url,
            asset_slug=asset_slug,
            provenance=provenance,
            metadata=metadata,
        )
