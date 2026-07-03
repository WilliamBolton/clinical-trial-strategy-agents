"""Event and event log storage."""

import json
from datetime import datetime
from pathlib import Path

from trial_data.models.derived import AssetGraph
from trial_data.models.event import Event, EventLog
from trial_data.storage.layout import StorageLayout


class EventStorage:
    """Storage operations for events and event logs."""

    def __init__(self, layout: StorageLayout):
        self.layout = layout

    # Individual events
    def save_event(self, event: Event) -> Path:
        """Save individual event to disk."""
        path = self.layout.event_path(event.asset_slug, event.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(event.model_dump_json(indent=2))
        return path

    def load_event(self, slug: str, event_id: str) -> Event:
        """Load individual event from disk."""
        path = self.layout.event_path(slug, event_id)
        if not path.exists():
            raise FileNotFoundError(f"Event not found: {event_id}")
        data = json.loads(path.read_text())
        return Event(**data)

    def event_exists(self, slug: str, event_id: str) -> bool:
        """Check if event exists."""
        return self.layout.event_path(slug, event_id).exists()

    # Event log
    def save_log(self, event_log: EventLog) -> Path:
        """Save event log to disk."""
        path = self.layout.event_log_path(event_log.asset_slug)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(event_log.model_dump_json(indent=2))
        return path

    def load_log(self, slug: str) -> EventLog:
        """Load event log from disk."""
        path = self.layout.event_log_path(slug)
        if not path.exists():
            # Return empty log if none exists
            return EventLog(asset_slug=slug)
        data = json.loads(path.read_text())
        return EventLog(**data)

    def append_event(self, slug: str, event: Event) -> None:
        """Append event to log and save individual event."""
        # Save individual event
        self.save_event(event)

        # Update log
        log = self.load_log(slug)
        log.append(event)
        self.save_log(log)

    def list_events(self, slug: str) -> list[Event]:
        """List all events for an asset."""
        log = self.load_log(slug)
        return log.events

    def get_event_count(self, slug: str) -> int:
        """Get number of events for an asset."""
        log = self.load_log(slug)
        return len(log.events)

    # Derived graph
    def save_graph(self, graph: AssetGraph) -> Path:
        """Save asset graph to disk."""
        path = self.layout.graph_path(graph.asset_slug)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(graph.model_dump_json(indent=2))
        return path

    def load_graph(self, slug: str) -> AssetGraph | None:
        """Load asset graph from disk."""
        path = self.layout.graph_path(slug)
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        return AssetGraph(**data)

    # Snapshots for diffing
    def save_snapshot(self, slug: str, label: str | None = None) -> str:
        """Create a timestamped snapshot of the event log."""
        timestamp = datetime.utcnow().isoformat().replace(":", "-")
        snapshot_id = label or timestamp

        log = self.load_log(slug)
        snapshots_dir = self.layout.snapshots_dir(slug)
        snapshots_dir.mkdir(parents=True, exist_ok=True)

        snapshot_path = snapshots_dir / f"{snapshot_id}.json"
        snapshot_path.write_text(log.model_dump_json(indent=2))

        return snapshot_id

    def load_snapshot(self, slug: str, snapshot_id: str) -> EventLog:
        """Load a snapshot."""
        snapshot_path = self.layout.snapshots_dir(slug) / f"{snapshot_id}.json"
        if not snapshot_path.exists():
            raise FileNotFoundError(f"Snapshot not found: {snapshot_id}")
        data = json.loads(snapshot_path.read_text())
        return EventLog(**data)

    def list_snapshots(self, slug: str) -> list[str]:
        """List all snapshot IDs for an asset."""
        snapshots_dir = self.layout.snapshots_dir(slug)
        if not snapshots_dir.exists():
            return []
        return [p.stem for p in snapshots_dir.glob("*.json")]
