from __future__ import annotations

from pathlib import Path

import yaml

from app.config import CoordinatorSettings
from app.coordinator import create_coordinator_app


def main() -> None:
    app = create_coordinator_app(
        CoordinatorSettings(sharding_mode="consistent", db_path=":memory:", enable_background_tasks=False)
    )
    schema = app.openapi()
    output_path = Path("openapi.yaml")
    output_path.write_text(
        yaml.safe_dump(schema, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(f"Exported OpenAPI {schema.get('openapi')} spec to {output_path}")


if __name__ == "__main__":
    main()