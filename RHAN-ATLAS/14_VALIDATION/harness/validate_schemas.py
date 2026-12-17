"""Validate RHAN-ATLAS schemas and their positive/negative fixtures.

Uses jsonschema Draft 2020-12 with an explicit format checker.
"""
from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError
from referencing import Registry, Resource

ROOT = Path(__file__).resolve().parents[2]
SCHEMAS = ROOT / "12_SCHEMAS"
FIX = SCHEMAS / "fixtures"


def load_json(path: Path) -> object:
    return json.loads(path.read_text())


def main() -> int:
    schema_paths = sorted(SCHEMAS.glob("*.schema.json"))
    schemas = {p.name: load_json(p) for p in schema_paths}

    # Build a registry keyed by each schema's $id so relative $refs resolve.
    resources = []
    for p, schema in zip(schema_paths, schemas.values()):
        sid = schema.get("$id", f"https://rhan.local/schemas/{p.name}")
        resources.append((sid, Resource.from_contents(schema)))
    registry = Registry().with_resources(resources)

    print(f"Loaded {len(schemas)} schemas.")

    # 1. Metaschema validation.
    for p, schema in zip(schema_paths, schemas.values()):
        try:
            Draft202012Validator.check_schema(schema)
            print(f"META OK   {p.name}")
        except SchemaError as exc:
            print(f"META FAIL {p.name}: {exc.message}")
            return 1

    # 2. Reference resolution smoke test: instantiate a validator for each schema.
    validators = {}
    for p, schema in zip(schema_paths, schemas.values()):
        sid = schema.get("$id", f"https://rhan.local/schemas/{p.name}")
        try:
            validators[p.stem.replace(".schema", "")] = Draft202012Validator(
                schema, format_checker=FormatChecker(), registry=registry
            )
            print(f"REF OK    {p.name}")
        except Exception as exc:
            print(f"REF FAIL  {p.name}: {exc}")
            return 1

    # 3. Positive fixtures must validate.
    pos_dir = FIX / "positive"
    neg_dir = FIX / "negative"
    failures = 0
    for name in sorted(schemas):
        stem = name.replace(".schema.json", "")
        v = validators[stem]
        pos_path = pos_dir / f"{stem}.json"
        try:
            instance = load_json(pos_path)
        except FileNotFoundError:
            print(f"POS MISSING {pos_path}")
            failures += 1
            continue
        errors = sorted(v.iter_errors(instance), key=lambda e: list(e.path))
        if errors:
            failures += 1
            print(f"POS FAIL  {stem}:")
            for e in errors:
                print(f"  - {e.message} at {list(e.path)}")
        else:
            print(f"POS OK    {stem}")

    # 4. Negative fixtures must fail.
    for name in sorted(schemas):
        stem = name.replace(".schema.json", "")
        v = validators[stem]
        neg_path = neg_dir / f"{stem}.json"
        try:
            instance = load_json(neg_path)
        except FileNotFoundError:
            print(f"NEG MISSING {neg_path}")
            failures += 1
            continue
        errors = list(v.iter_errors(instance))
        if errors:
            print(f"NEG OK    {stem} ({len(errors)} error(s); first: {errors[0].message})")
        else:
            failures += 1
            print(f"NEG FAIL  {stem}: negative fixture unexpectedly validated")

    if failures:
        print(f"\n{failures} fixture failure(s).")
        return 1
    print("\nAll schema, reference, positive, and negative checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
