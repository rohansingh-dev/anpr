"""Compares answers of the server with its own description, /v1/openapi.json (no third-party
packages). Used by company_api_check.py: whatever that check calls must be described there.
"""
from __future__ import annotations

import json

TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


def is_type(value, name: str) -> bool:
    if name in ("integer", "number"):
        return isinstance(value, int if name == "integer" else (int, float)) and not isinstance(value, bool)
    return isinstance(value, TYPES[name])


class Description:
    def __init__(self, document: dict):
        self.document = document

    def follow(self, node: dict) -> dict:
        while "$ref" in node:
            path, node = node["$ref"].split("/")[1:], self.document
            for part in path:
                node = node[part]
        return node

    def operation(self, method: str, path: str) -> dict | None:
        path, paths = path.split("?")[0], self.document["paths"]
        if path not in paths:
            parts = path.split("/")
            fits = [p for p in paths if len(p.split("/")) == len(parts) and all(a == b or a.startswith("{") for a, b in zip(p.split("/"), parts))]
            if not fits:
                return None
            path = fits[0]
        return paths[path].get(method.lower())

    def members(self, schema: dict) -> tuple[dict, bool]:
        """All members a value may have, and whether it may have others."""
        schema = self.follow(schema)
        known, others = dict(schema.get("properties", {})), "additionalProperties" in schema
        for part in schema.get("allOf", []):
            more, open_ = self.members(part)
            known |= more
            others |= open_
        return known, others or not known

    def differences(self, value, schema: dict, at: str = "answer", whole: bool = True) -> list[str]:
        schema = self.follow(schema)
        types = schema.get("type", [])
        types = [types] if isinstance(types, str) else types
        if types and not any(is_type(value, t) for t in types):
            return [f"{at} is {json.dumps(value)[:60]}, not {' or '.join(types)}"]
        out = []
        if "enum" in schema and value not in schema["enum"]:
            out.append(f"{at} is {value!r}, not one of {schema['enum']}")
        if "anyOf" in schema:
            tried = [self.differences(value, s, at) for s in schema["anyOf"]]
            if all(tried):
                out += min(tried, key=len)
        for part in schema.get("allOf", []):
            out += self.differences(value, part, at, whole=False)
        if isinstance(value, dict):
            out += [f"{at}.{name} is missing" for name in schema.get("required", []) if name not in value]
            for name, v in value.items():
                if name in schema.get("properties", {}):
                    out += self.differences(v, schema["properties"][name], f"{at}.{name}")
            if whole:
                known, others = self.members(schema)
                out += [f"{at}.{name} is not described" for name in value if name not in known and not others]
        if isinstance(value, list) and "items" in schema:
            for v in value:
                out += self.differences(v, schema["items"], f"{at}[]")
        return out

    def compare(self, answers) -> list[str]:
        """`answers`: (method, path, status, JSON body). Returns every difference once."""
        out = {}
        for method, path, status, body in answers:
            call = f"{method} {path.split('?')[0]}"
            operation = self.operation(method, path)
            if operation is None:
                if status not in (403, 404, 405):
                    out[f"{call} is not described"] = None
                continue
            response = operation["responses"].get(str(status))
            if response is None:
                out[f"{call}: status {status} is not described"] = None
                continue
            content = self.follow(response).get("content", {}).get("application/json")
            if content:
                for d in self.differences(body, content["schema"]):
                    out[f"{call} {status}: {d}"] = None
        return list(out)
