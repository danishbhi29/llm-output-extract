"""A small JSON Schema validator (zero dependencies).

Supports the keywords most often used in LLM structured-output schemas:
type, properties, required, additionalProperties, patternProperties, items,
prefixItems, enum, const, minimum, maximum, exclusiveMinimum, exclusiveMaximum,
multipleOf, minLength, maxLength, pattern, minItems, maxItems, uniqueItems,
minProperties, maxProperties, allOf, anyOf, oneOf, not, if/then/else,
dependentRequired, format, and local $ref (#/..., including $defs and definitions).
Unknown keywords and unknown formats are ignored, as the specification allows.
"""
from __future__ import annotations

import ipaddress
import json
import re
from dataclasses import dataclass
from datetime import date
from typing import Any, List
from urllib.parse import urlsplit

__all__ = ["SchemaError", "ValidationError", "validate"]

_MAX_DEPTH = 100
_DATE = r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
_DATE_TIME = re.compile(
    rf"({_DATE})[Tt](?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]"
    r"(?:\.[0-9]+)?(?:[Zz]|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)
_EMAIL_ATOM = r"[A-Za-z0-9!#$%&'*+/=?^_{|}~\x60-]+"
_EMAIL_DOMAIN_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
_EMAIL = re.compile(
    rf"{_EMAIL_ATOM}(?:\.{_EMAIL_ATOM})*@{_EMAIL_DOMAIN_LABEL}(?:\.{_EMAIL_DOMAIN_LABEL})*"
)
_URI = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:(?:[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=-]|%[0-9A-Fa-f]{2})*")
_UUID = re.compile(r"[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}")


class SchemaError(ValueError):
    """The schema itself is invalid or uses an unsupported $ref."""


@dataclass
class ValidationError:
    path: str  # JSON path of the failing value, e.g. "$.items[2].name"
    message: str
    keyword: str

    def __str__(self) -> str:
        return f"{self.path}: {self.message}"


def _type_of(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int):
        return "integer"
    if isinstance(v, float):
        return "integer" if v.is_integer() else "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, list):
        return "array"
    if isinstance(v, dict):
        return "object"
    return type(v).__name__


def _matches_type(v: Any, t: str) -> bool:
    actual = _type_of(v)
    if t == "number":
        return actual in ("number", "integer")
    return actual == t


def _equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    return a == b


def _resolve(root: Any, ref: str) -> Any:
    if ref == "#":
        return root
    if not isinstance(ref, str) or not ref.startswith("#/"):
        raise SchemaError(f"only local $ref values like '#/$defs/name' are supported, got {ref!r}")
    node = root
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        try:
            node = node[int(part)] if isinstance(node, list) else node[part]
        except (KeyError, IndexError, ValueError, TypeError):
            raise SchemaError(f"cannot resolve $ref {ref!r}")
    return node


def _key(k: str) -> str:
    return f".{k}" if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) else f"[{json.dumps(k, ensure_ascii=False)}]"


def _short(v: Any) -> str:
    s = json.dumps(v, ensure_ascii=False)
    return s if len(s) <= 60 else s[:57] + "..."


def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _is_uri(value: str) -> bool:
    if not _URI.fullmatch(value) or value.count("#") > 1:
        return False
    parts = urlsplit(value)
    if parts.scheme in ("http", "https") and not parts.hostname:
        return False
    if parts.netloc.count("@") > 1:
        return False
    if parts.port is not None and not parts.hostname:
        return False
    return not any("[" in part or "]" in part for part in (parts.path, parts.query, parts.fragment))


def _matches_format(value: str, name: str) -> bool:
    try:
        if name == "date":
            return bool(re.fullmatch(_DATE, value) and date.fromisoformat(value))
        if name == "date-time":
            match = _DATE_TIME.fullmatch(value)
            return bool(match and date.fromisoformat(match[1]))
        if name == "email":
            return _EMAIL.fullmatch(value) is not None
        if name == "uri":
            return _is_uri(value)
        if name == "uuid":
            return _UUID.fullmatch(value) is not None
        if name == "ipv4":
            return ipaddress.ip_address(value).version == 4
        if name == "ipv6":
            return "%" not in value and ipaddress.ip_address(value).version == 6
    except ValueError:
        return False
    return True


def _check(v: Any, schema: Any, root: Any, path: str, errs: List[ValidationError], depth: int) -> None:
    if depth > _MAX_DEPTH:
        raise SchemaError("schema nesting or $ref chain too deep")
    if schema is True:
        return
    if schema is False:
        errs.append(ValidationError(path, "no value is allowed here (schema is false)", "false"))
        return
    if not isinstance(schema, dict):
        raise SchemaError(f"schema at {path} must be an object or boolean")

    if "$ref" in schema:
        _check(v, _resolve(root, schema["$ref"]), root, path, errs, depth + 1)

    t = schema.get("type")
    if t is not None:
        types = t if isinstance(t, list) else [t]
        if not all(isinstance(x, str) for x in types):
            raise SchemaError(f"'type' at {path} must be a string or list of strings")
        if not any(_matches_type(v, x) for x in types):
            errs.append(ValidationError(path, f"expected {' or '.join(types)}, got {_type_of(v)}", "type"))
            return

    if "enum" in schema:
        if not any(_equal(v, e) for e in schema["enum"]):
            errs.append(ValidationError(path, f"{_short(v)} is not one of {_short(schema['enum'])}", "enum"))
    if "const" in schema:
        if not _equal(v, schema["const"]):
            errs.append(ValidationError(path, f"{_short(v)} is not equal to {_short(schema['const'])}", "const"))

    if _num(v):
        if _num(schema.get("minimum")) and not v >= schema["minimum"]:
            errs.append(ValidationError(path, f"{_short(v)} must be >= {schema['minimum']}", "minimum"))
        if _num(schema.get("maximum")) and not v <= schema["maximum"]:
            errs.append(ValidationError(path, f"{_short(v)} must be <= {schema['maximum']}", "maximum"))
        em = schema.get("exclusiveMinimum")
        if _num(em) and not v > em:
            errs.append(ValidationError(path, f"{_short(v)} must be > {em}", "exclusiveMinimum"))
        if em is True and _num(schema.get("minimum")) and not v > schema["minimum"]:
            errs.append(ValidationError(path, f"{_short(v)} must be > {schema['minimum']}", "exclusiveMinimum"))
        ex = schema.get("exclusiveMaximum")
        if _num(ex) and not v < ex:
            errs.append(ValidationError(path, f"{_short(v)} must be < {ex}", "exclusiveMaximum"))
        if ex is True and _num(schema.get("maximum")) and not v < schema["maximum"]:
            errs.append(ValidationError(path, f"{_short(v)} must be < {schema['maximum']}", "exclusiveMaximum"))
        m = schema.get("multipleOf")
        if _num(m) and m > 0:
            q = v / m
            if abs(q - round(q)) > 1e-9:
                errs.append(ValidationError(path, f"{_short(v)} is not a multiple of {m}", "multipleOf"))

    if isinstance(v, str):
        if "minLength" in schema and len(v) < schema["minLength"]:
            errs.append(ValidationError(path, f"string is shorter than minLength {schema['minLength']}", "minLength"))
        if "maxLength" in schema and len(v) > schema["maxLength"]:
            errs.append(ValidationError(path, f"string is longer than maxLength {schema['maxLength']}", "maxLength"))
        if "pattern" in schema:
            try:
                ok = re.search(schema["pattern"], v) is not None
            except (re.error, TypeError) as e:
                raise SchemaError(f"invalid pattern {schema['pattern']!r}: {e}")
            if not ok:
                errs.append(ValidationError(path, f"{_short(v)} does not match pattern {schema['pattern']!r}", "pattern"))
        format_name = schema.get("format")
        if isinstance(format_name, str) and not _matches_format(v, format_name):
            errs.append(ValidationError(path, f"{_short(v)} does not match format {format_name!r}", "format"))

    if isinstance(v, list):
        if "minItems" in schema and len(v) < schema["minItems"]:
            errs.append(ValidationError(path, f"array has {len(v)} items, fewer than minItems {schema['minItems']}", "minItems"))
        if "maxItems" in schema and len(v) > schema["maxItems"]:
            errs.append(ValidationError(path, f"array has {len(v)} items, more than maxItems {schema['maxItems']}", "maxItems"))
        if schema.get("uniqueItems") is True:
            for i in range(len(v)):
                if any(_equal(v[i], v[j]) for j in range(i)):
                    errs.append(ValidationError(path, f"array items are not unique (item {i} is repeated)", "uniqueItems"))
                    break
        prefix = schema.get("prefixItems")
        start = 0
        if isinstance(prefix, list):
            for i, sub in enumerate(prefix[: len(v)]):
                _check(v[i], sub, root, f"{path}[{i}]", errs, depth + 1)
            start = len(prefix)
        items = schema.get("items")
        if items is not None:
            for i in range(start, len(v)):
                _check(v[i], items, root, f"{path}[{i}]", errs, depth + 1)

    if isinstance(v, dict):
        for req in schema.get("required", []) or []:
            if req not in v:
                errs.append(ValidationError(path, f"missing required property {req!r}", "required"))
        props = schema.get("properties", {}) or {}
        pats = schema.get("patternProperties", {}) or {}
        for k, sub in props.items():
            if k in v:
                _check(v[k], sub, root, path + _key(k), errs, depth + 1)
        matched = set(props)
        for pat, sub in pats.items():
            for k in v:
                if re.search(pat, k):
                    matched.add(k)
                    _check(v[k], sub, root, path + _key(k), errs, depth + 1)
        extra = schema.get("additionalProperties", True)
        if extra is not True:
            for k in v:
                if k not in matched:
                    if extra is False:
                        errs.append(ValidationError(path + _key(k), f"unexpected property {k!r}", "additionalProperties"))
                    else:
                        _check(v[k], extra, root, path + _key(k), errs, depth + 1)
        if "minProperties" in schema and len(v) < schema["minProperties"]:
            errs.append(ValidationError(path, f"object has fewer than {schema['minProperties']} properties", "minProperties"))
        if "maxProperties" in schema and len(v) > schema["maxProperties"]:
            errs.append(ValidationError(path, f"object has more than {schema['maxProperties']} properties", "maxProperties"))
        for k, deps in (schema.get("dependentRequired", {}) or {}).items():
            if k in v:
                for d in deps:
                    if d not in v:
                        errs.append(ValidationError(path, f"{d!r} is required when {k!r} is present", "dependentRequired"))

    for sub in schema.get("allOf", []) or []:
        _check(v, sub, root, path, errs, depth + 1)
    if "anyOf" in schema:
        if not any(_passes(v, sub, root, depth) for sub in schema["anyOf"]):
            errs.append(ValidationError(path, f"{_short(v)} does not match any schema in anyOf", "anyOf"))
    if "oneOf" in schema:
        n = sum(1 for sub in schema["oneOf"] if _passes(v, sub, root, depth))
        if n != 1:
            errs.append(ValidationError(path, f"{_short(v)} matches {n} schemas in oneOf, expected exactly 1", "oneOf"))
    if "not" in schema and _passes(v, schema["not"], root, depth):
        errs.append(ValidationError(path, f"{_short(v)} matches the schema in 'not'", "not"))
    if "if" in schema:
        branch = "then" if _passes(v, schema["if"], root, depth) else "else"
        if branch in schema:
            _check(v, schema[branch], root, path, errs, depth + 1)


def _passes(v: Any, schema: Any, root: Any, depth: int) -> bool:
    tmp: List[ValidationError] = []
    _check(v, schema, root, "$", tmp, depth + 1)
    return not tmp


def validate(instance: Any, schema: Any) -> List[ValidationError]:
    """Return a list of validation errors (empty if the instance is valid).

    Raises SchemaError if the schema is not usable.
    """
    errs: List[ValidationError] = []
    _check(instance, schema, schema, "$", errs, 0)
    return errs
