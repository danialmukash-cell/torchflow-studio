"""NODE_SPECS and the frontend registry must match shared/node-specs.json."""

from app.node_specs import NODE_SPECS

from .fixtures import shared_json


def test_node_specs_match_the_shared_table() -> None:
    specs = {
        spec.type: {
            "allowIncoming": spec.allow_incoming,
            "allowOutgoing": spec.allow_outgoing,
            "params": [
                {
                    "key": param.key,
                    "kind": param.kind,
                    "default": param.default,
                    "min": param.min,
                    "max": param.max,
                }
                for param in spec.params
            ],
        }
        for spec in NODE_SPECS.values()
    }
    assert specs == shared_json("node-specs.json")
