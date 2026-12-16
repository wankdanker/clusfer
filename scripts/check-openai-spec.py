#!/usr/bin/env python3
"""Check what the gateway itself writes (the model list, model objects, error bodies and the
mid-stream error event) against OpenAI's published OpenAPI spec. Engine bodies pass through
untouched and are the engine's to get right.

    CLUSFER_SPEC_SAMPLES=dir cargo test -p clusfer --test job_path   # saves the responses
    curl -sSLo openapi.yaml https://raw.githubusercontent.com/openai/openai-openapi/master/openapi.yaml
    scripts/check-openai-spec.py openapi.yaml dir

Needs PyYAML and jsonschema. Exits non-zero on any mismatch.
"""
import json, sys, yaml, jsonschema
spec_path, samples = sys.argv[1], sys.argv[2]
spec = yaml.safe_load(open(spec_path))
failed = []
def check(schema_name, path):
    doc = json.load(open(f"{samples}/{path}"))
    schema = {"$ref": f"#/components/schemas/{schema_name}", "components": spec["components"]}
    errs = list(jsonschema.Draft202012Validator(schema).iter_errors(doc))
    print(f"{path} vs {schema_name}: " + ("OK" if not errs else "; ".join(e.message for e in errs)))
    failed.extend(errs)
    return doc
m = check("ListModelsResponse", "models.json")
for i, model in enumerate(m["data"]):
    json.dump(model, open(f"{samples}/model{i}.json", "w"))
    check("Model", f"model{i}.json")
check("ErrorResponse", "error.json")
check("ErrorResponse", "stream_error.json")
sys.exit(1 if failed else 0)
