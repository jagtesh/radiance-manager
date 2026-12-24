# Typed decisions: `/v1/decide`

A route with `decision-only: true` and `set: {decision_weights: true}` in `gateway.yaml` publishes a
decision model. The engine model behind it names its weights with `decision-sidecar` (patches 0101 to 0104).

## Client contract

Use the same base URL and bearer key as the OpenAI API. Send JSON to
`POST /v1/decide` (or `client.post("/decide", cast_to=dict, body=payload)` with an OpenAI
Python client whose base URL ends in `/v1`). This is a Radman extension. It does not use
chat completions, sampling parameters, streaming, or top-k log probabilities.

```json
{
  "model": "example-decision",
  "state": "The crop shows six distinct fingers on one hand.",
  "questions": {
    "defect": {
      "type": "choice",
      "instructions": "Which defect is most apparent?",
      "criteria": {
        "clean": "No visible defect",
        "fingers": "Incorrect finger count or anatomy",
        "eyes": "Malformed or misaligned eyes",
        "uncertain": "Insufficient evidence"
      }
    },
    "review": {
      "type": "noul",
      "instructions": "Does the evidence warrant another inspection?"
    },
    "severity": {
      "type": "score",
      "instructions": "How serious is the defect?",
      "criteria": ["Absent", "Minor", "Major"]
    }
  }
}
```

The gateway requires a decision model ID and selects the weights itself. The chat model ID,
missing model and unknown models return HTTP 400. The Decision ID is rejected on chat and
image endpoints. Discover it through `GET /v1/models/example-decision`.

For a crop, replace `state` with ordered OpenAI content parts. Supply an inline base64 data
URL. Remote URLs are refused. Each question gets its own prompt and logit read, sharing
the prepared image. Validate a model's
calibration on images before relying on it.

```json
"state": [
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
  {"type": "text", "text": "Inspect this generated image crop for anatomical defects."}
]
```

The response has `model`, `answers` keyed by question name, and `usage` with `input_tokens`
and zero `output_tokens`.

| Question | Read under `answers.<name>` |
|---|---|
| `choice` | `choice` is the winning key. `probabilities` maps each key to its probability. Up to 52 options. |
| `noul` | `noul` is P(yes) in [0,1]. P(no) is its complement. |
| `score` | `score` is the expected zero-based level. `probabilities` and `legend` use string indices. Up to 26 levels. |

Use a choice for mutually exclusive outcomes. For coexisting defects, ask one noul per
defect. Keep criteria and their ordering stable across calibration and production. Store
the whole distribution. The separate `confidence` field for choice and score is adjusted
relative to a uniform baseline. Use the actual option probabilities to set thresholds.
Evaluate those thresholds against labeled crops before automating rejection.
