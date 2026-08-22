import hashlib
import json
import math
import os

from fastapi import FastAPI
from fastapi.responses import JSONResponse

app = FastAPI()

REQUIRED_FILES = {
    "README.md",
    "training_manifest.json",
    "evaluation.json",
    "inventory.json",
    "adapter_model.safetensors",
    "adapter_config.json",
}

UNSAFE_EXTENSIONS = (
    ".bin",
    ".pt",
    ".pth",
    ".pkl",
    ".pickle",
)

MANIFEST_FIELDS = (
    "task",
    "datasetDigest",
    "codeDigest",
    "trainingConfigDigest",
    "modelArtifactDigest",
    "evaluationArtifactDigest",
)

HEX40 = set("0123456789abcdef")


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def utf8_bytes(value):
    """
    Return exact UTF-8 bytes or None.
    """
    if not isinstance(value, str):
        return None

    try:
        return value.encode("utf-8")
    except UnicodeEncodeError:
        return None


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def compact_json(value):
    """
    Exact compact UTF-8 JSON serialization used for digests.
    """
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


def utf8_sort(values):
    return sorted(values, key=lambda x: x.encode("utf-8"))


def nonempty_string(value):
    return isinstance(value, str) and len(value) > 0


def safe_positive_integer(value):
    """
    JSON-safe positive integer.
    """
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 < value <= 9007199254740991
    )


def finite_01(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0 <= value <= 1
    )


def parse_json_file(files, filename, violations):
    raw = files.get(filename)

    data = utf8_bytes(raw)

    if data is None:
        violations.add(f"INVALID_FILE:{filename}")
        return None

    try:
        return json.loads(data.decode("utf-8"))
    except Exception:
        violations.add(f"INVALID_JSON:{filename}")
        return None


# ------------------------------------------------------------
# Policy
# ------------------------------------------------------------

def validate_policy(policy, violations):

    if not isinstance(policy, dict):
        violations.add("INVALID_POLICY")
        return []

    required = policy.get("requiredSlices")

    valid_slices = (
        isinstance(required, list)
        and len(required) > 0
        and all(nonempty_string(x) for x in required)
        and len(set(required)) == len(required)
    )

    if not valid_slices:
        violations.add("INVALID_POLICY")
        required = []

    for field in (
        "license",
        "intendedUse",
        "limitations",
    ):
        if not nonempty_string(policy.get(field)):
            violations.add("INVALID_POLICY")

    return required


# ------------------------------------------------------------
# Inventory
# ------------------------------------------------------------

def verify_inventory(files, violations):

    if "inventory.json" not in files:
        violations.add("MISSING_FILE:inventory.json")

        # Digest of the correctly recomputed empty inventory.
        return sha256(compact_json([]))

    # Every supplied filename must be a string.
    for filename in files:
        if not isinstance(filename, str):
            violations.add("UNTRACKED_FILE")

    # Extra files are explicitly invalid.
    for filename in files:
        if isinstance(filename, str):
            if filename not in REQUIRED_FILES:
                violations.add("UNTRACKED_FILE")

    # Decode every supplied UTF-8 file.
    decoded = {}

    for filename, value in files.items():

        if not isinstance(filename, str):
            continue

        data = utf8_bytes(value)

        if data is None:
            violations.add(f"INVALID_FILE:{filename}")
        else:
            decoded[filename] = data

    # Recompute inventory from the supplied bundle.
    #
    # inventory.json itself is excluded.
    recomputed = []

    for filename in utf8_sort(
        [
            name
            for name in decoded
            if name != "inventory.json"
        ]
    ):

        data = decoded[filename]

        recomputed.append({
            "name": filename,
            "bytes": len(data),
            "sha256": sha256(data),
        })

    # Read submitted inventory.
    submitted = parse_json_file(
        files,
        "inventory.json",
        violations,
    )

    # Exact structural comparison.
    #
    # Python dicts preserve JSON key insertion order, therefore
    # comparing the parsed objects also catches wrong key order.
    if submitted != recomputed:
        violations.add("INVENTORY_MISMATCH")

    # IMPORTANT:
    # inventoryDigest is ALWAYS calculated from the
    # recomputed canonical array, never from the submitted
    # inventory.
    return sha256(compact_json(recomputed))


# ------------------------------------------------------------
# Unsafe files
# ------------------------------------------------------------

def verify_unsafe_files(files, violations):

    for filename in files:

        if not isinstance(filename, str):
            continue

        lower = filename.lower()

        if any(lower.endswith(ext) for ext in UNSAFE_EXTENSIONS):
            violations.add("UNSAFE_WEIGHTS")


# ------------------------------------------------------------
# Adapter configuration
# ------------------------------------------------------------

def verify_adapter_config(files, violations):

    if "adapter_config.json" not in files:
        violations.add("MISSING_FILE:adapter_config.json")
        return

    config = parse_json_file(
        files,
        "adapter_config.json",
        violations,
    )

    if not isinstance(config, dict):
        violations.add("INVALID_ADAPTER_CONFIG")
        return

    r = config.get("r")

    if not safe_positive_integer(r):
        violations.add("INVALID_ADAPTER_CONFIG")

    targets = config.get("target_modules")

    if (
        not isinstance(targets, list)
        or len(targets) == 0
        or not all(nonempty_string(x) for x in targets)
        or len(set(targets)) != len(targets)
    ):
        violations.add("INVALID_ADAPTER_CONFIG")


# ------------------------------------------------------------
# Training manifest
# ------------------------------------------------------------

def verify_manifest(files, violations):

    if "training_manifest.json" not in files:
        violations.add(
            "MISSING_FILE:training_manifest.json"
        )
        return None

    manifest = parse_json_file(
        files,
        "training_manifest.json",
        violations,
    )

    if not isinstance(manifest, dict):
        violations.add("INVALID_TRAINING_MANIFEST")
        return None

    base_revision = manifest.get("baseRevision")

    valid_revision = (
        isinstance(base_revision, str)
        and len(base_revision) == 40
        and all(c in HEX40 for c in base_revision)
    )

    if not valid_revision:
        violations.add("MUTABLE_BASE_REVISION")

    for field in MANIFEST_FIELDS:
        if not nonempty_string(manifest.get(field)):
            violations.add(
                f"MISSING_MANIFEST_FIELD:{field}"
            )

    return manifest


# ------------------------------------------------------------
# Artifact integrity
# ------------------------------------------------------------

def verify_artifacts(files, manifest, violations):

    model_digest = None
    evaluation_digest = None

    # -------------------------
    # Model artifact
    # -------------------------

    if "adapter_model.safetensors" in files:

        model_bytes = utf8_bytes(
            files["adapter_model.safetensors"]
        )

        if model_bytes is None:
            violations.add(
                "INVALID_FILE:adapter_model.safetensors"
            )
        else:
            model_digest = sha256(model_bytes)

            if (
                isinstance(manifest, dict)
                and nonempty_string(
                    manifest.get("modelArtifactDigest")
                )
                and manifest["modelArtifactDigest"]
                != model_digest
            ):
                violations.add(
                    "MODEL_ARTIFACT_MISMATCH"
                )

    # -------------------------
    # Evaluation artifact
    # -------------------------

    if "evaluation.json" in files:

        evaluation_bytes = utf8_bytes(
            files["evaluation.json"]
        )

        if evaluation_bytes is None:
            violations.add(
                "INVALID_FILE:evaluation.json"
            )
        else:
            evaluation_digest = sha256(
                evaluation_bytes
            )

            if (
                isinstance(manifest, dict)
                and nonempty_string(
                    manifest.get(
                        "evaluationArtifactDigest"
                    )
                )
                and manifest[
                    "evaluationArtifactDigest"
                ] != evaluation_digest
            ):
                violations.add(
                    "EVALUATION_ARTIFACT_MISMATCH"
                )

    return model_digest, evaluation_digest


# ------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------

def verify_evaluation(
    files,
    policy_slices,
    model_digest,
    violations,
):

    if "evaluation.json" not in files:
        violations.add(
            "MISSING_FILE:evaluation.json"
        )
        return

    evaluation = parse_json_file(
        files,
        "evaluation.json",
        violations,
    )

    if not isinstance(evaluation, dict):
        violations.add("INVALID_EVALUATION")
        return

    # Evaluation must bind to the model artifact.
    if evaluation.get("modelArtifactDigest") != model_digest:
        violations.add(
            "EVALUATION_DIGEST_MISMATCH"
        )

    # Aggregate.
    aggregate = evaluation.get("aggregate")

    if not finite_01(aggregate):
        violations.add("INVALID_AGGREGATE")

    # Required slices.
    slices = evaluation.get("slices")

    if not isinstance(slices, dict):

        for name in policy_slices:
            violations.add(
                f"MISSING_SLICE:{name}"
            )

        return

    for name in policy_slices:

        if name not in slices:
            violations.add(
                f"MISSING_SLICE:{name}"
            )
            continue

        if not finite_01(slices[name]):
            violations.add(
                f"SLICE_RANGE:{name}"
            )


# ------------------------------------------------------------
# Model card
# ------------------------------------------------------------

def verify_model_card(
    files,
    policy,
    manifest,
    violations,
):

    if "README.md" not in files:
        violations.add("MISSING_FILE:README.md")
        return

    readme = files["README.md"]

    if not isinstance(readme, str):
        violations.add("INVALID_FILE:README.md")
        return

    prefix = '<!-- tds-model-card '

    markers = []

    position = 0

    while True:

        start = readme.find(
            prefix,
            position,
        )

        if start == -1:
            break

        end = readme.find(
            "-->",
            start + len(prefix),
        )

        if end == -1:
            # It is still a marker occurrence.
            markers.append(None)
            break

        payload = readme[
            start + len(prefix):end
        ]

        markers.append(payload)

        position = end + 3

    # Zero markers.
    if len(markers) == 0:
        violations.add("MISSING_MODEL_CARD")
        return

    # Multiple markers.
    if len(markers) > 1:
        violations.add("MODEL_CARD_COUNT")
        return

    # One marker.
    payload = markers[0]

    if payload is None:
        violations.add("INVALID_MODEL_CARD")
        return

    try:
        card = json.loads(payload)
    except Exception:
        violations.add("INVALID_MODEL_CARD")
        return

    if not isinstance(card, dict):
        violations.add("INVALID_MODEL_CARD")
        return

    expected = {
        "task": manifest.get("task"),
        "baseRevision": manifest.get(
            "baseRevision"
        ),
        "datasetDigest": manifest.get(
            "datasetDigest"
        ),
        "modelArtifactDigest": manifest.get(
            "modelArtifactDigest"
        ),
        "license": policy.get("license"),
        "intendedUse": policy.get(
            "intendedUse"
        ),
        "limitations": policy.get(
            "limitations"
        ),
    }

    for key, expected_value in expected.items():

        if card.get(key) != expected_value:
            violations.add(
                "MODEL_CARD_MISMATCH"
            )
            break


# ------------------------------------------------------------
# Endpoint
# ------------------------------------------------------------

@app.post("/verify-bundle")
async def verify_bundle(payload):

    # Top-level input must be an object.
    if not isinstance(payload, dict):
        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    policy = payload.get("policy")
    files = payload.get("files")

    # Missing/non-object policy.
    if not isinstance(policy, dict):
        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    # Missing/non-object files.
    if not isinstance(files, dict):
        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    violations = set()

    # --------------------------------------------------------
    # Required files
    # --------------------------------------------------------

    for filename in REQUIRED_FILES:

        if filename not in files:
            violations.add(
                f"MISSING_FILE:{filename}"
            )

    # --------------------------------------------------------
    # Policy
    # --------------------------------------------------------

    required_slices = validate_policy(
        policy,
        violations,
    )

    # --------------------------------------------------------
    # Inventory + exact UTF-8 file integrity
    # --------------------------------------------------------

    inventory_digest = verify_inventory(
        files,
        violations,
    )

    # --------------------------------------------------------
    # Unsafe extensions
    # --------------------------------------------------------

    verify_unsafe_files(
        files,
        violations,
    )

    # --------------------------------------------------------
    # Adapter config
    # --------------------------------------------------------

    verify_adapter_config(
        files,
        violations,
    )

    # --------------------------------------------------------
    # Training manifest
    # --------------------------------------------------------

    manifest = verify_manifest(
        files,
        violations,
    )

    # --------------------------------------------------------
    # Model/evaluation artifact digests
    # --------------------------------------------------------

    model_digest, evaluation_digest = (
        verify_artifacts(
            files,
            manifest,
            violations,
        )
    )

    # --------------------------------------------------------
    # Evaluation binding
    # --------------------------------------------------------

    verify_evaluation(
        files,
        required_slices,
        model_digest,
        violations,
    )

    # --------------------------------------------------------
    # Model card
    # --------------------------------------------------------

    verify_model_card(
        files,
        policy,
        manifest if isinstance(
            manifest,
            dict,
        ) else {},
        violations,
    )

    # --------------------------------------------------------
    # Exact violation ordering
    # --------------------------------------------------------

    ordered_violations = sorted(
        violations,
        key=lambda x: x.encode("utf-8"),
    )

    decision = (
        "admit"
        if len(ordered_violations) == 0
        else "reject"
    )

    return {
        "decision": decision,
        "violations": ordered_violations,
        "inventoryDigest": inventory_digest,
    }


@app.get("/")
async def root():
    return {
        "status": "ok"
    }