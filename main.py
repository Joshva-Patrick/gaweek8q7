import hashlib
import json
import math
import re

from fastapi import FastAPI
from fastapi.responses import JSONResponse

app = FastAPI()


REQUIRED_FILES = [
    "README.md",
    "training_manifest.json",
    "evaluation.json",
    "inventory.json",
    "adapter_model.safetensors",
    "adapter_config.json",
]

UNSAFE_EXTENSIONS = {
    ".bin",
    ".pt",
    ".pth",
    ".pkl",
    ".pickle",
}

HEX40 = re.compile(r"^[0-9a-f]{40}$")


def compact_json(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def is_safe_integer(x):
    return (
        isinstance(x, int)
        and not isinstance(x, bool)
        and x >= 1
        and x <= 9007199254740991
    )


def is_nonempty_string(x):
    return isinstance(x, str) and len(x) > 0


def add_violation(violations, code):
    violations.add(code)


def finite_unit_interval(x):
    return (
        isinstance(x, (int, float))
        and not isinstance(x, bool)
        and math.isfinite(x)
        and 0 <= x <= 1
    )


def parse_json_file(files, name, violations):
    try:
        value = json.loads(files[name])
        return value
    except Exception:
        add_violation(violations, f"INVALID_JSON:{name}")
        return None


def validate_policy(policy, violations):
    if not isinstance(policy, dict):
        add_violation(violations, "INVALID_POLICY")
        return

    required_slices = policy.get("requiredSlices")

    if (
        not isinstance(required_slices, list)
        or len(required_slices) == 0
        or any(not is_nonempty_string(x) for x in required_slices)
        or len(set(required_slices)) != len(required_slices)
    ):
        add_violation(violations, "INVALID_POLICY")

    for field in ["license", "intendedUse", "limitations"]:
        if not is_nonempty_string(policy.get(field)):
            add_violation(violations, "INVALID_POLICY")


def validate_adapter_config(config, violations):
    if not isinstance(config, dict):
        add_violation(violations, "INVALID_ADAPTER_CONFIG")
        return

    r = config.get("r")
    targets = config.get("target_modules")

    if not is_safe_integer(r):
        add_violation(violations, "INVALID_ADAPTER_CONFIG")

    if (
        not isinstance(targets, list)
        or len(targets) == 0
        or any(not is_nonempty_string(x) for x in targets)
        or len(set(targets)) != len(targets)
    ):
        add_violation(violations, "INVALID_ADAPTER_CONFIG")


def validate_training_manifest(manifest, violations):
    if not isinstance(manifest, dict):
        add_violation(violations, "INVALID_TRAINING_MANIFEST")
        return

    base_revision = manifest.get("baseRevision")

    if not (
        isinstance(base_revision, str)
        and HEX40.fullmatch(base_revision)
    ):
        add_violation(violations, "MUTABLE_BASE_REVISION")

    fields = [
        "task",
        "datasetDigest",
        "codeDigest",
        "trainingConfigDigest",
        "modelArtifactDigest",
        "evaluationArtifactDigest",
    ]

    for field in fields:
        if not is_nonempty_string(manifest.get(field)):
            add_violation(
                violations,
                f"MISSING_MANIFEST_FIELD:{field}",
            )


def validate_evaluation(
    evaluation,
    required_slices,
    model_digest,
    violations,
):
    if not isinstance(evaluation, dict):
        add_violation(violations, "INVALID_EVALUATION")
        return

    # Bind evaluation to model artifact
    if evaluation.get("modelArtifactDigest") != model_digest:
        add_violation(
            violations,
            "EVALUATION_DIGEST_MISMATCH",
        )

    aggregate = evaluation.get("aggregate")

    if not finite_unit_interval(aggregate):
        add_violation(
            violations,
            "INVALID_AGGREGATE",
        )

    slices = evaluation.get("slices")

    if not isinstance(slices, dict):
        for name in required_slices:
            add_violation(
                violations,
                f"MISSING_SLICE:{name}",
            )
        return

    for name in required_slices:
        if name not in slices:
            add_violation(
                violations,
                f"MISSING_SLICE:{name}",
            )
            continue

        if not finite_unit_interval(slices[name]):
            add_violation(
                violations,
                f"SLICE_RANGE:{name}",
            )


def validate_model_card(
    readme,
    policy,
    manifest,
    violations,
):
    prefix = "<!-- tds-model-card "

    # The literal marker ends at -->
    markers = []

    pos = 0

    while True:
        start = readme.find(prefix, pos)

        if start == -1:
            break

        end = readme.find("-->", start + len(prefix))

        if end == -1:
            # Still count this as a marker
            markers.append(None)
            break

        payload = readme[
            start + len(prefix):end
        ]

        markers.append(payload)

        pos = end + 3

    if len(markers) == 0:
        add_violation(
            violations,
            "MISSING_MODEL_CARD",
        )
        return

    if len(markers) > 1:
        add_violation(
            violations,
            "MODEL_CARD_COUNT",
        )
        return

    try:
        card = json.loads(markers[0])
    except Exception:
        add_violation(
            violations,
            "INVALID_MODEL_CARD",
        )
        return

    if not isinstance(card, dict):
        add_violation(
            violations,
            "INVALID_MODEL_CARD",
        )
        return

    expected = {
        "task": manifest.get("task"),
        "baseRevision": manifest.get("baseRevision"),
        "datasetDigest": manifest.get("datasetDigest"),
        "modelArtifactDigest": manifest.get(
            "modelArtifactDigest"
        ),
        "license": policy.get("license"),
        "intendedUse": policy.get("intendedUse"),
        "limitations": policy.get("limitations"),
    }

    for key, expected_value in expected.items():
        if card.get(key) != expected_value:
            add_violation(
                violations,
                "MODEL_CARD_MISMATCH",
            )
            break


@app.post("/verify-bundle")
async def verify_bundle(payload: dict):

    # --------------------------------------------------------
    # Input validation
    # --------------------------------------------------------

    if not isinstance(payload, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    policy = payload.get("policy")
    files = payload.get("files")

    if not isinstance(policy, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    if not isinstance(files, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    violations = set()

    # --------------------------------------------------------
    # Policy
    # --------------------------------------------------------

    validate_policy(policy, violations)

    required_slices = policy.get(
        "requiredSlices",
        [],
    )

    # --------------------------------------------------------
    # Required files
    # --------------------------------------------------------

    for name in REQUIRED_FILES:
        if name not in files:
            add_violation(
                violations,
                f"MISSING_FILE:{name}",
            )

    # --------------------------------------------------------
    # Check filenames / unsafe weights
    # --------------------------------------------------------

    for name in files:

        if not isinstance(name, str):
            add_violation(
                violations,
                "UNTRACKED_FILE",
            )
            continue

        lower_name = name.lower()

        for ext in UNSAFE_EXTENSIONS:
            if lower_name.endswith(ext):
                add_violation(
                    violations,
                    "UNSAFE_WEIGHTS",
                )

    # --------------------------------------------------------
    # Check UTF-8 file values
    # --------------------------------------------------------

    decoded_files = {}

    for name, value in files.items():

        if not isinstance(name, str):
            continue

        if not isinstance(value, str):
            add_violation(
                violations,
                f"INVALID_FILE:{name}",
            )
            continue

        try:
            decoded_files[name] = value.encode("utf-8")
        except Exception:
            add_violation(
                violations,
                f"INVALID_FILE:{name}",
            )

    # --------------------------------------------------------
    # Inventory
    # --------------------------------------------------------

    inventory = None

    if "inventory.json" in files:

        inventory = parse_json_file(
            files,
            "inventory.json",
            violations,
        )

        if isinstance(inventory, list):

            recomputed = []

            for name in sorted(
                files.keys(),
                key=lambda x: x.encode("utf-8")
                if isinstance(x, str)
                else b"",
            ):

                if name == "inventory.json":
                    continue

                if name not in decoded_files:
                    continue

                data = decoded_files[name]

                recomputed.append(
                    {
                        "name": name,
                        "bytes": len(data),
                        "sha256": sha256_bytes(data),
                    }
                )

            if inventory != recomputed:
                add_violation(
                    violations,
                    "INVENTORY_MISMATCH",
                )

            # Calculate inventory digest
            inventory_digest = sha256_bytes(
                compact_json(recomputed)
            )

        else:
            inventory_digest = sha256_bytes(
                compact_json([])
            )

    else:
        inventory_digest = sha256_bytes(
            compact_json([])
        )

    # --------------------------------------------------------
    # Adapter config
    # --------------------------------------------------------

    adapter_config = None

    if "adapter_config.json" in files:

        adapter_config = parse_json_file(
            files,
            "adapter_config.json",
            violations,
        )

        validate_adapter_config(
            adapter_config,
            violations,
        )

    # --------------------------------------------------------
    # Training manifest
    # --------------------------------------------------------

    manifest = None

    if "training_manifest.json" in files:

        manifest = parse_json_file(
            files,
            "training_manifest.json",
            violations,
        )

        validate_training_manifest(
            manifest,
            violations,
        )

    # --------------------------------------------------------
    # Model artifact digest
    # --------------------------------------------------------

    model_digest = None

    if "adapter_model.safetensors" in decoded_files:

        model_digest = sha256_bytes(
            decoded_files[
                "adapter_model.safetensors"
            ]
        )

        if (
            isinstance(manifest, dict)
            and manifest.get("modelArtifactDigest")
            != model_digest
        ):
            add_violation(
                violations,
                "MODEL_ARTIFACT_MISMATCH",
            )

    # --------------------------------------------------------
    # Evaluation artifact digest
    # --------------------------------------------------------

    evaluation = None

    if "evaluation.json" in files:

        evaluation = parse_json_file(
            files,
            "evaluation.json",
            violations,
        )

        if "evaluation.json" in decoded_files:

            evaluation_digest = sha256_bytes(
                decoded_files["evaluation.json"]
            )

            if (
                isinstance(manifest, dict)
                and manifest.get(
                    "evaluationArtifactDigest"
                ) != evaluation_digest
            ):
                add_violation(
                    violations,
                    "EVALUATION_ARTIFACT_MISMATCH",
                )

        if model_digest is not None:

            validate_evaluation(
                evaluation,
                required_slices,
                model_digest,
                violations,
            )

    # --------------------------------------------------------
    # Model card
    # --------------------------------------------------------

    if "README.md" in files:

        readme = files["README.md"]

        if isinstance(readme, str):

            validate_model_card(
                readme,
                policy,
                manifest if isinstance(
                    manifest,
                    dict
                ) else {},
                violations,
            )

    # --------------------------------------------------------
    # Final response
    # --------------------------------------------------------

    sorted_violations = sorted(
        violations,
        key=lambda x: x.encode("utf-8"),
    )

    decision = (
        "admit"
        if len(sorted_violations) == 0
        else "reject"
    )

    return {
        "decision": decision,
        "violations": sorted_violations,
        "inventoryDigest": inventory_digest,
    }


@app.get("/")
def root():
    return {"status": "ok"}