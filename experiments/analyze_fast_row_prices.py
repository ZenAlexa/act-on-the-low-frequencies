#!/usr/bin/env python3
"""Price FAST+ BPE codes and repository spectral packets per DCT row on logged action chunks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

import fpe

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SPECTRAL_RESULTS = RESULTS / "spectral-depth-s4-v1"
OFFICIAL_SCALE_SHARDS = (
    RESULTS
    / "decision-adaptive-successive-refinement"
    / "official-scale-openvla-oft-shards-20260922"
)
FAST_REPOSITORY = "physical-intelligence/fast"
FAST_REVISION = "ec4d7aa71691cac0b8bed6942be45684db2110f4"
REPOSITORY_SCALE = 10.0
ROW_DEPTHS = (1, 2, 4, 8)
ACTION_CHUNK_KEYS = ("raw_action", "action_chunk", "proposed_action_chunk", "action_chunks")


def repository_relative(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        return path.name
    return path.relative_to(ROOT).as_posix()


def lara_chunks():
    paths = sorted(SPECTRAL_RESULTS.glob("lara-root[0-9][0-9].json"))
    chunks = {}
    for path in paths:
        for candidate in json.loads(path.read_bytes())["results"]["candidate_bank"]["candidates"]:
            chunks[candidate["raw_action_sha256"]] = candidate["raw_action"]
    return paths, chunks


def flexpi_chunks():
    path = SPECTRAL_RESULTS / "flexpi-identity.json"
    chunks = {}
    for root in json.loads(path.read_bytes())["root_records"]:
        for candidate in root["candidates"]:
            chunks[candidate["raw_action_sha256"]] = candidate["raw_action"]
    return [path], chunks


def openvla_oft_chunk_carriers():
    return [
        repository_relative(path)
        for path in sorted(OFFICIAL_SCALE_SHARDS.glob("*.json"))
        if any(f'"{key}"' in path.read_text() for key in ACTION_CHUNK_KEYS)
    ]


def load_fast_processor():
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(
        FAST_REPOSITORY, trust_remote_code=True, revision=FAST_REVISION
    )
    serialized = json.loads(processor.bpe_tokenizer.backend_tokenizer.to_str())
    model = serialized["model"]
    settings = {
        "repository": FAST_REPOSITORY,
        "revision": FAST_REVISION,
        "processor_class": type(processor).__name__,
        "dct": "scipy.fft.dct type II, norm=ortho, along time",
        "scale": processor.scale,
        "min_token": processor.min_token,
        "vocab_size": processor.vocab_size,
        "bpe_model_type": model["type"],
        "bpe_vocab_entries": len(model["vocab"]),
        "bpe_merges": len(model["merges"]),
        "bpe_byte_fallback": model["byte_fallback"],
        "bpe_dropout": model["dropout"],
        "pre_tokenizer": serialized["pre_tokenizer"],
        "normalizer": serialized["normalizer"],
        "coefficient_serialization": "row-major [time, action_dim]",
    }
    return processor, settings


def fast_symbol_string(processor, quantized_rows):
    shifted = np.maximum(np.asarray(quantized_rows).flatten() - processor.min_token, 0).astype(int)
    return "".join(map(chr, shifted))


def leb128_bits(token_ids):
    return sum(8 * max(1, math.ceil(int(token).bit_length() / 7)) for token in token_ids)


def chunk_measurements(processor, chunk, binding):
    action = np.asarray(chunk, dtype=np.float64)
    horizon = action.shape[0]
    code = fpe.encode(action, binding=binding, scale=REPOSITORY_SCALE)
    fast_full_ids = processor(action)[0]
    fast_decoded = processor.decode(
        [fast_full_ids], time_horizon=horizon, action_dim=action.shape[1]
    )[0]
    records = {}
    for rows in (*ROW_DEPTHS, horizon):
        if rows > horizon:
            continue
        truncated = np.zeros_like(code.quantized_coefficients)
        truncated[:rows] = code.quantized_coefficients[:rows]
        reconstruction = fpe.temporal_idct(truncated / REPOSITORY_SCALE)
        prefix_ids = processor.bpe_tokenizer(fast_symbol_string(processor, truncated[:rows]))[
            "input_ids"
        ]
        zero_tail_ids = processor.bpe_tokenizer(fast_symbol_string(processor, truncated))[
            "input_ids"
        ]
        records[rows] = {
            "repository_bits": code.bits(rows) if rows in code.band_ends else None,
            "fast_prefix_tokens": len(prefix_ids),
            "fast_prefix_leb128_bits": leb128_bits(prefix_ids),
            "fast_zero_tail_tokens": len(zero_tail_ids),
            "fast_zero_tail_leb128_bits": leb128_bits(zero_tail_ids),
            "relative_reconstruction_error": float(
                np.linalg.norm(reconstruction - action) / np.linalg.norm(action)
            ),
        }
    return {
        "records": records,
        "fast_quantization_matches_repository": bool(
            np.array_equal(
                np.rint(fpe.temporal_dct(fast_decoded) * REPOSITORY_SCALE),
                code.quantized_coefficients,
            )
        ),
    }


def lag_one_autocorrelation(chunks):
    within = chunks - chunks.mean(axis=1, keepdims=True)
    pooled = chunks - chunks.mean(axis=(0, 1), keepdims=True)

    def estimate(centered):
        numerator = np.sum(centered[:, 1:] * centered[:, :-1], axis=(0, 1))
        denominator = np.sum(centered**2, axis=(0, 1))
        return [
            float(top / bottom) if bottom > 0 else None
            for top, bottom in zip(numerator, denominator, strict=True)
        ]

    return {"within_chunk_demeaned": estimate(within), "pooled_mean_removed": estimate(pooled)}


def energy_ordering(chunks):
    horizon = chunks.shape[1]
    dct_row_energy = np.sum(
        np.einsum("th,nhd->ntd", fpe.orthonormal_dct_matrix(horizon), chunks) ** 2,
        axis=(0, 2),
    )
    temporal_vectors = np.transpose(chunks, (0, 2, 1)).reshape(-1, horizon)
    second_moment = temporal_vectors.T @ temporal_vectors
    eigenvalues, eigenvectors = np.linalg.eigh(second_moment)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    dct_basis = fpe.orthonormal_dct_matrix(horizon)
    total = float(np.trace(second_moment))
    dct_cumulative = np.cumsum(dct_row_energy) / total
    klt_cumulative = np.cumsum(eigenvalues) / total
    by_rows = {}
    for rows in (*ROW_DEPTHS, horizon):
        if rows > horizon:
            continue
        overlap = np.linalg.norm(dct_basis[:rows] @ eigenvectors[:, :rows]) ** 2 / rows
        by_rows[str(rows)] = {
            "dct_energy_share": float(dct_cumulative[rows - 1]),
            "klt_energy_share": float(klt_cumulative[rows - 1]),
            "klt_minus_dct_share": float(klt_cumulative[rows - 1] - dct_cumulative[rows - 1]),
            "dct_klt_subspace_overlap": float(overlap),
        }
    return {
        "energy": "uncentered second moment over every chunk and action dimension",
        "dct_row_energy_share": [float(value) for value in np.asarray(dct_row_energy) / total],
        "klt_eigenvalue_share": [float(value) for value in eigenvalues / total],
        "dct_rows_with_energy_above_previous_row": [
            int(row) + 1 for row in np.flatnonzero(np.diff(dct_row_energy) > 0)
        ],
        "by_rows": by_rows,
    }


def summarize_source(processor, name, paths, chunks):
    bindings = sorted(chunks)
    array = np.asarray([chunks[binding] for binding in bindings], dtype=np.float64)
    horizon = array.shape[1]
    measured = [
        chunk_measurements(processor, array[index], binding)
        for index, binding in enumerate(bindings)
    ]
    fast_token_bits = math.log2(processor.vocab_size)

    def mean_of(rows, key):
        values = [item["records"][rows][key] for item in measured]
        return None if values[0] is None else float(np.mean(values))

    constant_dimensions = [
        int(dimension) for dimension in np.flatnonzero(np.ptp(array, axis=(0, 1)) == 0)
    ]
    varying = np.delete(array, constant_dimensions, axis=2)
    ordering = energy_ordering(array)
    energy_by_rows = ordering.pop("by_rows")
    varying_ordering = energy_ordering(varying)
    full_repository_bits = mean_of(horizon, "repository_bits")
    full_fast_bits = mean_of(horizon, "fast_prefix_tokens") * fast_token_bits
    by_rows = {}
    for rows in (*ROW_DEPTHS, horizon):
        if rows > horizon:
            continue
        repository_bits = mean_of(rows, "repository_bits")
        fast_prefix_bits = mean_of(rows, "fast_prefix_tokens") * fast_token_bits
        by_rows[str(rows)] = {
            "fast_prefix_mean_tokens": mean_of(rows, "fast_prefix_tokens"),
            "fast_prefix_mean_bits": fast_prefix_bits,
            "fast_prefix_mean_leb128_bits": mean_of(rows, "fast_prefix_leb128_bits"),
            "fast_prefix_bits_per_row": fast_prefix_bits / rows,
            "fast_zero_tail_mean_tokens": mean_of(rows, "fast_zero_tail_tokens"),
            "fast_zero_tail_mean_bits": mean_of(rows, "fast_zero_tail_tokens") * fast_token_bits,
            "fast_zero_tail_mean_leb128_bits": mean_of(rows, "fast_zero_tail_leb128_bits"),
            "repository_mean_bits": repository_bits,
            "repository_bits_per_row": None if repository_bits is None else repository_bits / rows,
            "relative_reconstruction_error_mean": mean_of(rows, "relative_reconstruction_error"),
            "relative_reconstruction_error_max": float(
                max(item["records"][rows]["relative_reconstruction_error"] for item in measured)
            ),
            **energy_by_rows[str(rows)],
        }
    return {
        "source": name,
        "chunk_files": [repository_relative(path) for path in paths],
        "unique_chunks": len(bindings),
        "horizon": horizon,
        "action_dim": array.shape[2],
        "fast_quantization_matches_repository_chunks": sum(
            item["fast_quantization_matches_repository"] for item in measured
        ),
        "break_even": {
            "full_rows": horizon,
            "repository_bits_per_row": full_repository_bits / horizon,
            "fast_bits_per_row": full_fast_bits / horizon,
        },
        "lag_one_autocorrelation_per_dimension": lag_one_autocorrelation(array),
        "constant_dimensions": constant_dimensions,
        "energy_ordering": ordering,
        "energy_ordering_varying_dimensions": varying_ordering,
        "by_rows": by_rows,
    }


def analyze():
    processor, fast_settings = load_fast_processor()
    sources = []
    for name, loader in (("LaRA", lara_chunks), ("Flex-pi", flexpi_chunks)):
        paths, chunks = loader()
        sources.append(summarize_source(processor, name, paths, chunks))
    carriers = openvla_oft_chunk_carriers()
    return {
        "schema": "dsat-fast-row-prices-v1",
        "fast_settings": fast_settings,
        "fast_bits_per_token": math.log2(processor.vocab_size),
        "fast_code_definitions": {
            "prefix": "BPE of the first k quantized DCT rows serialized in FAST order",
            "zero_tail": "BPE of the full quantized DCT array with rows k and beyond set to zero",
            "leb128_bits": "eight bits per LEB128 byte of each BPE id",
        },
        "repository_code": {
            "owner": "fpe.encode",
            "scale": REPOSITORY_SCALE,
            "reconstruction": "inverse DCT of quantized rows below k",
            "relative_reconstruction_error": "||reconstruction - chunk||_F / ||chunk||_F",
        },
        "row_depths": list(ROW_DEPTHS),
        "sources": sources,
        "unavailable_sources": {
            "OpenVLA-OFT official scale": {
                "searched": repository_relative(OFFICIAL_SCALE_SHARDS),
                "chunk_carriers": carriers,
                "status": "shards hold episode outcomes without action chunks",
            }
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--analysis-commit", required=True)
    args = parser.parse_args()
    if re.fullmatch(r"[0-9a-f]{40}", args.analysis_commit) is None:
        parser.error("--analysis-commit requires a full lowercase 40-character Git commit")
    started = datetime.now(UTC).isoformat()
    clock_start = time.monotonic()
    result = analyze()
    import transformers

    result["analysis_execution"] = {
        "experiment_id": "dsat-fast-row-prices-v1",
        "git_commit": args.analysis_commit,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "provider": "local-cpu",
        "command": [sys.executable, *sys.argv],
        "started_at_utc": started,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": time.monotonic() - clock_start,
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "transformers_version": transformers.__version__,
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
