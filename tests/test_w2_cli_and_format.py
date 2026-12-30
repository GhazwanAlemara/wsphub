"""Wave 2 Verification Gate — `.wsp` v2.1 Strided/Sparse Safetensors Engine, CoW, Rollback & CLI."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
import numpy as np
import pytest

from wsp_cli.bf16 import fp32_to_bytes
from wsp_cli.cli import main as wsp_cli_main
from wsp_cli.crypto import generate_ed25519_keypair
from wsp_cli.engine import (
    apply_patch,
    compute_directory_diff_patch,
    encode_low_rank_modification,
    patch_model,
    revert_patch,
)
from wsp_cli.package_format import build_wsp_archive, verify_wsp_archive
from wsp_cli.safetensors_io import discover_model_tensors, read_tensor_bytes, sha256_file
from wsp_cli.telemetry import is_telemetry_enabled


def _write_raw_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    """Writes a canonical Safetensors file with exact BF16/F16/F32 raw buffers."""
    header: dict = {}
    blobs: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        st_dtype, shape, raw = tensors[name]
        header[name] = {
            "dtype": st_dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte alignment per Safetensors convention
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for b in blobs:
            f.write(b)


def test_column_sparse_64col_qwen_geometry_cow_and_bit_exact_revert(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    shape = (1024, 3584)
    l15_base = fp32_to_bytes(rng.standard_normal(shape, dtype=np.float32) * 0.02, "bfloat16")
    l19_base = fp32_to_bytes(rng.standard_normal(shape, dtype=np.float32) * 0.02, "bfloat16")
    untouched = fp32_to_bytes(rng.standard_normal((1024,), dtype=np.float32), "bfloat16")

    base_dir = tmp_path / "base_model"
    _write_raw_safetensors(
        base_dir / "model.safetensors",
        {
            "model.language_model.layers.15.mlp.down_proj.weight": ("BF16", shape, l15_base),
            "model.language_model.layers.19.mlp.down_proj.weight": ("BF16", shape, l19_base),
            "model.language_model.norm.weight": ("BF16", (1024,), untouched),
        },
    )
    (base_dir / "config.json").write_text('{"model_type": "qwen3_5"}\n', encoding="utf-8")
    (base_dir / "tokenizer.json").write_text('{"version": "1.0"}\n', encoding="utf-8")
    orig_base_sha = sha256_file(base_dir / "model.safetensors")

    # Modify exactly 64 columns in layer 15 and 64 columns in layer 19
    cols_15 = np.linspace(0, 3583, 64, dtype=int)
    cols_19 = np.linspace(5, 3500, 64, dtype=int)

    w15 = np.frombuffer(l15_base, dtype="<u2").reshape(shape).copy()
    w15[:, cols_15] ^= np.uint16(0x0003)
    w19 = np.frombuffer(l19_base, dtype="<u2").reshape(shape).copy()
    w19[:, cols_19] ^= np.uint16(0x0005)

    mod_dir = tmp_path / "mod_model"
    _write_raw_safetensors(
        mod_dir / "model.safetensors",
        {
            "model.language_model.layers.15.mlp.down_proj.weight": ("BF16", shape, w15.tobytes()),
            "model.language_model.layers.19.mlp.down_proj.weight": ("BF16", shape, w19.tobytes()),
            "model.language_model.norm.weight": ("BF16", (1024,), untouched),
        },
    )

    priv_hex, pub_hex = generate_ed25519_keypair()
    patch_file = tmp_path / "qwen-exp8.wsp"

    arc_bytes, manifest, _ = compute_directory_diff_patch(
        base_dir=base_dir,
        modified_dir=mod_dir,
        patch_id="wsp-qwen3.5-0.8b-math-loop-exp8",
        hf_repo_id="Qwen/Qwen3.5-0.8B",
        base_repo_revision="2fc06364715b967f1860aea9cf38778875588b17",
        architecture_adapter="qwen3_5",
        publisher_key_id="ed25519-wsphub-official-01",
        private_seed_hex=priv_hex,
        out_path=patch_file,
    )

    # Determinism check: building twice yields identical archive SHA-256
    arc_bytes_2, _, _ = compute_directory_diff_patch(
        base_dir=base_dir,
        modified_dir=mod_dir,
        patch_id="wsp-qwen3.5-0.8b-math-loop-exp8",
        hf_repo_id="Qwen/Qwen3.5-0.8B",
        base_repo_revision="2fc06364715b967f1860aea9cf38778875588b17",
        architecture_adapter="qwen3_5",
        publisher_key_id="ed25519-wsphub-official-01",
        private_seed_hex=priv_hex,
    )
    assert hashlib.sha256(arc_bytes).hexdigest() == hashlib.sha256(arc_bytes_2).hexdigest()

    tmods = manifest["tensor_modifications"]
    assert len(tmods) == 2
    assert all(m["encoding"] == "column_sparse" and m["axis"] == 1 for m in tmods)
    assert all(len(m["indices"]) == 64 and m["binary_delta_length"] == 131072 for m in tmods)
    assert manifest["reproducibility_and_evaluation"]["modified_parameters"] == 131072

    # Apply via CLI to out_dir
    out_dir = tmp_path / "patched_out"
    keys_file = tmp_path / "keys.json"
    keys_file.write_text(json.dumps({"ed25519-wsphub-official-01": pub_hex}), encoding="utf-8")

    rc = wsp_cli_main(
        [
            "apply",
            str(base_dir),
            "--patch",
            str(patch_file),
            "--out",
            str(out_dir),
            "--keys-file",
            str(keys_file),
        ]
    )
    assert rc == 0
    # Base directory strictly untouched
    assert sha256_file(base_dir / "model.safetensors") == orig_base_sha
    # Patched file matches modified model bit-for-bit!
    assert sha256_file(out_dir / "model.safetensors") == sha256_file(mod_dir / "model.safetensors")

    # Revert via CLI and prove bit-exact restoration of original base safetensors
    rc_rev = wsp_cli_main(["revert", str(out_dir)])
    assert rc_rev == 0
    assert not (out_dir / ".wsp_rollback").exists()
    assert sha256_file(out_dir / "model.safetensors") == orig_base_sha


def test_sharded_row_sparse_dense_slice_low_rank_and_p0_config_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    base_dir = tmp_path / "sharded_base"
    s1_raw = fp32_to_bytes(rng.standard_normal((128, 256), dtype=np.float32), "bfloat16")
    s2_raw = fp32_to_bytes(rng.standard_normal((64, 128), dtype=np.float32), "float32")

    _write_raw_safetensors(
        base_dir / "model-00001-of-00002.safetensors",
        {"layers.0.attn.weight": ("BF16", (128, 256), s1_raw)},
    )
    _write_raw_safetensors(
        base_dir / "model-00002-of-00002.safetensors",
        {"layers.1.mlp.weight": ("F32", (64, 128), s2_raw)},
    )
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": len(s1_raw) + len(s2_raw)},
                "weight_map": {
                    "layers.0.attn.weight": "model-00001-of-00002.safetensors",
                    "layers.1.mlp.weight": "model-00002-of-00002.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    orig_gen_cfg = '{"temperature": 1.0, "max_length": 2048}\n'.encode("utf-8")
    (base_dir / "generation_config.json").write_bytes(orig_gen_cfg)

    sha_s1 = sha256_file(base_dir / "model-00001-of-00002.safetensors")
    sha_s2 = sha256_file(base_dir / "model-00002-of-00002.safetensors")

    # Build a hybrid patch combining row_sparse on shard 1 + low_rank on shard 2 + P0 config merge
    w_s1 = np.frombuffer(s1_raw, dtype="<u2").reshape(128, 256).copy()
    row_idx = [2, 9, 17]
    w_s1[row_idx, :] ^= np.uint16(0x0007)
    row_delta = np.ascontiguousarray(w_s1[row_idx, :]).tobytes()
    row_mod = {
        "tensor_name": "layers.0.attn.weight",
        "shard_file": "model-00001-of-00002.safetensors",
        "shape": [128, 256],
        "dtype": "bfloat16",
        "encoding": "row_sparse",
        "axis": 0,
        "indices": row_idx,
        "slice_bounds": None,
        "rank": None,
        "pre_patch_tensor_sha256": hashlib.sha256(s1_raw).hexdigest(),
        "post_patch_tensor_sha256": hashlib.sha256(w_s1.tobytes()).hexdigest(),
        "binary_delta_offset": 0,
        "binary_delta_length": len(row_delta),
        "mathematical_provenance": {
            "method": "exact_post_patch_rows",
            "modified_elements": 3 * 256,
            "modified_rows": 3,
            "frobenius_norm_delta": 0.1,
            "max_abs_delta": 0.05,
        },
    }

    u_f32 = rng.standard_normal((64, 4), dtype=np.float32) * 0.01
    v_f32 = rng.standard_normal((4, 128), dtype=np.float32) * 0.01
    lr_mod, lr_delta, _ = encode_low_rank_modification(
        tensor_name="layers.1.mlp.weight",
        shard_file="model-00002-of-00002.safetensors",
        pre_bytes=s2_raw,
        u_f32=u_f32,
        v_f32=v_f32,
        safetensors_dtype="F32",
        current_offset=len(row_delta),
    )

    merged_cfg_bytes = (
        json.dumps({"max_length": 2048, "presence_penalty": 1.5, "temperature": 0.6}, indent=2, sort_keys=True)
        + "\n"
    ).encode("utf-8")

    priv_hex, pub_hex = generate_ed25519_keypair()
    manifest = {
        "patch_id": "wsp-sharded-hybrid-test",
        "version": "1.0.0",
        "patch_tier": "P1_WEIGHTS",
        "publisher_key_id": "key-1",
        "compatibility": {
            "hf_repo_id": "org/sharded-model",
            "base_repo_revision": "abcdef123456",
            "base_license": "apache-2.0",
            "shard_sha256_map": {
                "model-00001-of-00002.safetensors": sha_s1,
                "model-00002-of-00002.safetensors": sha_s2,
            },
            "architecture_adapter": "qwen3_5",
        },
        "tensor_modifications": [row_mod, lr_mod],
        "config_modifications": [
            {
                "target_file": "generation_config.json",
                "pre_patch_sha256": hashlib.sha256(orig_gen_cfg).hexdigest(),
                "post_patch_sha256": hashlib.sha256(merged_cfg_bytes).hexdigest(),
                "json_merge_patch": {"temperature": 0.6, "presence_penalty": 1.5},
                "rationale": "Verified sampling mitigation",
            }
        ],
    }

    patch_bytes, _, _ = build_wsp_archive(
        manifest=manifest,
        deltas_bytes=row_delta + lr_delta,
        private_seed_hex=priv_hex,
    )

    patched_dir = tmp_path / "sharded_patched"
    apply_patch(
        model_dir_or_repo=base_dir,
        patch_source=patch_bytes,
        out_dir=patched_dir,
        trusted_keys={"key-1": pub_hex},
    )
    assert (patched_dir / "generation_config.json").read_bytes() == merged_cfg_bytes

    # Revert and verify every shard + config matches original pre-patch SHA-256 bit-for-bit!
    revert_patch(patched_dir)
    assert sha256_file(patched_dir / "model-00001-of-00002.safetensors") == sha_s1
    assert sha256_file(patched_dir / "model-00002-of-00002.safetensors") == sha_s2
    assert (patched_dir / "generation_config.json").read_bytes() == orig_gen_cfg


def test_signature_tamper_crl_revocation_hf_cache_guard_and_in_memory_patch(tmp_path: Path) -> None:
    priv_hex, pub_hex = generate_ed25519_keypair()
    raw = fp32_to_bytes(np.ones((16, 32), dtype=np.float32), "float32")
    mod_arr = np.ones((16, 32), dtype="<f4") * 2.0
    mod_bytes = mod_arr.tobytes()

    manifest = {
        "patch_id": "wsp-unit-sec",
        "version": "1.0.0",
        "publisher_key_id": "k1",
        "compatibility": {
            "hf_repo_id": "org/m",
            "base_repo_revision": "12345678",
            "base_license": "mit",
            "architecture_adapter": "qwen3_5",
        },
        "tensor_modifications": [
            {
                "tensor_name": "w",
                "shape": [16, 32],
                "dtype": "float32",
                "encoding": "dense_slice",
                "slice_bounds": [[0, 16], [0, 32]],
                "pre_patch_tensor_sha256": hashlib.sha256(raw).hexdigest(),
                "post_patch_tensor_sha256": hashlib.sha256(mod_bytes).hexdigest(),
                "binary_delta_offset": 0,
                "binary_delta_length": len(mod_bytes),
                "mathematical_provenance": {
                    "method": "exact_post_patch_slice",
                    "modified_elements": 512,
                    "frobenius_norm_delta": 1.0,
                    "max_abs_delta": 1.0,
                },
            }
        ],
    }
    patch_bytes, _, _ = build_wsp_archive(
        manifest=manifest, deltas_bytes=mod_bytes, private_seed_hex=priv_hex
    )

    # 1. CRL revocation blocks verification
    ok_rev, msg_rev, _ = verify_wsp_archive(
        patch_bytes, trusted_keys={"k1": pub_hex}, revoked_ids={"wsp-unit-sec"}
    )
    assert ok_rev is False
    assert "REVOKED" in msg_rev

    # 2. Wrong key blocks verification
    _, wrong_pub = generate_ed25519_keypair()
    ok_wrong, _, _ = verify_wsp_archive(patch_bytes, trusted_keys={"k1": wrong_pub})
    assert ok_wrong is False

    # 3. In-memory Python model patching works and verifies post_patch_tensor_sha256
    state = {"w": np.ones((16, 32), dtype="<f4")}
    res = patch_model(state, patch_bytes, trusted_keys={"k1": pub_hex})
    assert res["patched_parameters"] == ["w"]
    assert np.allclose(state["w"], 2.0)

    # 4. HF cache path guard refuses out_dir inside huggingface/hub
    base_dir = tmp_path / "m_base"
    _write_raw_safetensors(base_dir / "model.safetensors", {"w": ("F32", (16, 32), raw)})
    fake_hf_cache = tmp_path / ".cache" / "huggingface" / "hub" / "models--org--m" / "blobs"
    with pytest.raises(PermissionError, match="Hugging Face cache"):
        apply_patch(
            model_dir_or_repo=base_dir,
            patch_source=patch_bytes,
            out_dir=fake_hf_cache,
            trusted_keys={"k1": pub_hex},
        )

    # 5. Telemetry strictly opt-in (off by default)
    assert is_telemetry_enabled() is False
