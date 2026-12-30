# AGENTS.md — Guide for AI Coding Agents

1. **Scope:** Zero-pickle Safetensors Copy-on-Write patch CLI (`wsp_cli`) and open-weight architecture adapters (`wsp_adapters`).
2. **Rules:**
   - Never weaken Ed25519 signature or RFC 8785 canonical JSON verification.
   - Never introduce `pickle`, `torch.load(..., weights_only=False)`, or arbitrary code execution.
   - Preserve exact BF16 <-> FP32 bit-shift round-trip fidelity in `wsp_cli/bf16.py`.
3. **Verify before PR:** Run `wsp --help` and unit tests covering every modified module.
