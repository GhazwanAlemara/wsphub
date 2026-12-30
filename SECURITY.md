# Security Policy

Do **not** open public GitHub issues for security vulnerabilities or signature bypasses.

Report vulnerabilities to **support@wsphub.dev** with reproduction steps, affected `.wsp` v2.1 version, and impact. We acknowledge valid reports within 48 hours.

## Verification Defaults
- Always verify detached Ed25519 signatures via `wsp verify` before applying any `.wsp` patch.
- `.wsp v2.1` forbids Python `pickle` payloads; reject any untrusted checkpoint outside the safetensors format.
