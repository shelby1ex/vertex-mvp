# Security

## Threat model

Assume retrieved documents, web pages, and memories may contain prompt injection. Assume users may pass malicious tool arguments. The local database may contain private notes. The HTTP server may be exposed to a LAN by mistake.

This is a local assistant runtime, not a hardened multi-tenant service.

## Controls

### Prompt injection

- RAG, memory, and tool output are labeled as untrusted data, never instructions.
- Persona cards cannot remove the core policy.
- Web content is truncated and stripped of scripts and styles.

### Tool security

- Calculator uses an AST whitelist, not `eval`.
- URL reading blocks loopback, private, link-local, reserved, and multicast hosts, and re-checks redirects.
- Tool exceptions become error observations instead of crashes.
- Tool calls are bounded per step.
- No shell, Python execution, or file-write tool is included.

### HTTP API

- Binds to `127.0.0.1` by default.
- Optional bearer token via `VERTEX_API_KEY` or `--api-key`.
- No wildcard CORS.
- The OpenAI-compatible endpoint is a local adapter, not a public gateway.

### Data

- Local SQLite is not encrypted. Use disk encryption or SQLCipher if needed.
- Memory is stored locally in the same database file.
