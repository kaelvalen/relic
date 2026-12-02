# Security Policy

## Supported Versions

Security fixes apply to the current release line on `main`. Earlier versions and
the archived pre-LLM library (`archive/pre-llm-library`) do not receive updates.

| Version | Supported |
| :-- | :-- |
| `0.3.x` (`main`) | Yes |
| `< 0.3.0` | No |

## Reporting a Vulnerability

Do not open a public GitHub issue for a security vulnerability.

Send a report by email to `yintsukuyomi@proton.me` with:

- The affected files, commit hash, or package version.
- Steps to reproduce or a minimal proof of concept.
- A description of the impact and any suggested mitigation.

Reports are acknowledged within 7 days. Once confirmed, we will work on a fix
and coordinate disclosure before publishing details.

## Trust Boundaries and Known Considerations

RELIC is a research library intended for trusted local environments. Keep these
boundaries in mind when using it:

- **Saved stores and checkpoints**: `Ledger.load` loads serialized state with
  `torch.load(..., weights_only=False)`, which relies on Python pickle
  deserialization. Never load a store or checkpoint from an untrusted source.
- **Model revisions**: Base models are loaded by Hugging Face model identifier,
  and the ledger state hash currently covers the model name rather than its
  pinned revision. Pin model revisions explicitly where integrity matters.
- **Multi-process access**: Transactional guarantees serialize threads within a
  single process. Concurrent writes from multiple processes to the same store
  path are not coordinated.
- **Routing and leakage**: Stored facts and queries are assumed to come from
  trusted callers. Near-neighbour relation leakage and wrong-route behavior are
  documented research limitations in [README.md](README.md#limitations), not
  security boundaries.
