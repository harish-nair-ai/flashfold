# Security policy

## Supported versions

Security fixes go into the latest release.

| Version | Supported |
|---|:---:|
| 0.1.x | ✅ |

## Reporting a vulnerability

Please **don't** open a public issue. Report it privately through [GitHub's private vulnerability reporting](https://github.com/harish-nair-ai/flashfold/security/advisories/new). We'll reply within a few days, agree on a fix and a date to disclose it, and credit you unless you'd rather we didn't.

## Scope

flashfold makes no network calls and runs no code from the conversations it reads. The most likely issues are:

- input that makes `fold`, `compact` or `recall` crash, hang or use a lot of memory
- archives or `Store` databases from an untrusted source

Text that flashfold copies from a conversation into the digest is still that conversation's text. Treat it with the same care you give the original messages.
