# Security policy

## Supported versions

| Version | Supported |
| --- | --- |
| Latest release | ✅ |
| Older releases | ❌ (please upgrade) |

From v1.0, security fixes are also backported to the latest patch of the previous minor release.

## Reporting a vulnerability

**Please don't open a public issue for security problems.** Report them privately through GitHub:
go to the repository's **Security** tab and choose **Report a vulnerability**.

Please include:
* a description of the problem and its impact,
* steps or a minimal example to reproduce it,
* the PeftKit, Python and OS versions affected.

What to expect:
* an acknowledgement within **7 days**,
* an assessment and, where confirmed, a planned fix within **30 days**,
* credit in the release notes, unless you prefer otherwise.

## Scope notes

* **Loading models runs code paths that read files from disk.** Only load model folders and Hugging Face Hub
  repositories you trust. PeftKit saves weights in the `safetensors` format, which can't execute code. Loading
  will be restricted to safetensors only before v1.0 (see the [roadmap](docs/roadmap.md)).
* Images are decoded by Pillow. Keep Pillow up to date, since image decoders are a common source of
  vulnerabilities.
