# Security policy

## Reporting a vulnerability

Open an issue that says you found a security problem and asks for a private contact. Leave out
the details. Please don't describe the vulnerability in public before it is fixed.

## Supported versions

Only the latest version on `main` receives fixes.

## Before you deploy

- The API has no authentication or rate limiting. Run it on a trusted network.
- Load only router models you trained yourself. Opening a model file can run code.
- The [demo](demo/README.md) is a static page. What a visitor types stays in their browser, and
  it does not use the API.

The [threat model](docs/security/threat-model.md) covers what is and isn't protected.
