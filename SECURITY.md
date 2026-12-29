# Security Policy

## Security Architecture & PR Gates

All changes targeting `main` must pass Pull Request gates enforced by GitHub branch rulesets:

1. **Aikido Security PR Gate** (`Aikido Security PR Gate`) — runs Aikido Local Scanner (`--gating-mode pr --fail-on high`) when `AIKIDO_API_KEY` is configured (or pairs with the Aikido PR Checks GitHub App), plus baseline secret scanning.
2. **GitHub CodeQL SAST** (`GitHub CodeQL SAST (python)`) — semantic static analysis.
3. **Bandit SAST & Privacy Gate Zero-Leak Suite** — checks Python security issues (`bandit -ll -ii`), `ruff`, and verifies `PIIGuardian`, `HybridOrchestrator`, and `ModelSecuritySettings` zero-leak regressions.
4. **Dependency Vulnerability Review & `pip-audit`** — flags vulnerable dependencies on PRs.
5. **CI Unit Tests (Python 3.11–3.13) & Ubuntu `.deb`/GTK4 Verification**.

## Reporting a Vulnerability

Please report security issues via GitHub Security Advisories on `mzia/UbuntuHybridAI` rather than opening a public issue.
