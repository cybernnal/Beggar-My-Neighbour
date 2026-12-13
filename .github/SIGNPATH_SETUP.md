# SignPath Foundation Code-Signing Setup

This repository is pre-wired for free Open Source Authenticode code signing via
[SignPath Foundation](https://signpath.org/) using `.github/workflows/release.yml`.
Signing is opt-in via the repository variable `SIGNPATH_ENABLED`: until enabled,
tagged releases still build, test, and package unsigned fallback kits cleanly.

---

## 1. Prerequisites Already Met in This Repository

- OSI-approved `LICENSE` (MIT License) at repository root.
- Windows PE `VERSIONINFO` (`1.1.0.0`, `"Beggar-My-Neighbour (BMN) Record Hunter"`,
  `"Tom Billard / cybernnal"`) and `asInvoker` DPI-aware manifest embedded in
  `bmn_hunter.exe`, `bmn_bench.exe`, and `bmn_final_verify.exe`.
- Reproducible GitHub Actions CI build (`.github/workflows/release.yml`) that
  compiles from source on `windows-latest`, runs CPU unit tests + Nessler
  `1,164 / 8,344` verification, and uploads `unsigned-exes` before signing.

---

## 2. Apply to SignPath Foundation

1. Submit an open-source application at **https://signpath.org/terms** (or via
   the SignPath Foundation onboarding portal).
2. Provide the repository URL:
   `https://github.com/cybernnal/Beggar-My-Neighbour`
3. Wait for approval and creation of the SignPath organization and
   `beggar-my-neighbour` project.

---

## 3. Install the SignPath GitHub App & Configure Signing Policy

1. Install the **SignPath.io GitHub App** on `cybernnal/Beggar-My-Neighbour`
   so SignPath can verify the GitHub Actions workflow run and fetch the
   `unsigned-exes` build artifact directly from GitHub.
2. In the SignPath dashboard:
   - Create project slug: `beggar-my-neighbour`
   - Create signing policy slug: `release-signing` (linked to the SignPath
     Foundation Open Source certificate and requiring CI origin from
     `.github/workflows/release.yml` on `refs/tags/v*`).
   - Create an API token (CI User) with submit permission on `release-signing`.
3. Upload the following **Artifact Configuration** (`ArtifactConfiguration.xml`)
   for `beggar-my-neighbour` to match the `unsigned-exes` zip uploaded by the
   `build` job:

```xml
<?xml version="1.0" encoding="utf-8"?>
<artifact-configuration xmlns="http://signpath.io/artifact-configuration/v1">
  <zip-file>
    <pe-file path="bmn_hunter.exe" />
    <pe-file path="bmn_bench.exe" />
    <pe-file path="bmn_final_verify.exe" />
  </zip-file>
</artifact-configuration>
```

---

## 4. Configure GitHub Repository Secrets & Variables

In GitHub: **Settings -> Secrets and variables -> Actions**:

### Repository Secrets
| Name | Value |
| :--- | :--- |
| `SIGNPATH_API_TOKEN` | SignPath CI user API token |
| `SIGNPATH_ORGANIZATION_ID` | SignPath organization UUID |

### Repository Variables
| Name | Value |
| :--- | :--- |
| `SIGNPATH_ENABLED` | Set to `true` once SignPath is configured (leave unset or `false` to skip signing and package unsigned kits) |

---

## 5. Triggering a Signed Release

1. Push an annotated or lightweight version tag:
   ```powershell
   git tag v1.1.0
   git push origin v1.1.0
   ```
2. `.github/workflows/release.yml` runs `build` -> `sign` -> `package`,
   generates `SHA256SUMS.txt`, and publishes `bmn_hunter_kit.zip`,
   `bmn_bench_kit.zip`, `bmn_final_verify.exe`, and `SHA256SUMS.txt` to the
   GitHub Release.
3. For a dry-run without publishing a release, trigger **Release Build, Sign &
   Package** via **Actions -> Run workflow** (`workflow_dispatch`).

---

## 6. Microsoft Defender / SmartScreen False-Positive Submission (WDSI)

Even with clean PE metadata or a fresh certificate, new binaries can initially
trigger Windows Defender SmartScreen until reputation builds. Submit signed (or
unsigned) release binaries for clean classification at:

- **Microsoft Security Intelligence (WDSI) Software Developer Submission:**
  https://www.microsoft.com/en-us/wdsi/filesubmission
  (Select **Software developer**, upload `bmn_hunter.exe` / `bmn_bench.exe` /
  `bmn_final_verify.exe`, and include the GitHub Release URL and SHA-256 hash.)
