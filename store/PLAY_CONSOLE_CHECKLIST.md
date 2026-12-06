# Google Play Console: setup checklist (CRV Science Cell Atlas)

What is ready in this repository, and what the account owner completes in Google Play Console.

## Ready

- [x] Signed release APK + Play App Bundle pipeline: `.\tools\build_android_apk.ps1 -Bundle` produces `out\android\cyto-hearth-<version>-release.apk` and `out\android\cyto-hearth-<version>.aab`, signed with the CRV Science Play upload key (`targetSdkVersion 36`, 16 KB ELF page alignment, `arm64-v8a`, native `.sym` debug symbols embedded for Play crash symbolication)
- [x] Manifest & Cargo version guard tests: `cargo test --all-targets` verifies `Cargo.toml` `version`, `android:versionName`, and `android:versionCode = major * 10000 + minor * 100 + patch` (`1.6.0` -> `10600`) stay in sync
- [x] Privacy policy: `store/privacy-policy.md` (embedded offline inside the app via the About & Privacy modals) and standalone hostable `store/privacy-policy.html`
- [x] Store listing text: `store/LISTING.md`
- [x] Closed testing playbook: `store/CLOSED_TEST.md`
- [x] Store graphics & 16:9 screenshots: `store/graphics/icon-512.png`, `store/graphics/feature-graphic-1024x500.png`, and `store/screenshots/{phone,tablet,desktop}/*.jpg` via `.\tools\make_store_assets.ps1`

## Upload key setup (shared CRV Science Play upload key)

1. CRV Science Cell Atlas reuses the shared CRV Science Google Play upload keystore at `~\.crvsim\android\crvsim-upload.jks` (`PKCS12`, alias `upload`), backed up in Google Drive (`google_play`), with its password stored in Windows Credential Manager (`crvsim/android_upload_key`). Never commit `.jks`, `.keystore`, or password files to git.
2. On a fresh machine without `~\.crvsim\android\crvsim-upload.jks`, copy it from Google Drive (`google_play`) and store its password in Windows Credential Manager (`crvsim/android_upload_key`), or initialize an app-specific key with `.\tools\init_android_upload_key.ps1` (overriding with `CYTOHEARTH_UPLOAD_KEYSTORE` / `CYTOHEARTH_VAULT_TARGET` if needed).
3. Build the signed release APK and `.aab` bundle:
   ```powershell
   .\tools\build_android_apk.ps1 -Bundle
   ```

## Account setup (one-off)

1. Ensure your Google Play Developer account is verified at `play.google.com/console`.
2. New **personal** developer accounts must run a **closed test with at least 12 testers opted in for 14 consecutive days** before applying for production access (Internal testing does not count toward the 14-day gate).

## Create the app

1. Create app: name **CRV Science Cell Atlas**, default language English (US), **App**, **Paid** ($9.99 USD one-time purchase — or Free if you decide to offer it free; no ads, no IAPs, no subscriptions), accept declarations.
2. **Play App Signing**: keep **Play App Signing** enabled (default). When you upload `out\android\cyto-hearth-<version>.aab`, Google registers your upload key certificate from the signed bundle and holds the app signing key.

## App content (Policy > App content)

| Form | Answer |
|---|---|
| Privacy policy | `https://crvscience.com/cytohearth/privacy` (host `store/privacy-policy.html` there) |
| Ads | **No**, the app does not contain ads |
| App access | All functionality is available without special access or login |
| Content rating | IARC questionnaire, category **Educational / Reference**; see notes below |
| Target audience | Recommended **13+** (avoids Google Play Families policy review overhead while serving AP Biology & college learners; add Teacher-Approved review later only if targeting <13 directly) |
| News app | **No** |
| Data safety | See below |
| Government / Financial / Health | **No** (educational biology simulator, not a medical/diagnostic device) |
| Advertising ID | **No** (zero `AD_ID` permission declared) |

### Data safety

- Does your app collect or share any of the required user data types? **No**
- Account deletion: not applicable (no user accounts)

This matches the manifest and build: `android/AndroidManifest.xml` declares **zero** `<uses-permission>` entries, there is no internet permission, no advertising SDK, no analytics SDK, and all SQLite save slots (`cyto_hearth.db`) remain inside private on-device app storage.

### Content rating (IARC) notes

- **Violence, Sexual Content, Strong Language, Drugs, Gambling, Horror, User Interaction / UGC, Location Sharing, Digital Purchases**: **None / No** across all categories. Expect **ESRB Everyone / PEGI 3** educational rating.
- *Toxoplasma gondii* and cnidocyte nematocyst biology are presented purely as scientific cellular microscopy models with educational study cards and BioNumbers/PMC citations.

## Store listing (Grow users > Store presence)

- Paste title, short description, and full description from `store/LISTING.md`
- Upload `store/graphics/icon-512.png` (512x512) and `store/graphics/feature-graphic-1024x500.png` (1024x500)
- Upload `store/screenshots/phone/*.jpg` (up to 8) for Phone, and `store/screenshots/tablet/*.jpg` (8) for 7-inch and 10-inch Tablets (or upload from `out/android/play-store-screenshots/`)
- Category: **Education**, contact email `bpcwhite@gmail.com`, website `https://crvscience.com`, privacy policy URL `https://crvscience.com/cytohearth/privacy`

## Device catalog (Release > Device catalog)

- `android/AndroidManifest.xml` requires **Vulkan 1.1** (`0x401000`) and targets `arm64-v8a`, `minSdkVersion 26`, `targetSdkVersion 36`, 16 KB ELF page alignment
- Supports landscape phones and tablets (`sensorLandscape`)

## Testing & update workflow

1. **Internal testing**: upload `out\android\cyto-hearth-<version>.aab`, install via Play link on a test device, verify Guided Tour, Cell Codex turntable, 14 lineages, Cnidocyte harpoon trigger, Immune Tree animation, Guided Labs, and About/Privacy modals.
2. **Closed testing**: follow `store/CLOSED_TEST.md` (12+ testers opted in for 14 consecutive days).
3. **Every new release**:
   - Bump `version` in `Cargo.toml` (e.g. `1.6.0` -> `1.6.1`)
   - Update `android:versionName` and `android:versionCode` (`major * 10000 + minor * 100 + patch`) in `android/AndroidManifest.xml`
   - Run `cargo test --all-targets` to verify Cargo/Manifest parity and Playwright/Student Bot invariants
   - Run `.\tools\build_android_apk.ps1 -Bundle` and smoke test `out\android\cyto-hearth-<version>-release.apk` before uploading `.aab` to Play Console
