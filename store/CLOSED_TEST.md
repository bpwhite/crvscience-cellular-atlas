# Closed test on Google Play (CRV Science Cell Atlas)

A new personal developer account must run a **closed test with at least 12 testers opted in for 14 consecutive days** before applying for production access. This file covers building the release `.aab`, setting up the closed track, messaging testers, and verifying every feature.

The one-off account, Data safety, IARC rating, and Store listing setup is in `PLAY_CONSOLE_CHECKLIST.md`.

## 1. Build

```powershell
.\tools\build_android_apk.ps1 -Bundle
```

This builds `out\android\cyto-hearth-<version>.aab` and `out\android\cyto-hearth-<version>-release.apk`, signed with the CRV Science upload key (`v2` + `v3` on APK, JAR-signed `.aab` with native debug symbols). Every Play upload requires a higher `android:versionCode` in `android/AndroidManifest.xml` (`major * 10000 + minor * 100 + patch`). Tests verify Cargo/Manifest parity automatically.

| Build | versionCode | versionName |
|---|---|---|
| First Play Store closed test | 10600 | 1.6.0 |
| Tablet playtest & Radial/RBC/Env release | 10700 | 1.7.0 |

Before uploading the `.aab`, install the matching release APK on your tablet or phone (`.\tools\build_android_apk.ps1 -Bundle -Install -Launch`) and smoke-test all panels and modes.

## 2. Play Console setup (account owner)

1. **Testers list.** Reuse or create a Google Group (e.g. `crvsim-testers@googlegroups.com`) with 15–20 testers so a couple of dropouts never break the 14-day requirement. Testers need an Android phone or tablet supporting Vulkan 1.1 (`minSdkVersion 26`, Android 8.0+, most devices from 2019 onward).
2. **Track.** Go to *Test and release > Testing > Closed testing*, select or create a track, and attach your Google Group under *Testers*.
3. **Feedback channel.** Set your email (`bpcwhite@gmail.com`) or feedback form URL on the Testers tab.
4. **Release.** Upload `out\android\cyto-hearth-<version>.aab`, paste the release notes below, review, and roll out.
5. **Countries.** Ensure every tester's country/region is selected on the track.
6. **Opt-in link.** Copy the Play Store tester opt-in URL and send the message in section 4.

## 3. Release notes (Play "What's new", 500 characters max)

```
<en-US>
CRV Science Cell Atlas v1.7.0:
• Two-ring Cell Atlas Radial & Tools Radial + Samsung tablet taskbar spacing
• New Red Blood Cell (Erythrocyte) lineage, "Env" tissue views & "2 Cells" Final Cytokinesis
• Upgraded kidney-bean mitochondria, 3-myofibril Muscle, NK target synapse & chromatin picking
• 15 lineages, Cell Codex, Guided Tour, 17 Guided Labs & 36 Study Quiz questions
</en-US>
```

## 4. Message to testers

> Hi! I'm testing my Android educational app **CRV Science Cell Atlas**, an interactive 3D cellular biology workstation with 15 cell lineages, 39 organelles, Stokes fluid dynamics, a Cell Codex, and 17 Guided Labs. Google asks new apps to run a 14-day closed test before public launch, and I'd appreciate your help:
>
> 1. On your Android phone or tablet, open this link and tap **Become a tester**: `<opt-in link>`
> 2. Install **CRV Science Cell Atlas** from the Google Play link on that page.
> 3. **Keep it installed for at least 14 days**, opening it every few days for a minute or two.
> 4. Reply with feedback (plus your device model and app version shown in **About**) at `<feedback link or bpcwhite@gmail.com>`.
>
> CRV Science Cell Atlas works 100% offline: zero ads, zero accounts, zero permissions, and zero data collection. Runs in landscape.

## 5. What to ask testers to try

Ask testers to note their device model and app version (visible under **About**):

- **First launch & Guided Tour.** Tap **Guided Tour** in the top bar and step through all 8 cards (3D orbit, picking the Nucleus Study Card, Confocal stain, Cell Codex, firing the Cnidocyte harpoon, opening Guided Labs).
- **Cell Codex.** Open **Cell Codex**, spin the 3D turntable, browse all 4 groups, and tap **Open in Lab Workbench**.
- **Lineages & Special Animations.** Switch through all 14 lineages: open **Immune** to animate HSC -> Neutrophil/Plasma differentiation, trigger **Cnidocyte** harpoon discharge (`Fire Trigger`), and check Plant turgor plasmolysis.
- **Cutaway & Z-Slice.** Cycle through Wedge, Coronal Half, Intact, and Interactive Z-Slice modes alongside Bio-PBR, Confocal, and Cryo-EM stains.
- **Labs, Quiz & Persistence.** Complete a Guided Lab milestone, answer a few Quiz questions, save a slot in SQLite (`Save / Load`), leave the app, and verify clean reload.
- **About & Privacy Policy.** Open **About** and **Open Full Privacy Policy** to verify readability on your screen size.
- **Stability & Ergonomics.** Report any clipped panels, tiny touch targets, thermal throttling, or crashes.

## 6. During the 14 days

- Check **Android vitals** (crashes/ANRs) and **Pre-launch report** screenshots after every `.aab` upload.
- Any shipped bugfix increments `versionCode` and uploads to the same Closed Testing track without resetting the 14-day tester opt-in counter.
- After 14 consecutive days with 12+ opted-in testers, click **Apply for production** in Play Console.
