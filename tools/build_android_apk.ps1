# Build and optionally deploy the CytoHearth Android APK / Play App Bundle (arm64-v8a).
#   (no switches)  debug-signed APK: out\android\cyto-hearth-arm64.apk
#   -Release       release-signed APK: out\android\cyto-hearth-<version>-release.apk (v2 + v3 signing
#                  with the CRV Science Play upload key; defaults to ~\.crvsim\android\crvsim-upload.jks
#                  + Windows Credential Manager target `crvsim/android_upload_key`, or fallback
#                  ~\.cytohearth\android\cytohearth-upload.jks + `cytohearth/android_upload_key`;
#                  override with CYTOHEARTH_UPLOAD_KEYSTORE and CYTOHEARTH_VAULT_TARGET)
#   -Bundle        implies -Release and builds out\android\cyto-hearth-<version>.aab with native debug
#                  symbols for Google Play Android vitals; requires bundletool-all-*.jar under <SDK>\bundletool
#   -Install       install the built APK onto the connected ADB device
#   -Launch        start NativeActivity on the device after installing
param(
    [switch]$Release,
    [switch]$Bundle,
    [switch]$Install,
    [switch]$Launch,
    [string]$Device = ""
)
$ErrorActionPreference = "Stop"
if ($Bundle) { $Release = $true }
if ($Launch) { $Install = $true }

$RepoRoot = Split-Path -Parent $PSScriptRoot

function Resolve-SdkRoot {
    foreach ($candidate in @($env:ANDROID_HOME, $env:ANDROID_SDK_ROOT, (Join-Path $env:LOCALAPPDATA "Android\Sdk"))) {
        if ($candidate -and (Test-Path $candidate)) {
            return $candidate
        }
    }
    throw "Android SDK not found."
}

function Resolve-JdkTool {
    param([string]$ExeName)
    $cmd = Get-Command $ExeName -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $jdkMatches = Get-ChildItem "C:\Program Files\Eclipse Adoptium\jdk-21*\bin\$ExeName" -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty FullName
    if ($jdkMatches) { return $jdkMatches }
    throw "$ExeName not found on PATH or under Eclipse Adoptium JDK 21."
}

$SdkRoot = Resolve-SdkRoot
$PlatformJar = Join-Path $SdkRoot "platforms\android-36\android.jar"
$BuildTools = Join-Path $SdkRoot "build-tools\36.0.0"
$Aapt2 = Join-Path $BuildTools "aapt2.exe"
$D8Bat = Join-Path $BuildTools "d8.bat"
$DexDump = Join-Path $BuildTools "dexdump.exe"
$ZipAlign = Join-Path $BuildTools "zipalign.exe"
$ApkSigner = Join-Path $BuildTools "apksigner.bat"
$NdkRoot = Join-Path $SdkRoot "ndk\27.3.13750724"
$NdkBin = Join-Path $NdkRoot "toolchains\llvm\prebuilt\windows-x86_64\bin"
$ClangExe = Join-Path $NdkBin "clang.exe"
$ReadElf = Join-Path $NdkBin "llvm-readelf.exe"
$Strip = Join-Path $NdkBin "llvm-strip.exe"
$Objcopy = Join-Path $NdkBin "llvm-objcopy.exe"
$LlvmNm = Join-Path $NdkBin "llvm-nm.exe"
$AdbExe = Join-Path $SdkRoot "platform-tools\adb.exe"
$Keytool = Resolve-JdkTool "keytool.exe"
$JavacExe = Resolve-JdkTool "javac.exe"
$JavaExe = Resolve-JdkTool "java.exe"
$PythonExe = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $PythonExe) { throw "python.exe not found on PATH." }

foreach ($required in @($PlatformJar, $Aapt2, $D8Bat, $ZipAlign, $ApkSigner, $ClangExe, $ReadElf, $Strip, $Keytool, $JavacExe, $JavaExe, $PythonExe)) {
    if (-not (Test-Path $required)) { throw "Required tool missing: $required" }
}

$OutDir = Join-Path $RepoRoot "out\android"
$StageDir = Join-Path $OutDir "stage"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

$Manifest = Join-Path $RepoRoot "android\AndroidManifest.xml"
$ResDir = Join-Path $RepoRoot "android\res"
$ResZip = Join-Path $StageDir "res.zip"
$UnalignedApk = Join-Path $StageDir "unaligned.apk"
$AlignedApk = Join-Path $StageDir "aligned.apk"
$Keystore = Join-Path $OutDir "debug.keystore"
$FinalApk = Join-Path $OutDir "cyto-hearth-arm64.apk"

[xml]$ManifestXml = Get-Content $Manifest
$VersionName = $ManifestXml.manifest.versionName
if (-not $VersionName) { throw "Could not read android:versionName from $Manifest" }

$SharedKeystore = Join-Path $env:USERPROFILE ".crvsim\android\crvsim-upload.jks"
$CytoKeystore = Join-Path $env:USERPROFILE ".cytohearth\android\cytohearth-upload.jks"
if ($env:CYTOHEARTH_UPLOAD_KEYSTORE) {
    $UploadKeystore = $env:CYTOHEARTH_UPLOAD_KEYSTORE
    $VaultTarget = if ($env:CYTOHEARTH_VAULT_TARGET) { $env:CYTOHEARTH_VAULT_TARGET } else { "cytohearth/android_upload_key" }
} elseif (Test-Path $SharedKeystore) {
    $UploadKeystore = $SharedKeystore
    $VaultTarget = if ($env:CYTOHEARTH_VAULT_TARGET) { $env:CYTOHEARTH_VAULT_TARGET } else { "crvsim/android_upload_key" }
} else {
    $UploadKeystore = $CytoKeystore
    $VaultTarget = if ($env:CYTOHEARTH_VAULT_TARGET) { $env:CYTOHEARTH_VAULT_TARGET } else { "cytohearth/android_upload_key" }
}

$BundletoolJar = $null
$JarsignerExe = $null
if ($Bundle) {
    $JarsignerExe = Resolve-JdkTool "jarsigner.exe"
    foreach ($required in @($Objcopy, $LlvmNm, $JavaExe, $JarsignerExe)) {
        if (-not (Test-Path $required)) { throw "Required bundle tool missing: $required" }
    }
    $BundletoolJar = Get-ChildItem (Join-Path $SdkRoot "bundletool") -Filter "bundletool-all-*.jar" -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty FullName
    if (-not $BundletoolJar) {
        throw "bundletool not found under $(Join-Path $SdkRoot 'bundletool')"
    }
}

if ($Release) {
    if (-not (Test-Path $UploadKeystore)) {
        throw "Upload keystore missing: $UploadKeystore. Run .\tools\init_android_upload_key.ps1 first."
    }
    . (Join-Path $PSScriptRoot "vault.ps1")
    $FinalApk = Join-Path $OutDir "cyto-hearth-$VersionName-release.apk"
}

Write-Host "==> Configuring NDK r27 environment for aarch64-linux-android (API 26+)"
$env:CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER = $ClangExe
$env:CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS = "-C link-arg=--target=aarch64-linux-android26 -C link-arg=-uANativeActivity_onCreate -C link-arg=-Wl,-z,max-page-size=16384"
$env:CC_aarch64_linux_android = Join-Path $NdkBin "aarch64-linux-android26-clang.cmd"
$env:CXX_aarch64_linux_android = Join-Path $NdkBin "aarch64-linux-android26-clang++.cmd"
$env:AR_aarch64_linux_android = Join-Path $NdkBin "llvm-ar.exe"
$env:RANLIB_aarch64_linux_android = Join-Path $NdkBin "llvm-ranlib.exe"
$env:ANDROID_NDK_ROOT = $NdkRoot
$env:ANDROID_NDK_HOME = $NdkRoot

$BuiltSo = Join-Path $RepoRoot "target\aarch64-linux-android\release\libcyto_hearth.so"
if (Test-Path $BuiltSo) { Remove-Item -Force $BuiltSo }

Write-Host "==> Building cyto_hearth (release cdylib, aarch64-linux-android, v$VersionName)"
Push-Location $RepoRoot
$PrevStrip = $env:CARGO_PROFILE_RELEASE_STRIP
try {
    $env:CARGO_PROFILE_RELEASE_STRIP = "none"
    & cargo +1.99.1 rustc --release --target aarch64-linux-android --lib --crate-type cdylib
    if ($LASTEXITCODE -ne 0) { throw "cargo rustc failed with exit code $LASTEXITCODE" }
}
finally {
    if ($null -eq $PrevStrip) {
        Remove-Item Env:CARGO_PROFILE_RELEASE_STRIP -ErrorAction SilentlyContinue
    } else {
        $env:CARGO_PROFILE_RELEASE_STRIP = $PrevStrip
    }
    Pop-Location
}

if (-not (Test-Path $BuiltSo)) { throw "Expected compiled shared library missing: $BuiltSo" }

Write-Host "==> Verifying ELF exports and NEEDED dependencies on libcyto_hearth.so"
$dynSyms = & $ReadElf --dyn-syms $BuiltSo
if ($LASTEXITCODE -ne 0) { throw "llvm-readelf --dyn-syms failed" }
if (-not ($dynSyms | Select-String -SimpleMatch "ANativeActivity_onCreate")) {
    throw "libcyto_hearth.so does not export ANativeActivity_onCreate"
}

$dynEntries = & $ReadElf -d $BuiltSo
if ($LASTEXITCODE -ne 0) { throw "llvm-readelf -d failed" }
$allowedSystemLibs = @(
    "libandroid.so", "liblog.so", "libEGL.so", "libGLESv2.so", "libGLESv3.so",
    "libvulkan.so", "libdl.so", "libc.so", "libm.so"
)
$neededLibs = @()
foreach ($line in $dynEntries) {
    if ($line -match '\(NEEDED\).*Shared library:\s*\[([^\]]+)\]') {
        $neededLibs += $Matches[1]
    }
}
Write-Host ("    NEEDED libraries: " + ($neededLibs -join ", "))

$StagedSo = Join-Path $StageDir "libcyto_hearth.so"
& $Strip --strip-unneeded -o $StagedSo $BuiltSo
if ($LASTEXITCODE -ne 0) { throw "llvm-strip failed" }
$NativeLibsToPack = @(@{ Name = "libcyto_hearth.so"; Path = $StagedSo })

foreach ($lib in $neededLibs) {
    if ($lib -eq "libc++_shared.so") {
        $CppShared = Join-Path $NdkRoot "toolchains\llvm\prebuilt\windows-x86_64\sysroot\usr\lib\aarch64-linux-android\libc++_shared.so"
        if (-not (Test-Path $CppShared)) { throw "libc++_shared.so missing at $CppShared" }
        $NativeLibsToPack += @{ Name = "libc++_shared.so"; Path = $CppShared }
    } elseif ($allowedSystemLibs -notcontains $lib) {
        throw "Unexpected NEEDED non-system library: $lib"
    }
}

Write-Host "==> Compiling Java NativeActivity subclass into classes.dex (minSdk 26)"
$JavaSrcDir = Join-Path $RepoRoot "android\java"
$JavaFiles = @(Get-ChildItem $JavaSrcDir -Recurse -Filter "*.java" | ForEach-Object { $_.FullName })
if ($JavaFiles.Count -eq 0) {
    throw "No Java sources found under $JavaSrcDir (needed for classes.dex)"
}
$ClassesDir = Join-Path $StageDir "classes"
$DexDir = Join-Path $StageDir "dex"
New-Item -ItemType Directory -Force -Path $ClassesDir, $DexDir | Out-Null
& $JavacExe --release 11 -cp $PlatformJar -d $ClassesDir @JavaFiles
if ($LASTEXITCODE -ne 0) { throw "javac compilation failed" }
$ClassFiles = @(Get-ChildItem $ClassesDir -Recurse -Filter "*.class" | ForEach-Object { $_.FullName })
if ($ClassFiles.Count -eq 0) { throw "javac produced no .class files" }

$PrevJavaHome = $env:JAVA_HOME
$env:JAVA_HOME = Split-Path (Split-Path $JavaExe -Parent) -Parent
try {
    & $D8Bat --release --min-api 26 --lib $PlatformJar --output $DexDir @ClassFiles
    if ($LASTEXITCODE -ne 0) { throw "d8 compilation failed" }
}
finally {
    if ($null -eq $PrevJavaHome) {
        Remove-Item Env:JAVA_HOME -ErrorAction SilentlyContinue
    } else {
        $env:JAVA_HOME = $PrevJavaHome
    }
}
$ClassesDex = Join-Path $DexDir "classes.dex"
if (-not (Test-Path $ClassesDex) -or (Get-Item $ClassesDex).Length -le 0) {
    throw "d8 failed to produce non-empty classes.dex at $ClassesDex"
}
if (Test-Path $DexDump) {
    $dexSummary = & $DexDump -h $ClassesDex | Select-String -Pattern "Class descriptor|file_size"
    if ($LASTEXITCODE -ne 0) { throw "dexdump validation failed on classes.dex" }
    Write-Host ("    classes.dex: {0} bytes ({1} classes)" -f (Get-Item $ClassesDex).Length, $ClassFiles.Count)
}

Write-Host "==> Compiling Android resources with aapt2"
& $Aapt2 compile --dir $ResDir -o $ResZip
if ($LASTEXITCODE -ne 0) { throw "aapt2 compile failed" }

Write-Host "==> Linking base APK with aapt2"
& $Aapt2 link -o $UnalignedApk -I $PlatformJar --manifest $Manifest -R $ResZip --auto-add-overlay
if ($LASTEXITCODE -ne 0) { throw "aapt2 link failed" }

Write-Host "==> Packing classes.dex and arm64-v8a native library"
$soPaths = @($NativeLibsToPack | ForEach-Object { $_.Path })
$PackPy = Join-Path $StageDir "pack_libs.py"
$packScript = @'
import pathlib, sys, time, zipfile
apk_path, dex_path, so_files = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3:]
with zipfile.ZipFile(apk_path, "a", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    zi_dex = zipfile.ZipInfo("classes.dex", time.localtime()[:6])
    zi_dex.compress_type = zipfile.ZIP_DEFLATED
    zi_dex.flag_bits = 0
    zi_dex.external_attr = (0o100644 & 0xFFFF) << 16
    zf.writestr(zi_dex, dex_path.read_bytes())
    for so_file in so_files:
        p = pathlib.Path(so_file)
        zi = zipfile.ZipInfo(f"lib/arm64-v8a/{p.name}", time.localtime()[:6])
        zi.compress_type = zipfile.ZIP_DEFLATED
        zi.flag_bits = 0
        zi.external_attr = (0o100755 & 0xFFFF) << 16
        zf.writestr(zi, p.read_bytes())
'@
[System.IO.File]::WriteAllText($PackPy, $packScript)
& $PythonExe $PackPy $UnalignedApk $ClassesDex @soPaths
if ($LASTEXITCODE -ne 0) { throw "Python APK packing failed" }

Write-Host "==> Aligning APK to 16 KB page boundary (-P 16 -f 4)"
& $ZipAlign -P 16 -f 4 $UnalignedApk $AlignedApk
if ($LASTEXITCODE -ne 0) { throw "zipalign failed" }

if (-not $Release -and -not (Test-Path $Keystore)) {
    Write-Host "==> Generating debug keystore at $Keystore"
    & $Keytool -genkeypair -keystore $Keystore -storepass android -alias androiddebugkey -keypass android -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Android Debug,O=Android,C=US"
    if ($LASTEXITCODE -ne 0) { throw "keytool failed" }
}

try {
    if ($Release) {
        $env:CYTOHEARTH_KS_PASS = Get-VaultSecret $VaultTarget
        Write-Host "==> Signing release APK with upload key ($UploadKeystore, v2 + v3)"
        & $ApkSigner sign --v1-signing-enabled false --v2-signing-enabled true --v3-signing-enabled true `
            --ks $UploadKeystore --ks-key-alias upload --ks-pass env:CYTOHEARTH_KS_PASS --key-pass env:CYTOHEARTH_KS_PASS `
            --out $FinalApk $AlignedApk
    } else {
        Write-Host "==> Signing debug APK (v1 + v2 + v3)"
        & $ApkSigner sign --v1-signing-enabled true --v2-signing-enabled true --v3-signing-enabled true `
            --ks $Keystore --ks-key-alias androiddebugkey --ks-pass pass:android --key-pass pass:android `
            --out $FinalApk $AlignedApk
    }
    if ($LASTEXITCODE -ne 0) { throw "apksigner sign failed" }

    & $ApkSigner verify --verbose $FinalApk | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "apksigner verify failed" }

    & $PythonExe -c "import sys, zipfile; z=zipfile.ZipFile(sys.argv[1]); assert 'classes.dex' in z.namelist(), 'APK missing classes.dex'" $FinalApk
    if ($LASTEXITCODE -ne 0) { throw "APK dex verification failed" }

    $ApkInfo = Get-Item $FinalApk
    Write-Host ("==> Built {0} ({1:N2} MB, includes classes.dex)" -f $FinalApk, ($ApkInfo.Length / 1MB))

    if ($Bundle) {
        Write-Host "==> Linking resources in protobuf form for the Play app bundle"
        $ProtoApk = Join-Path $StageDir "proto.apk"
        & $Aapt2 link --proto-format -o $ProtoApk -I $PlatformJar --manifest $Manifest -R $ResZip --auto-add-overlay
        if ($LASTEXITCODE -ne 0) { throw "aapt2 link --proto-format failed" }

        $BaseZip = Join-Path $StageDir "base.zip"
        $ModulePy = Join-Path $StageDir "base_module.py"
        $moduleScript = @'
import pathlib, sys, time, zipfile
proto_apk, out_zip, dex_path, so_files = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3]), sys.argv[4:]
with zipfile.ZipFile(proto_apk) as src, zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as dst:
    for item in src.infolist():
        name = "manifest/AndroidManifest.xml" if item.filename == "AndroidManifest.xml" else item.filename
        zi = zipfile.ZipInfo(name, item.date_time)
        zi.compress_type = item.compress_type
        dst.writestr(zi, src.read(item))
    zi_dex = zipfile.ZipInfo("dex/classes.dex", time.localtime()[:6])
    zi_dex.compress_type = zipfile.ZIP_DEFLATED
    zi_dex.external_attr = (0o100644 & 0xFFFF) << 16
    dst.writestr(zi_dex, dex_path.read_bytes())
    for so in so_files:
        p = pathlib.Path(so)
        zi = zipfile.ZipInfo(f"lib/arm64-v8a/{p.name}", time.localtime()[:6])
        zi.compress_type = zipfile.ZIP_DEFLATED
        zi.external_attr = (0o100755 & 0xFFFF) << 16
        dst.writestr(zi, p.read_bytes())
'@
        [System.IO.File]::WriteAllText($ModulePy, $moduleScript)
        & $PythonExe $ModulePy $ProtoApk $BaseZip $ClassesDex @soPaths
        if ($LASTEXITCODE -ne 0) { throw "packing base module failed" }

        $UnsignedAab = Join-Path $StageDir "unsigned.aab"
        $FinalAab = Join-Path $OutDir "cyto-hearth-$VersionName.aab"
        $SymFile = Join-Path $StageDir "libcyto_hearth.so.sym"
        & $Objcopy --only-keep-debug $BuiltSo $SymFile
        if ($LASTEXITCODE -ne 0) { throw "llvm-objcopy failed" }
        $symCount = (& $LlvmNm --defined-only $SymFile | Measure-Object -Line).Lines
        if ($symCount -lt 500) { throw "libcyto_hearth.so has too few symbols ($symCount)" }
        Write-Host ("    native symbols: {0:N1} MB ({1} symbols)" -f ((Get-Item $SymFile).Length / 1MB), $symCount)

        Write-Host "==> Building Play app bundle with $(Split-Path -Leaf $BundletoolJar)"
        Push-Location $StageDir
        try {
            & $JavaExe -jar $BundletoolJar build-bundle --modules=base.zip --output=unsigned.aab --overwrite `
                "--metadata-file=com.android.tools.build.debugsymbols/arm64-v8a/libcyto_hearth.so.sym:libcyto_hearth.so.sym"
            if ($LASTEXITCODE -ne 0) { throw "bundletool build-bundle failed" }
        }
        finally {
            Pop-Location
        }

        Write-Host "==> Signing Play app bundle with upload key"
        Copy-Item $UnsignedAab $FinalAab -Force
        & $JarsignerExe -keystore $UploadKeystore -storepass:env CYTOHEARTH_KS_PASS -keypass:env CYTOHEARTH_KS_PASS `
            -sigalg SHA256withRSA -digestalg SHA-256 $FinalAab upload
        if ($LASTEXITCODE -ne 0) { throw "jarsigner failed" }

        & $JavaExe -jar $BundletoolJar validate --bundle=$FinalAab | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "bundletool validate failed" }

        & $PythonExe -c "import sys, zipfile; z=zipfile.ZipFile(sys.argv[1]); names=z.namelist(); assert any(n.startswith('base/dex/') and n.endswith('.dex') for n in names), 'AAB missing base/dex/*.dex'" $FinalAab
        if ($LASTEXITCODE -ne 0) { throw "AAB dex verification failed" }
        Write-Host ("==> Built {0} ({1:N2} MB, includes base/dex/classes.dex)" -f $FinalAab, ((Get-Item $FinalAab).Length / 1MB))
    }
}
finally {
    Remove-Item Env:CYTOHEARTH_KS_PASS -ErrorAction SilentlyContinue
}

if ($Install) {
    $adbArgs = if ($Device) { @("-s", $Device) } else { @() }
    & $AdbExe @adbArgs install -r $FinalApk
    if ($LASTEXITCODE -ne 0) { throw "adb install failed" }
    if ($Launch) {
        & $AdbExe @adbArgs shell am start -n "com.crvscience.cytohearth/com.crvscience.cytohearth.MainActivity"
        if ($LASTEXITCODE -ne 0) { throw "adb am start failed" }
    }
}
