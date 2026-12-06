# One-time setup: generate an upload keystore outside the repo
# (~\.cytohearth\android\cytohearth-upload.jks), export upload_certificate.pem, and save
# the keystore password in Windows Credential Manager (target `cytohearth/android_upload_key`).
param(
    [string]$KeystorePath = (Join-Path $env:USERPROFILE ".cytohearth\android\cytohearth-upload.jks"),
    [string]$VaultTarget = "cytohearth/android_upload_key",
    [string]$Alias = "upload",
    [switch]$Force
)
$ErrorActionPreference = "Stop"

function Resolve-Keytool {
    $cmd = Get-Command keytool -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $jdkMatches = Get-ChildItem "C:\Program Files\Eclipse Adoptium\jdk-21*\bin\keytool.exe" -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty FullName
    if ($jdkMatches) { return $jdkMatches }
    throw "keytool.exe not found on PATH or under Eclipse Adoptium JDK 21."
}

$Keytool = Resolve-Keytool
. (Join-Path $PSScriptRoot "vault.ps1")

if ((Test-Path $KeystorePath) -and -not $Force) {
    throw "Upload keystore already exists at $KeystorePath. Pass -Force only if intentional."
}

function ConvertFrom-SecureStringPlain {
    param([System.Security.SecureString]$Secure)
    $bstr = [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($Secure)
    try { return [System.Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr) }
    finally { [System.Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr) }
}

$ksDir = Split-Path -Parent $KeystorePath
New-Item -ItemType Directory -Force -Path $ksDir | Out-Null
$CertPem = Join-Path $ksDir "upload_certificate.pem"

$sec1 = Read-Host "Enter a new password for the CytoHearth Play upload keystore (min 8 chars)" -AsSecureString
$sec2 = Read-Host "Confirm the upload keystore password" -AsSecureString
$p1 = ConvertFrom-SecureStringPlain $sec1
$p2 = ConvertFrom-SecureStringPlain $sec2
$sec1.Dispose(); $sec2.Dispose()

try {
    if ($p1 -ne $p2) { throw "Passwords did not match." }
    if ($p1.Length -lt 8) { throw "Password must be at least 8 characters." }
    if (Test-Path $KeystorePath) { Remove-Item -Force $KeystorePath }

    $env:CYTO_INIT_KS_PASS = $p1
    try {
        Write-Host "==> Generating 2048-bit RSA upload keystore at $KeystorePath (alias: $Alias)"
        & $Keytool -genkeypair `
            -keystore $KeystorePath `
            -storetype PKCS12 `
            -storepass:env CYTO_INIT_KS_PASS `
            -alias $Alias `
            -keypass:env CYTO_INIT_KS_PASS `
            -keyalg RSA `
            -keysize 2048 `
            -validity 10000 `
            -dname "CN=CRV Science, O=CRV Science, C=US"
        if ($LASTEXITCODE -ne 0) { throw "keytool -genkeypair failed" }

        & $Keytool -export -rfc -keystore $KeystorePath -storepass:env CYTO_INIT_KS_PASS -alias $Alias -file $CertPem
        if ($LASTEXITCODE -ne 0) { throw "keytool -export failed" }
    }
    finally {
        Remove-Item Env:CYTO_INIT_KS_PASS -ErrorAction SilentlyContinue
    }

    [CytoHearthVault]::Write($VaultTarget, $Alias, $p1)
}
finally {
    $p1 = $null; $p2 = $null
}

Write-Host "Upload key ready: $KeystorePath (vault target: $VaultTarget)"
