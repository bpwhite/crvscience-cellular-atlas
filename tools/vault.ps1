# Read/write a generic credential password in Windows Credential Manager (shared CRV Science
# upload key target `crvsim/android_upload_key` or app-specific `cytohearth/android_upload_key`).
# Dot-source this file, then call `Get-VaultSecret "<target>"`.
# Never print or log the returned value.

if (-not ("CytoHearthVault" -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;

public static class CytoHearthVault {
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    struct CREDENTIAL {
        public int Flags;
        public int Type;
        public string TargetName;
        public string Comment;
        public long LastWritten;
        public int CredentialBlobSize;
        public IntPtr CredentialBlob;
        public int Persist;
        public int AttributeCount;
        public IntPtr Attributes;
        public string TargetAlias;
        public string UserName;
    }

    [DllImport("advapi32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern bool CredReadW(string target, int type, int flags, out IntPtr cred);

    [DllImport("advapi32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern bool CredWriteW(ref CREDENTIAL userCredential, int flags);

    [DllImport("advapi32.dll")]
    static extern void CredFree(IntPtr cred);

    public static string Read(string target) {
        IntPtr p;
        if (!CredReadW(target, 1, 0, out p)) {
            return null;
        }
        try {
            var c = (CREDENTIAL)Marshal.PtrToStructure(p, typeof(CREDENTIAL));
            if (c.CredentialBlob == IntPtr.Zero || c.CredentialBlobSize <= 0) {
                return null;
            }
            return Marshal.PtrToStringUni(c.CredentialBlob, c.CredentialBlobSize / 2);
        } finally {
            CredFree(p);
        }
    }

    public static void Write(string target, string userName, string secret) {
        IntPtr blob = Marshal.StringToCoTaskMemUni(secret);
        try {
            var c = new CREDENTIAL {
                Flags = 0,
                Type = 1, // CRED_TYPE_GENERIC
                TargetName = target,
                Comment = "CytoHearth Android Play Store upload keystore password",
                LastWritten = 0,
                CredentialBlobSize = secret.Length * 2,
                CredentialBlob = blob,
                Persist = 2, // CRED_PERSIST_LOCAL_MACHINE
                AttributeCount = 0,
                Attributes = IntPtr.Zero,
                TargetAlias = null,
                UserName = userName
            };
            if (!CredWriteW(ref c, 0)) {
                int err = Marshal.GetLastWin32Error();
                throw new System.ComponentModel.Win32Exception(err, "CredWriteW failed");
            }
        } finally {
            Marshal.ZeroFreeCoTaskMemUnicode(blob);
        }
    }
}
'@
}

function Get-VaultSecret {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Target
    )
    $s = [CytoHearthVault]::Read($Target)
    if (-not $s) {
        throw "No credential '$Target' found in Windows Credential Manager. Run .\tools\init_android_upload_key.ps1 first."
    }
    return $s
}
