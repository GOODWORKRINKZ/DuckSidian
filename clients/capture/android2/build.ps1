# Сборка Duck-Capture.apk на этом компьютере Windows. Пароль ключа подписи защищён DPAPI и читается только твоей учётной записью.
#   powershell -File clients\capture\android2\build.ps1 -Sdk <Android SDK> -Jdk <JDK 17>
param(
    [Parameter(Mandatory)] [string] $Sdk,
    [Parameter(Mandatory)] [string] $Jdk,
    [string] $Output = "Duck-Capture.apk",
    [string] $Python = "python"
)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Security
$keys = Join-Path $env:LOCALAPPDATA "DuckSidian\CaptureSigning"
$hex = [IO.File]::ReadAllText("$keys\capture.dpapi").Trim()
$sealed = New-Object byte[] ($hex.Length / 2)
for ($i = 0; $i -lt $sealed.Length; $i++) {
    $sealed[$i] = [Convert]::ToByte($hex.Substring($i * 2, 2), 16)
}
$scope = [Security.Cryptography.DataProtectionScope]::CurrentUser
$env:CAPTURE_SIGN_PASS = [Text.Encoding]::Unicode.GetString([Security.Cryptography.ProtectedData]::Unprotect($sealed, $null, $scope))
try {
    & $Python (Join-Path $PSScriptRoot "build.py") --sdk $Sdk --jdk $Jdk --keystore "$keys\capture.p12" --output $Output
    exit $LASTEXITCODE
} finally {
    $env:CAPTURE_SIGN_PASS = ""
}
