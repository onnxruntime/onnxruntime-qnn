# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

# Windows hybrid AOT requires externally prepared Custom Op signing artifacts.
param(
    [Parameter(Mandatory = $true)][ValidateSet(73, 81)][int]$HtpArch,
    [Parameter(Mandatory = $true)][string]$SigningArtifactsDirectory,
    [string]$ResultDirectory = (Join-Path (Split-Path $PSScriptRoot -Parent) ("aot-results-" + [Guid]::NewGuid().ToString("N")))
)

$ErrorActionPreference = "Stop"
$Package = $PSScriptRoot
$SavedEnvironment = @{}
foreach ($Name in @("PATH", "ADSP_LIBRARY_PATH", "ORT_QNN_CUSTOM_OP_DOMAINS", "ORT_QNN_UDO_CONTEXT_DIR", "ORT_QNN_UDO_CONTEXT_TARGET")) {
    $SavedEnvironment[$Name] = [Environment]::GetEnvironmentVariable($Name, "Process")
}

function Invoke-CustomOpTest([string]$Filter, [string]$Report) {
    Remove-Item $Report -ErrorAction SilentlyContinue
    & (Join-Path $Run "onnxruntime_provider_test.exe") "--gtest_filter=$Filter" "--gtest_output=xml:$Report" 2>&1 |
        Tee-Object -FilePath ($Report + ".log") | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "Provider test failed: $Filter (exit $LASTEXITCODE)" }
    if (-not (Test-Path $Report)) { throw "Missing provider test report: $Report" }
    [xml]$Xml = Get-Content -Raw $Report
    $Cases = @($Xml.SelectNodes("//testcase"))
    if ($Cases.Count -ne 1 -or $Cases[0].name -ne ($Filter -split '\.')[-1] -or
        $Xml.SelectNodes("//skipped|//failure|//error|//testcase[@status='notrun']").Count -ne 0 -or
        [int]$Xml.testsuites.tests -ne 1 -or [int]$Xml.testsuites.failures -ne 0 -or
        [int]$Xml.testsuites.disabled -ne 0) {
        throw "Custom Op test failed, skipped, or did not execute: $Filter"
    }
}

function Test-CustomOpTarget([string]$Actual, [string]$Expected) {
    $Reported = $Actual -split ':'
    $ContextTarget = $Expected -split ':'
    # Dynamic SDM is an unspecified SoC; concrete reported IDs must match.
    return ($Reported.Count -eq 3 -and $ContextTarget.Count -eq 3 -and
        $Reported[0] -eq $ContextTarget[0] -and $Reported[2] -eq $ContextTarget[2] -and
        ($Reported[1] -eq $ContextTarget[1] -or $Reported[1] -eq '2147483647'))
}

function Initialize-CustomOpRun($Inputs, [string]$Run, [int]$HtpArch) {
    foreach ($Name in @("onnxruntime_provider_test.exe", "onnxruntime.dll", "onnxruntime_providers_qnn.dll")) {
        if (-not $Inputs.sha256.PSObject.Properties["binaries/$Name"]) {
            throw "Missing Windows binary provenance: $Name"
        }
    }
    foreach ($Property in $Inputs.sha256.PSObject.Properties) {
        $File = Join-Path $Package $Property.Name
        if (-not (Test-Path $File -PathType Leaf) -or
            (Get-FileHash $File -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Property.Value) {
            throw "AOT input changed after staging: $($Property.Name)"
        }
    }
    New-Item -ItemType Directory -Path $Run -Force | Out-Null
    # Preserve binaries-then-runtime precedence using only validated snapshot entries.
    foreach ($Prefix in @("binaries/", "runtime/$HtpArch/", "op_packages/htp/hexagon-v$HtpArch/")) {
        foreach ($Property in $Inputs.sha256.PSObject.Properties) {
            if ($Property.Name.StartsWith($Prefix)) {
                Copy-Item -LiteralPath (Join-Path $Package $Property.Name) -Destination $Run
            }
        }
    }
    $ContextPrefix = "contexts/$HtpArch/"
    foreach ($Property in $Inputs.sha256.PSObject.Properties) {
        if ($Property.Name.StartsWith($ContextPrefix)) {
            $Destination = Join-Path (Join-Path $Run "context") $Property.Name.Substring($ContextPrefix.Length)
            New-Item -ItemType Directory -Path (Split-Path $Destination -Parent) -Force | Out-Null
            Copy-Item -LiteralPath (Join-Path $Package $Property.Name) -Destination $Destination
        }
    }
}

function Copy-SigningArtifacts([string]$Directory, [string]$Run) {
    if (-not (Test-Path $Directory -PathType Container)) {
        throw "Windows hybrid AOT requires externally prepared Custom Op signing artifacts"
    }
    $Artifacts = @(Get-ChildItem -LiteralPath $Directory -File |
        Where-Object { $_.Extension -in @(".cat", ".inf") })
    if (-not ($Artifacts | Where-Object { $_.Extension -eq ".cat" })) {
        throw "Missing signing catalog. Sign the Custom Op package before running Windows hybrid AOT"
    }
    $Artifacts | Copy-Item -Destination $Run
}

try {
    if ([Environment]::OSVersion.Platform -ne "Win32NT" -or
        [System.Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture.ToString() -ne "Arm64") {
        throw "The Windows AOT workflow requires a native Windows ARM64 process"
    }
    if (-not (Test-Path (Join-Path $Package "aot-inputs.json"))) { throw "Run prepare_custom_op_windows.py first" }
    $Inputs = Get-Content -Raw (Join-Path $Package "aot-inputs.json") | ConvertFrom-Json
    $ResultDirectory = [IO.Path]::GetFullPath($ResultDirectory)
    if (Test-Path $ResultDirectory) { throw "Use a new result directory for each AOT run" }
    $Run = Join-Path $ResultDirectory "run"
    # Preserve the originals and execute only the isolated runtime copy.
    Initialize-CustomOpRun $Inputs $Run $HtpArch
    Copy-SigningArtifacts $SigningArtifactsDirectory $Run
    $env:PATH = "$Run;$($env:PATH)"
    $env:ADSP_LIBRARY_PATH = "$Run;$($env:ADSP_LIBRARY_PATH)"
    Remove-Item Env:ORT_QNN_CUSTOM_OP_DOMAINS -ErrorAction SilentlyContinue
    $env:ORT_QNN_UDO_CONTEXT_DIR = $Run
    $env:ORT_QNN_UDO_CONTEXT_TARGET = (Get-Content -Raw (Join-Path $Run "context/target.txt")).Trim()
    Push-Location $Run
    try {
        Invoke-CustomOpTest "QnnHTPBackendTests.UDO_AOT_QueryTarget" (Join-Path $ResultDirectory "target.results.xml")
        $Actual = (Get-Content -Raw (Join-Path $Run "custom_op_device_target.txt")).Trim()
        $Reported = $Actual -split ':'
        if (-not (Test-CustomOpTarget $Actual $env:ORT_QNN_UDO_CONTEXT_TARGET)) {
            throw "Device target $Actual differs from context target $($env:ORT_QNN_UDO_CONTEXT_TARGET)"
        }
        $env:ORT_QNN_UDO_CONTEXT_DIR = Join-Path $Run "context"
        Invoke-CustomOpTest "QnnHTPUdoWindowsAotTests.UDO_AOT_LoadContext" (Join-Path $ResultDirectory "load.results.xml")
        Invoke-CustomOpTest "QnnHTPUdoWindowsAotTests.UDO_AOT_InvalidSkelPath" (Join-Path $ResultDirectory "invalid-skel.results.xml")
        @{
            status = "passed"
            sdk_version = $Inputs.sdk_version
            target = $Actual
            context_target = $env:ORT_QNN_UDO_CONTEXT_TARGET
            dynamic_sdm_reported = ($Reported[1] -eq '2147483647')
            op_packages = "MyAdd:libQnnMyAddOpPackage.so:MyAddOpPackageInterfaceProvider:HTP"
            custom_op_domains = $null
            input_manifest = $Inputs
            custom_op_sha256 = (Get-FileHash (Join-Path $Run "libQnnMyAddOpPackage.so")).Hash
        } | ConvertTo-Json -Depth 8 | Set-Content (Join-Path $ResultDirectory "aot-result.json")
        Write-Host "WoS Custom Op AOT workflow passed for V$HtpArch. Evidence: $ResultDirectory"
    } finally {
        Pop-Location
    }
} catch {
    Write-Error $_ -ErrorAction Continue
    exit 1
} finally {
    foreach ($Name in $SavedEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($Name, $SavedEnvironment[$Name], "Process")
    }
}
