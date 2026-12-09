# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

# Opt-in WoS AOT spike. Signing is a precondition, not a claim of Windows support.
param(
    [Parameter(Mandatory = $true)][ValidateSet(73, 81)][int]$HtpArch,
    [Parameter(Mandatory = $true)][string]$SignTool,
    [string]$ResultDirectory = (Join-Path $PSScriptRoot ("spike-results-" + [Guid]::NewGuid().ToString("N")))
)

$ErrorActionPreference = "Stop"
$Package = $PSScriptRoot
$SavedEnvironment = @{}
foreach ($Name in @("PATH", "ADSP_LIBRARY_PATH", "ORT_QNN_CUSTOM_OP_DOMAINS", "ORT_QNN_UDO_CONTEXT_DIR", "ORT_QNN_UDO_CONTEXT_TARGET")) {
    $SavedEnvironment[$Name] = [Environment]::GetEnvironmentVariable($Name, "Process")
}

function Invoke-SpikeTest([string]$Filter, [string]$Report) {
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

function Test-SpikeTarget([string]$Actual, [string]$Expected) {
    $Reported = $Actual -split ':'
    $ContextTarget = $Expected -split ':'
    # Dynamic SDM is an unspecified SoC; concrete reported IDs must match.
    return ($Reported.Count -eq 3 -and $ContextTarget.Count -eq 3 -and
        $Reported[0] -eq $ContextTarget[0] -and $Reported[2] -eq $ContextTarget[2] -and
        ($Reported[1] -eq $ContextTarget[1] -or $Reported[1] -eq '2147483647'))
}

function Initialize-SpikeRun($Inputs, [string]$Run, [int]$HtpArch) {
    foreach ($Name in @("onnxruntime_provider_test.exe", "onnxruntime.dll", "onnxruntime_providers_qnn.dll")) {
        if (-not $Inputs.sha256.PSObject.Properties["binaries/$Name"]) {
            throw "Missing Windows binary provenance: $Name"
        }
    }
    foreach ($Property in $Inputs.sha256.PSObject.Properties) {
        $File = Join-Path $Package $Property.Name
        if (-not (Test-Path $File -PathType Leaf) -or
            (Get-FileHash $File -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Property.Value) {
            throw "Spike input changed after staging: $($Property.Name)"
        }
    }
    New-Item -ItemType Directory -Path $Run -Force | Out-Null
    # Copy only the binaries named in the validated snapshot, never live build files.
    foreach ($Property in $Inputs.sha256.PSObject.Properties) {
        if ($Property.Name.StartsWith("binaries/")) {
            Copy-Item (Join-Path $Package $Property.Name) -Destination $Run
        }
    }
    Copy-Item (Join-Path $Package "runtime/$HtpArch/*") -Destination $Run
    Copy-Item (Join-Path $Package "op_packages/htp/hexagon-v$HtpArch/libQnnMyAddOpPackage.so") -Destination $Run
    Copy-Item (Join-Path $Package "contexts/$HtpArch") -Destination (Join-Path $Run "context") -Recurse
}

try {
    if ([Environment]::OSVersion.Platform -ne "Win32NT" -or
        [System.Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture.ToString() -ne "Arm64") {
        throw "The WoS spike requires a native Windows ARM64 process"
    }
    $Signer = Get-Command $SignTool -ErrorAction Stop
    if (-not (Test-Path (Join-Path $Package "spike-inputs.json"))) { throw "Run prepare_custom_op_windows.py first" }
    $Inputs = Get-Content -Raw (Join-Path $Package "spike-inputs.json") | ConvertFrom-Json
    $ResultDirectory = [IO.Path]::GetFullPath($ResultDirectory)
    if (Test-Path $ResultDirectory) { throw "Use a new result directory for each spike run" }
    $Run = Join-Path $ResultDirectory "run"
    # Preserve the originals. Sign and execute only the isolated runtime copy.
    Initialize-SpikeRun $Inputs $Run $HtpArch
    $env:PATH = "$Run;$($env:PATH)"
    $env:ADSP_LIBRARY_PATH = "$Run;$($env:ADSP_LIBRARY_PATH)"
    Remove-Item Env:ORT_QNN_CUSTOM_OP_DOMAINS -ErrorAction SilentlyContinue
    $env:ORT_QNN_UDO_CONTEXT_DIR = $Run
    $env:ORT_QNN_UDO_CONTEXT_TARGET = (Get-Content -Raw (Join-Path $Run "context/target.txt")).Trim()
    Push-Location $Run
    try {
        $global:LASTEXITCODE = 0
        & $Signer.Source $Run 2>&1 | Tee-Object -FilePath (Join-Path $ResultDirectory "signing.log") | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "Custom Op signing failed (exit $LASTEXITCODE)" }
        foreach ($Name in @("test_sign.cat", "testing.inf")) {
            if (-not (Test-Path (Join-Path $Run $Name))) { throw "Signing did not produce $Name" }
        }
        Invoke-SpikeTest "QnnHTPBackendTests.UDO_AOT_QueryTarget" (Join-Path $ResultDirectory "target.results.xml")
        $Actual = (Get-Content -Raw (Join-Path $Run "custom_op_device_target.txt")).Trim()
        $Reported = $Actual -split ':'
        if (-not (Test-SpikeTarget $Actual $env:ORT_QNN_UDO_CONTEXT_TARGET)) {
            throw "Device target $Actual differs from context target $($env:ORT_QNN_UDO_CONTEXT_TARGET)"
        }
        $env:ORT_QNN_UDO_CONTEXT_DIR = Join-Path $Run "context"
        Invoke-SpikeTest "QnnHTPUdoWindowsSpikeTests.UDO_AOT_LoadContext" (Join-Path $ResultDirectory "load.results.xml")
        Invoke-SpikeTest "QnnHTPUdoWindowsSpikeTests.UDO_AOT_InvalidSkelPath" (Join-Path $ResultDirectory "invalid-skel.results.xml")
        @{
            status = "passed"
            sdk_version = $Inputs.sdk_version
            target = $Actual
            context_target = $env:ORT_QNN_UDO_CONTEXT_TARGET
            dynamic_sdm_reported = ($Reported[1] -eq '2147483647')
            op_packages = "MyAdd:libQnnMyAddOpPackage.so:MyAddOpPackageInterfaceProvider:HTP"
            custom_op_domains = $null
            input_manifest = $Inputs
            signed_skel_sha256 = (Get-FileHash (Join-Path $Run "libQnnMyAddOpPackage.so")).Hash
        } | ConvertTo-Json -Depth 8 | Set-Content (Join-Path $ResultDirectory "spike-result.json")
        Write-Host "WoS Custom Op spike passed for V$HtpArch. Evidence: $ResultDirectory"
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
