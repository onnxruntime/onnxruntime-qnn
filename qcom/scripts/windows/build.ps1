# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

param (
    [Parameter(Mandatory = $true,
               HelpMessage = "The architecture for which to build.")]
    [ValidateSet("aarch64", "arm64", "arm64ec", "x86_64")]
    [string]$Arch,

    [Parameter(Mandatory = $false,
               HelpMessage = "If true, build for ARM64x.")]
    [bool]$BuildAsX = $false,

    [Parameter(Mandatory = $false,
               HelpMessage = "If true, build NuGet package.")]
    [bool]$BuildNuget = $false,

    [Parameter(Mandatory = $false,
               HelpMessage = "If true, build archive.")]
    [bool]$BuildArchive = $false,

    [Parameter(Mandatory = $false,
               HelpMessage = "Path to ORT Prebuilt.")]
    [string]$OrtPrebuiltRoot = "",

    [Parameter(Mandatory = $false,
               HelpMessage = "Path to QAIRT SDK.")]
    [string]$QairtSdkRoot,

    [Parameter(Mandatory = $false,
               HelpMessage = "What to do: build|archive|test|generate_sln.")]
    [ValidateSet("build", "archive", "test", "generate_sln")]
    [string]$Mode = "build",

    [Parameter(Mandatory = $false,
               HelpMessage = "The configuration to build.")]
    [ValidateSet("Debug", "Release", "RelWithDebInfo")]
    [string]$Config = "Release",

    [Parameter(Mandatory = $false,
               HelpMessage = "Force regeneration of build system.")]
    [bool]$Update = $false,

    [Parameter(Mandatory = $false,
               HelpMessage = "Build a wheel targeting this Python version.")]
    [ValidateSet("", "3.11", "3.12", "3.13", "3.14")]
    [string]$TargetPyVersion = "",

    [Parameter(Mandatory = $false,
               HelpMessage = "Build QNN EP with internal symbols exported for tests. Not for production.")]
    [bool]$QnnInternalTestSymbols = ($Env:ORT_QNN_INTERNAL_TEST_SYMBOLS -eq "1"),

    [Parameter(Mandatory = $true,
               HelpMessage = "Python virtual environment to activate.")]
    [string]$PyVEnv,

    [Parameter(Mandatory = $false,
               HelpMessage = "Enable QAIRT C++ API path (experimental).")]
    [switch]$UseQairtApi
)

$RepoRoot = (Resolve-Path -Path "$(Split-Path -Parent $MyInvocation.MyCommand.Definition)\..\..\..").Path

. "$RepoRoot\qcom\scripts\windows\tools.ps1"
. "$RepoRoot\qcom\scripts\windows\utils.ps1"

$BuildRoot = (Join-Path $RepoRoot "build")
if ($Env:ORT_BUILD_ROOT) {
    $BuildRoot = [System.IO.Path]::GetFullPath($Env:ORT_BUILD_ROOT)
}
$BuildDirArch = $Arch

if ($Mode -eq "generate_sln") {
    $BuildDir = (Join-Path $BuildRoot "vs")
}
else {
    if ($BuildAsX) {
        switch ($Arch) {
            "ARM64" { $BuildDirArch = "arm64-x-slice" }
            "ARM64ec" { $BuildDirArch = "arm64x" }
            Default { throw "Invalid arch $Arch for ARM64x" }
        }
    }
    $BuildDir = (Join-Path $BuildRoot "windows-$BuildDirArch")
}

if ($QnnInternalTestSymbols) {
    $BuildDir = "$BuildDir-internal-symbols"
}

if (-not (Test-Path $BuildDir)) {
    New-Item -ItemType Directory -Path $BuildDir | Out-Null
}

Enter-PyVenv $PyVEnv

if ($QairtSdkRoot -eq "") {
    $QairtSdkRoot = (Get-QairtRoot)
}
else {
    $QairtSdkRoot = Resolve-Path -Path $QairtSdkRoot
}

$QairtSdkVersion = Get-QairtSdkVersion -QairtSdkRoot $QairtSdkRoot
$OrtTestAssetsRoot = if ($env:ORT_TEST_ASSETS_ROOT) { $env:ORT_TEST_ASSETS_ROOT } else { "" }
$OrtBuildIdentity = & python.exe "$RepoRoot/qcom/scripts/all/ort_build_identity.py" `
    "--sdk=$OrtPrebuiltRoot" "--assets=$OrtTestAssetsRoot"
if ($LASTEXITCODE -ne 0) { throw "Failed to resolve ORT build inputs." }
$OrtIdentityFile = Join-Path $BuildDir "ort-build-identity-$Config.txt"
$SdkIdentityTool = "$RepoRoot\qcom\scripts\all\qairt_sdk_identity.py"
$SdkIdentityFile = Join-Path $BuildDir "qairt-sdk-identity-$Config.json"

# Refresh outputs when an SDK build changes in place, even with the same path.
if ($Mode -eq "build") {
    python.exe $SdkIdentityTool --sdk "$QairtSdkRoot" --check-build (Join-Path $BuildDir $Config)
    if ($LASTEXITCODE -ne 0) {
        # SDK runtime copies run at POST_BUILD and require a fresh build.
        $ConfigOutput = Join-Path $BuildDir $Config
        if (Test-Path -LiteralPath $ConfigOutput) {
            Remove-Item -LiteralPath $ConfigOutput -Recurse -Force
        }
        Remove-Item -LiteralPath $SdkIdentityFile -ErrorAction SilentlyContinue
        $Update = $true
    }
}

if ($Mode -eq "generate_sln") {
    $CMakeGenerator = (Get-InstalledVsGenerator).Generator
    $BuildIsDirty = $true
}
else {
    $CMakeGenerator = (Get-DefaultCMakeGenerator -Arch $Arch)

    if (Test-UpdateNeeded -BuildDir $BuildDir -Config $Config `
            -TargetPyVersion $TargetPyVersion -QairtSdkRoot $QairtSdkRoot `
            -CMakeGenerator $CMakeGenerator -Update $Update -OrtBuildIdentity $OrtBuildIdentity) {
        $BuildIsDirty = $true
        Save-QairtSdkFilePath -BuildDir $BuildDir -Config $Config
        Save-TargetPyVersion -BuildDir $BuildDir -Config $Config -TargetPyVersion $TargetPyVersion
    } else {
        $BuildIsDirty = $false
    }
}

# Regenerate when switching API modes in an existing build directory.
$QairtApiCachePath = Join-Path (Join-Path $BuildDir $Config) "CMakeCache.txt"
$CachedUseQairtApi = $false
if (Test-Path -LiteralPath $QairtApiCachePath) {
    $QairtApiCacheEntry = Select-String -LiteralPath $QairtApiCachePath `
        -Pattern '^onnxruntime_USE_QAIRT_API:[^=]+=(.*)$' | Select-Object -First 1
    if ($QairtApiCacheEntry) {
        $CachedUseQairtApi = $QairtApiCacheEntry.Matches[0].Groups[1].Value -notmatch `
            '^(|0|OFF|NO|FALSE|N|IGNORE|NOTFOUND|.*-NOTFOUND)$'
    }
}
if ($CachedUseQairtApi -ne [bool]$UseQairtApi) {
    $BuildIsDirty = $true
}

$BinDir = Join-Path $BuildDir $Config
if ($CMakeGenerator -ne "Ninja") {
    # Multi-config generators add an extra config directory.
    $BinDir = Join-Path $BinDir $Config
}

$ArchArgs = @()
if ($CMakeGenerator -eq "Ninja") {
    # We don't have Visual Studio to set up the build environment so do it
    # manually with somthing akin to vcvarsall.bat.
    Enter-MsvcEnv -TargetArch $Arch
    # When building ARM64X, build.py needs --$Arch to set BUILD_AS_ARM64X
    # in cmake (controls LINKREPRO capture and arm64x merge).
    if ($BuildAsX -and $Arch -ne "x86_64") {
        $ArchArgs += "--$Arch"
    }
} elseif ($Arch -ne "x86_64") {
    # Tell the EP build that we're cross-compiling to ARM64.
    # We do not do this when using Ninja because our fake vcvars handles
    # cross-compilation flags.
    $ArchArgs += "--$Arch"
}

$CommonArgs = `
    "--build_dir", $BuildDir, `
    "--build_shared_lib", `
    "--cmake_generator", $CMakeGenerator, `
    "--config", $Config, `
    "--parallel"
$CommonArgs += "--cmake_extra_defines", `
    "onnxruntime_ORT_HOME:PATH=$($OrtPrebuiltRoot.Replace('\', '/'))", `
    "onnxruntime_ORT_TEST_ASSETS_HOME:PATH=$($OrtTestAssetsRoot.Replace('\', '/'))"
if ($Env:ORT_BUILD_ROOT) {
    $CmakeDepsMirrorDir = Join-Path $BuildRoot "mirror"
    $CommonArgs += "--cmake_deps_mirror_dir", $CmakeDepsMirrorDir
}

# Use static MSVC runtime for builds to eliminate MSVCP140.dll and
# VCRUNTIME140.dll dependencies from the shipping QNN EP DLL.
if ($Arch -in @("aarch64", "arm64", "arm64ec", "x86_64")) {
    $CommonArgs += "--enable_msvc_static_runtime"
}

$QnnArgs = "--use_qnn", "--qnn_home", "$QairtSdkRoot"
if ($UseQairtApi) {
    $QnnArgs += "--cmake_extra_defines", "onnxruntime_USE_QAIRT_API=ON"
} else {
    $QnnArgs += "--cmake_extra_defines", "onnxruntime_USE_QAIRT_API=OFF"
}
if ($OrtPrebuiltRoot -ne "") {
    $OrtPrebuiltRoot = Resolve-Path -Path $OrtPrebuiltRoot
    $QnnArgs += "--ort_home"
    $QnnArgs += "$OrtPrebuiltRoot"
}
$GenerateBuild = $false
$DoBuild = $false
$BuildWheel = $false
$MakeTestArchive = $false
$RunTests = $false
$TestRunner = "$RepoRoot\qcom\scripts\windows\run_tests.ps1"

# Don't miss the cache due to __TIME__, __DATE__, or __TIMESTAMP__.
$env:CCACHE_SLOPPINESS = "time_macros"

if ($CMakeGenerator -eq "Ninja") {
    $env:Path = "$(Get-CCacheBinDir);" + $env:Path
    $CommonArgs += "--use_cache"
}
else {
    # https://github.com/ccache/ccache/wiki/MS-Visual-Studio#usage-with-cmake
    Assert-Success -ErrorMessage "Failed to copy ccache.exe to $BuildDir\cl.exe" {
        Copy-Item "$(Get-CCacheBinDir)\ccache.exe" "$BuildDir\cl.exe"
    }
    $FakeClCcacheDir = $BuildDir.Replace("\", "/")
    $CommonArgs += `
        "--cmake_extra_defines", "CMAKE_VS_GLOBALS=CLToolExe=cl.exe;CLToolPath=$FakeClCcacheDir;UseMultiToolTask=true", `
        "--cmake_extra_defines", 'CMAKE_MSVC_DEBUG_INFORMATION_FORMAT=$"<"$"<"CONFIG:Debug,Release,RelWithDebInfo">":Embedded">"'
}

$TargetPyExe = $null
if ($TargetPyVersion -ne "")
{
    # Wheels only supported when we can run Python for the target arch.
    $TargetPyExe = (Join-Path (Get-PythonBinDir -Version $TargetPyVersion -Arch $Arch) "python.exe")
    $BuildWheel = $true
    $BuildVEnv = (Join-Path $BuildDir "venv-$TargetPyVersion")
    Write-Host "Building Python wheel using $TargetPyExe"
}
else {
    $BuildVEnv = $PyVEnv
    Write-Host "Not building a Python wheel"
}

if ($BuildAsX) {
    $CommonArgs += "--buildasx"
}

$BuildNugetArgs = @()
if ($BuildNuget) {
    $TargetNugetDir = (Get-NugetBinDir)
    $env:Path = "$TargetNugetDir;" + $env:Path
    $TargetNugetExe = (Join-Path $TargetNugetDir "nuget.exe")
    Assert-Success -ErrorMessage "Failed to fetch the nuget.exe" {
        Get-Command nuget.exe -ErrorAction SilentlyContinue
    }
    Write-Host "Building Nuget using $TargetNugetExe"
    $BuildNugetArgs += "--build_nuget"
}

if ($CMakeGenerator -eq "Ninja") {
    # The default somehow gives us paths that are too long in CI
    $PlatformArgs += "--cmake_extra_defines", "CMAKE_OBJECT_PATH_MAX=240"
}

if ($QnnInternalTestSymbols) {
    $PlatformArgs += "--cmake_extra_defines", "onnxruntime_QNN_ENABLE_INTERNAL_TEST_SYMBOLS=ON"
}

$VersionSuffixArg = @()
if ($env:ORT_VERSION_SUFFIX) {
    $VersionSuffixArg += "--version_suffix", "$env:ORT_VERSION_SUFFIX"
}

$BuildArchiveArgs = @()
if ($BuildArchive) {
    $BuildArchiveArgs += "--build_archive_asset"
}

$BuildWheelArgs = @()
if ($BuildWheel) {
    $BuildWheelArgs += "--build_wheel"
    if ($env:ORT_NIGHTLY_BUILD -eq "1") {
        $BuildWheelArgs += "--wheel_name_suffix=qcom_internal"
        $BuildWheelArgs += "--nightly_build"
    }
}

switch ($Mode) {
    "build" {
        if ($BuildIsDirty) {
            $GenerateBuild = $true
        }

        $DoBuild = $true
    }
    "generate_sln" {
        $GenerateBuild = $true
    }
    "test" {
        $RunTests = $true
        if ($OrtPrebuiltRoot) {
            if ($BuildIsDirty) {
                $GenerateBuild = $true
                $DoBuild = $true
            } elseif ($OrtTestAssetsRoot) {
                $DoBuild = $true
            }
        }
    }
    "archive" {
        $MakeTestArchive = $true
    }
    default {
        throw "Unknown build mode $Mode."
    }
}

$CmakeBinDir = (Get-CMakeBinDir)
$env:Path = "$CmakeBinDir;" + $env:Path

if ($null -eq $env:ORT_BUILD_PRUNE_PACKAGES -or $env:ORT_BUILD_PRUNE_PACKAGES -eq 1) {
    Optimize-ToolsDir
}

Push-Location $RepoRoot

$failed = $false
if ($MakeTestArchive) {
    $VcRedistDir = (Get-VcRedistDir)
    $TestArchivePlatform = "windows-$BuildDirArch"
    if ($QnnInternalTestSymbols) {
        $TestArchivePlatform += "-internal-symbols"
    }
    python.exe "$RepoRoot\qcom\scripts\all\archive_tests.py" `
        "--config=$Config" `
        "--qairt-sdk-root=$QairtSdkRoot" `
        "--target-platform=$TestArchivePlatform" `
        "--vc-redist-dir=$VcRedistDir"
    if (-not $?) {
        $failed = $true
    }
}
else {
    if ($CMakeGenerator -eq "Ninja") {
        $env:Path = "$(Get-NinjaBinDir);" + $env:Path
    }

    # This platform supports running tests on the host. Prep the build directory
    # to run with our ctest wrapper
    if ($TestRunner) {
        if (-not (Test-Path (Join-Path $BuildDir $Config))) {
            New-Item -ItemType Directory (Join-Path $BuildDir $Config) | Out-Null
        }
        Copy-Item -Path $TestRunner -Destination (Join-Path $BuildDir $Config)
        Copy-Item -Path $RepoRoot\qcom\scripts\windows\utils.ps1 -Destination (Join-Path $BuildDir $Config)
        Copy-Item (Join-Path $CMakeBinDir "ctest.exe") -Destination (Join-Path $BuildDir $Config)
        Copy-Item -Path $RepoRoot\qcom\scripts\all\python_test_files.txt -Destination (Join-Path $BuildDir $Config)
    }

    if ($GenerateBuild -or $DoBuild) {
        if (Test-Path -LiteralPath $OrtIdentityFile) {
            Remove-Item -LiteralPath $OrtIdentityFile
        }
        # Failed or configure-only runs must not certify a completed build.
        Remove-Item $SdkIdentityFile -ErrorAction SilentlyContinue
        try {
            $FetchDepsArgs = @()
            if ($OrtPrebuiltRoot) {
                $FetchDepsArgs += "--ort-home=$OrtPrebuiltRoot"
            }
            if ($Env:ORT_BUILD_ROOT) {
                $FetchDepsArgs += "--mirror-dir", $CmakeDepsMirrorDir
            }
            Assert-Success -ErrorMessage "Failed to fetch CMake dependencies" {
                python.exe "$RepoRoot\qcom\scripts\all\fetch_cmake_deps.py" @FetchDepsArgs
            }
            $BuildBatPath = (Join-Path $RepoRoot "build.bat")

            if ($GenerateBuild) {
                if (-not (Test-Path $BuildVEnv)) {
                    Assert-Success -ErrorMessage "Failed to create build virtual environment" {
                        & $TargetPyExe -m venv $BuildVEnv
                    }
                }

                Use-PyVenv -PyVenv $BuildVEnv {
                    Assert-Success { python.exe -m pip install -r "$RepoRoot\uv-requirements.txt" }
                    Assert-Success { uv.exe pip install -r "$RepoRoot\tools\ci_build\github\windows\python\requirements.txt" --tls-ca-store system }
                    Assert-Success -ErrorMessage "Failed to generate build" {
                        & $BuildBatPath --update $ArchArgs $CommonArgs $QnnArgs $PlatformArgs $VersionSuffixArg
                    }
                }
            }

            if ($DoBuild) {
                $BuildOutputDir = (Join-Path $BuildDir $Config)
                Use-PyVenv -PyVenv $BuildVEnv {
                    Assert-Success -ErrorMessage "Failed to build" {
                        & $BuildBatPath --build $ArchArgs $CommonArgs $QnnArgs $PlatformArgs $VersionSuffixArg $BuildNugetArgs $BuildArchiveArgs $BuildWheelArgs
                    }
                }

                if ($CMakeGenerator -in @("Visual Studio 17 2022", "Visual Studio 18 2026")) {
                    $BuildOutputDir = (Join-Path $BuildOutputDir $Config)
                }

                Assert-Success -ErrorMessage "Failed to record QAIRT SDK build identity" {
                    python.exe $SdkIdentityTool --sdk "$QairtSdkRoot" --output "$SdkIdentityFile"
                }

                if ($BuildNuget) {
                    $DistDir = Join-Path $BinDir "dist"
                    if (-not (Test-Path $DistDir)) {
                        New-Item -ItemType Directory -Path $DistDir | Out-Null
                    }
                    foreach ($Pkg in (Get-ChildItem -File -Recurse -Path $BinDir -Filter "Qualcomm.ML.OnnxRuntime.QNN*.nupkg")) {
                        Copy-Item -Path $Pkg.FullName -Destination $DistDir
                    }
                }
            }
            Set-Content -LiteralPath $OrtIdentityFile -Value $OrtBuildIdentity
        }
        finally {
            # Whatever happens, blow away mirror to avoid it showing up in git; it's okay, it's
            # very cheap to regenerate.
            $mirrorDir = Join-Path $RepoRoot "mirror"
            if (Test-Path $mirrorDir) {
                Remove-Item -Recurse -Force $mirrorDir
            }
        }
    }

    if ($RunTests) {

        Push-Location (Join-Path $BuildDir $Config)
        $OnnxModelsRoot = (Get-OnnxModelsRoot)
        $ProviderTestProcesses = 1
        $Arm64InternalTests = $QnnInternalTestSymbols -and $Arch -eq "ARM64" -and -not $BuildAsX
        if ($Arm64InternalTests) {
            $ProviderTestProcesses = 2
        }
        & .\run_tests.ps1 -Config $Config -OnnxModelsRoot $OnnxModelsRoot `
            -ProviderTestProcesses $ProviderTestProcesses -SkipQnnSnapshots:$Arm64InternalTests

        if (-not $?) {
            $failed = $true
        }
    }
}

if ($failed) {
    throw "Build failure"
}

Pop-Location
