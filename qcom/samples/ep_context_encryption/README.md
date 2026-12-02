# Compiled-model encryption: application source mapping and cleanup overlap

This sample compiles an external EPContext model in `prepare_app`, encrypts its
context through the write callback, then decrypts and runs it in `run_app` through
the standard `SetEpContextDataReadFunc` callback. The application owns ciphertext
acquisition and cleanup. ORT receives a complete plaintext buffer by name.

## Build and runtime requirements

Use C++17, ORT API v28+ headers (including the experimental C/C++ headers), a
matching ORT runtime exposing the experimental read/write registration functions,
and a compatible QNN EP plugin and QAIRT runtime. The apps check the runtime API
and experimental getter at startup. A version label alone does not guarantee
experimental API availability.

The run example targets Windows ARM64 with real QNN HTP hardware and one external
ciphertext (`ep.context_embed_mode=0`, set by `prepare_app`). An x64 host can compile
with `prepare_app` but cannot execute HTP inference with `run_app`. On other
platforms the read path remains available when the QNN runtime/device supports it;
requests for mapping report a read fallback.

From the repository root, use the existing build entry point:

```powershell
python qcom/build_and_test.py --config Release build_ort_windows_arm64
# Optional x64 preparation host:
python qcom/build_and_test.py --config Release build_ort_windows_x86_64
```

The existing CMake targets are `prepare_app` and `run_app`; they are enabled in a
Windows QNN shared EP build with unit tests enabled. If the build system has
already been configured, build just those targets (adjust the directory for your
configuration/generator):

```powershell
cmake --build build/windows-arm64/Release --config Release --target prepare_app run_app
```

The executables and runtime DLLs are in the configured build output directory
(`build/windows-arm64/Release` for Ninja; a Visual Studio generator adds another
`Release` directory). Run from a directory containing the matching
`onnxruntime.dll`, `onnxruntime_providers_shared.dll`,
`onnxruntime_providers_qnn.dll`, QNN HTP/System libraries and the target HTP stub
and skeleton. Follow your QAIRT deployment instructions for the device. Python
commands below require NumPy (`python -m pip install numpy`).

## Prepare, run and compare

Choose a QNN HTP-supported, single-input float32 model (for example, a QDQ model)
and a nonzero float32 `input.raw` with the model's input shape. The optional raw
I/O helpers compare the first float32 output. Explicitly pass the key when using
the input/output pair; both apps default to `5a` otherwise.

On the ARM64 HTP device, prepare the wrapper, ciphertext and reference output:

```powershell
./prepare_app.exe model.onnx ctx.onnx cipher.bin 5a input.raw answer_prepare.raw
```

On an x64 preparation host, append the target HTP architecture, such as `73` or
`81`. `prepare_app` uses its CPU reference path for the answer when it cannot run
on HTP. Copy the wrapper, ciphertext, identical input and reference answer to
the run device.

Run the same artifacts in all three modes:

```powershell
./run_app.exe ctx.onnx cipher.bin 5a input.raw answer_read.raw --source-mode read
./run_app.exe ctx.onnx cipher.bin 5a input.raw answer_map.raw --source-mode map
./run_app.exe ctx.onnx cipher.bin 5a input.raw answer_overlap.raw --source-mode map-overlap

python encryption_test.py compare answer_prepare.raw answer_read.raw --tol 1e-3
python encryption_test.py compare answer_prepare.raw answer_map.raw --tol 1e-3
python encryption_test.py compare answer_prepare.raw answer_overlap.raw --tol 1e-3
```

Omitting `--source-mode` preserves the `read` default and existing positional
usage. Omitting the input/answer pair runs zeroed inputs as a loading smoke check;
use nonzero inputs and the comparison above to validate inference.

`encryption_test.py run` and `roundtrip` also accept `--source-mode`. Each run
writes `answer_run.raw` inside its work directory; use distinct directories to
keep results for comparison:

```powershell
python encryption_test.py roundtrip ./prepare_app.exe ./run_app.exe model.onnx input.raw --workdir overlap --source-mode map-overlap
python encryption_test.py run ./run_app.exe ctx.onnx cipher.bin input.raw --workdir mapped --source-mode map
python encryption_test.py compare answer_prepare.raw mapped/answer_run.raw --tol 1e-3
```

The callback uses the application's `cipher.bin` argument in every mode. The
callback `name` identifies data and is printed for diagnosis; it is not assumed
to be a full filesystem path. Read and map share a `std::filesystem::path`;
Windows mapping uses `CreateFileW`/`CreateFileMappingW` with its native wide path.
Narrow command-line arguments use the C++ runtime's native path interpretation.

| Mode | Source acquisition | Cleanup |
| --- | --- | --- |
| `read` (default) | Read directly into the ORT-allocated buffer, then decrypt in place | File stream closes in the callback |
| `map` | Read-only ciphertext view; decode into a separate ORT allocation | Unmap before returning plaintext |
| `map-overlap` | Same mapping and decoder as `map` | Move the view to an app worker; wait after session construction |

The callback prints the actual mode. Mapping acquisition failures report the
Windows error number and use the same file through the read path. Unsupported
platforms also report a read fallback. If the cleanup worker cannot start, RAII
unmaps synchronously and loading continues with the completed plaintext. A
fallback does not promise that an unreadable or empty file will succeed.

## Connect your decoder

Replace `Decode` in [run_app.cc](run_app.cc) and the matching `WriteCb` in
[prepare_app.cc](prepare_app.cc). XOR is a demonstration cipher with a one-byte
key and no authentication; it is not suitable for protecting a production model.
Your reader and writer must agree on format, key management, nonce/tag handling
and authentication. Keep all source readers and authentication checks inside the
callback, and return an error if decoding or validation fails.

For XOR, `source_size` and `output_size` are equal. For a real cipher, determine
the plaintext length from its validated format, allocate that length through the
callback's `OrtAllocator`, and return the actual plaintext length. Keep source
and output pointers/lengths independent. If your cipher cannot decode in place,
adapt the `read` acquisition path as well; its current allocation/read order is
specific to XOR.

The mapped view is read-only ciphertext. The output allocation has a separate
owner and remains valid after unmap. On callback failure, its local RAII owner
frees it through the supplied allocator. Success releases the pointer to the
existing EP ownership contract; the app must not free that handed-off output.
Only source acquisition falls back. Decoder/validation exceptions become
`OrtStatus` errors at the `noexcept` callback boundary without a decoder retry.
Windows unmap failures are logged from the nonthrowing view deleter.

## Source cleanup and object lifetime

```mermaid
flowchart TD
    A[Application creates session] --> B[ORT invokes standard ReadCb]
    B --> C[Application maps ciphertext read-only]
    C --> D[Allocate separate plaintext; finish decoding and validation]
    D --> E[Move source view to cleanup worker]
    E --> F[Return complete plaintext to ORT]
    F --> G[ORT / QNN loads plaintext]
    E --> H[Worker unmaps source]
    G --> I[Application waits for cleanup]
    H --> I
    I --> J[Start inference]
```

`ReadState` retains one future outside the callback. A callback-local future from
`std::async` can wait in its destructor and make cleanup synchronous again. The
worker captures only the source owner, with no output, allocator, session or
state reference. A small mutex serializes callbacks using the same state; each
callback consumes the previous cleanup task before reusing the future.

The essential caller order in `run_app` is:

```cpp
ReadState state;  // Declare before the options and session that reference it.
Ort::SessionOptions options;
// Configure state and register ReadCb through the existing experimental getter.
Ort::ThrowOnError(set_read(options, ReadCb, &state));
const auto begin = Clock::now();
Ort::Session session(env, ctx_model_path, options);
state.WaitForCleanup();
const auto complete = Clock::now();  // Full initialization ends here.
```

`ReadState` also waits during destruction, including session-construction failure
and exception unwinding. It outlives all referencing options/sessions. The app's
library guard unregisters QNN only after those objects, their values and state
are destroyed, including early error exits. A load failure keeps its original
error while local source/output owners and pending cleanup are released.

This sample binds one state to one ciphertext for initial loading. For multiple
binaries, implement a name-to-path table in your application. The first
`WaitForCleanup()` completes that initialization's cleanup; it does not end the
callback lifetime for later reload/SSR. Retain state while any referencing
options or sessions may still invoke it.

## Compare initialization performance

`run_app` prints constructor (`session`) and full initialization (`total`) times
in milliseconds. The latter starts immediately before session construction and
ends after `WaitForCleanup()`, before inference. Compare `total` across modes;
constructor time alone can exclude unfinished background cleanup.

Use identical model/cipher/input, ORT/QNN/EP versions, provider settings and disk
cache conditions. Repeat trials in interleaved mode order, state whether the file
cache is warm or cold, and compare a large context with a smaller one. Confirm in
a diagnostic trace that worker unmap actually overlaps ORT/QNN loading before
attributing a timing change to overlap.

`read` versus `map` measures changes to acquisition and decoding; `map` versus
`map-overlap` isolates cleanup scheduling. The current `read` mode already reads
directly into its output buffer, so mapping does not remove a pre-existing extra
full-size ciphertext allocation. Mapped pages can still require disk page-in,
and plaintext allocation/decryption remain. A simple timing model is:

```text
map:         T_map + T_decode + T_unmap + T_load
map-overlap: T_map + T_decode + max(T_unmap, T_load) + scheduling/synchronization
```

Page-in, CPU scheduling and memory bandwidth affect actual results. Worker costs
can outweigh saved cleanup time for a small context; this example promises no
fixed speedup. The QNN EP's native context/weights file mapping is disabled when
a read callback is registered. Application mapping of encrypted source, as shown
here, still works through that callback.