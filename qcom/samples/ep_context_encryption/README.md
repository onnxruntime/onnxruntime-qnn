# Compiled-model encryption with application source mapping

`prepare_app` compiles an external EPContext model and encrypts its context through
the write callback. `run_app` acquires and decrypts that ciphertext through the
standard `SetEpContextDataReadFunc` callback, then runs inference. ORT receives
complete plaintext; the application owns source acquisition and cleanup.

## Build and run

Use C++17, ORT API v28+ headers including the experimental headers, a matching
runtime exposing the experimental registration functions, and compatible QNN EP /
QAIRT libraries. The apps check API availability at startup. This example targets
Windows ARM64 / HTP and one external ciphertext (`embed_mode=0`). An x64 host can
use `prepare_app` for compilation but cannot run HTP inference with `run_app`.

From the repository root, use the existing build entry point and targets:

```powershell
python qcom/build_and_test.py --config Release build_ort_windows_arm64
# For an already configured Windows QNN shared EP build with unit tests enabled:
cmake --build build/windows-arm64/Release --config Release --target prepare_app run_app
```

The Ninja output is `build/windows-arm64/Release`; Visual Studio adds another
`Release` directory. Run from a directory containing the matching ORT / provider
DLLs, QAIRT HTP/System libraries and target HTP stub/skeleton, following your QAIRT
deployment instructions. Python comparison commands require NumPy.

Choose a QNN-supported single-input float32 model and a nonzero `input.raw` with
its input shape. The raw I/O helpers compare the first float32 output:

```powershell
./prepare_app.exe model.onnx ctx.onnx cipher.bin 5a input.raw answer_prepare.raw
./run_app.exe ctx.onnx cipher.bin 5a input.raw answer_read.raw
./run_app.exe ctx.onnx cipher.bin 5a input.raw answer_map.raw --source-mode map
./run_app.exe ctx.onnx cipher.bin 5a input.raw answer_overlap.raw --source-mode map-overlap
python encryption_test.py compare answer_prepare.raw answer_read.raw --tol 1e-3
python encryption_test.py compare answer_prepare.raw answer_map.raw --tol 1e-3
python encryption_test.py compare answer_prepare.raw answer_overlap.raw --tol 1e-3
```

Place `--source-mode <value>` last. `read` is the default; omitting the input/answer
pair performs a zero-input loading smoke check. For x64 preparation, build
`build_ort_windows_x86_64`, append the target arch (`73` or `81`) to `prepare_app`,
and copy the wrapper, cipher, identical input and reference answer to the device.

`encryption_test.py run` and `roundtrip` also accept `--source-mode`. They append
the flag only for mapping modes, keeping default/explicit `read` compatible with
older `run_app` binaries. Use separate `--workdir` directories to keep answers.

| Mode | Source and decoding | Cleanup |
|---|---|---|
| `read` (default) | Read directly into the ORT allocation; decrypt in place | File stream closes in callback |
| `map` | Read-only ciphertext view; decode into a separate ORT allocation | Unmap before returning |
| `map-overlap` | Same mapping and decoder | Move view to worker; wait after session construction |

The app chooses the cipher path in every mode. Callback `name` is a data
identifier, not necessarily a filesystem path. Read and map share a
`std::filesystem::path`; Windows mapping uses wide-character OS APIs with its
native path. The callback logs the selected source mode. Mapping acquisition
failure or an unsupported platform reports a read fallback; worker launch failure
reports synchronous cleanup. Decoder failures return an error without retry.

## Decode, hand off source, return plaintext

Replace `Decode` in [run_app.cc](run_app.cc) and the matching `WriteCb` in
[prepare_app.cc](prepare_app.cc). XOR is an unauthenticated demonstration cipher.
Your cipher must agree on format/key/nonce/tag, finish all source reads and
validation before cleanup, and fail if authentication fails. For different
plaintext sizes or a cipher that cannot decode in place, adjust the output
allocation and read path as well.

The essential `map-overlap` callback tail, after acquisition and allocation, is:

```cpp
Decode(source, source_size, static_cast<uint8_t*>(output.get()), s.key);
// Decryption and validation are complete; source and output are independent.
try {
  s.cleanup = std::async(
      std::launch::async,
      [owner = std::move(mapped)]() mutable noexcept { owner.Reset(); });
} catch (...) {
  // Launch failure releases the source synchronously through RAII.
}
*data_size = output_size;
*buffer = output.release();
return nullptr;
```

The read-only source owner unmaps the view and logs OS cleanup errors. Output is
allocated by the callback's `OrtAllocator`: local RAII frees it on failure, while
success hands ownership to the existing EP contract. Worker capture contains only
source, with no output, allocator, session or state reference.

Keep the future in outer `ReadState`; a callback-local `std::async` future can wait
at callback exit. The state mutex serializes callbacks, and repeated callbacks
consume the previous task before reusing the future. The caller keeps state alive
through all referencing options/sessions and waits before inference:

```cpp
ReadState state;  // Declare before the referencing options and session.
state.cipher_path = cipher_path;
state.source_mode = SourceMode::MapOverlap;
Ort::SessionOptions options;
Ort::ThrowOnError(set_read(options, ReadCb, &state));
Ort::Session session(env, ctx_model_path, options);
state.WaitForCleanup();
```

State destruction also waits during load failure/unwinding. The provider guard
unregisters only after sessions, values, options and state are destroyed. For
multiple binaries, supply your own name-to-path mapping; initial cleanup wait
does not end callback lifetime for later reload/SSR.

Measure full initialization from before session construction through cleanup
wait; detailed timing belongs in validation/benchmark code. Native EP
context/weights mapping is disabled by a read callback, while application mapping
of ciphertext remains available. The existing read path already avoids a separate
full-size ciphertext allocation, and mapping still incurs page-in, plaintext
allocation and decoding. This example promises no fixed speedup.
