# Starling 0.6.0 tokenizer verification

[Consumer check #42](https://github.com/starlinghq/tokenizers/issues/42) covers the tokenizer dependency of the [Starling candidate](https://github.com/starlinghq/starling/blob/429cd287ee801d0243fd42ec80e64d72667fda94/docs/releases/ai-0.6.0.md). This is a package integration check. It does not qualify model inference, promote a profile or test every package in the train.

## Reproduce on Linux x64

Use the Starling checkout at `429cd287ee801d0243fd42ec80e64d72667fda94` and Tokenizers with this check. Install clang, zlib development headers, Python 3, curl and both exact .NET SDK versions. Starling requires 10.0.100 for packing. Tokenizers and the temporary consumer require 10.0.115. Set `starling` to the absolute Starling checkout path. Run from the Tokenizers root.

```bash
feed=$(mktemp -d)
(
    cd "$starling"
    project=ai-dotnet/src/Starlings.Generation.Abstractions
    dotnet restore "$project" --locked-mode &&
        CI=true dotnet pack "$project" -c Release --no-restore -o "$feed"
) && tools/train/check.sh "$feed/Starlings.Generation.Abstractions.0.6.0.nupkg" "$starling"
```

The script copies the Tokenizers `global.json` into the temporary project, records `dotnet --version` in `sdk.log` and stops before restore if the selected SDK differs from the pin. With both 10.0.115 and 10.0.116 installed, check that `sdk.log` reports `Consumer SDK 10.0.115`.

The script retains a temporary consumer directory with its candidate-specific lock, restored packages, native executable and comparison logs. It creates the lock outside both repositories, forces a locked restore and checks the candidate bytes and published package digest. It verifies assets with the existing fetch script and checks both protected release fixture digests before reading them.

## Package evidence

Linux x64, Debian 13, clang 19.1.7. SDK 10.0.100 packed Starling and SDK 10.0.115 built the consumer. The source fixtures and fetch script were from Tokenizers `f156d0e4b3498abf9764165b1cc5657e4b638e26`.

- [Starlings.Tokenizers 0.3.6](https://www.nuget.org/packages/Starlings.Tokenizers/0.3.6) from tag `v0.3.6`, commit `9074f383d236be5cbd09560ed74382ef451df0d4`. The net10.0 dependency group is empty. The signed package SHA-256 is `37460b4036d15cfdf344c8ed59dbf26bcefc938d00e8e547c6ae427273276c96`.
- The locally packed Starlings.Generation.Abstractions 0.6.0 nuspec specifies Starlings.Tokenizers `[0.3.6]` and Microsoft.Extensions.AI.Abstractions `10.10.1`. The candidate package SHA-256 for this run was `546d95f27b56659fcdc9fa552c834a33dc38f2e65490856c02c726a017d5585f`. Repacking from another branch can change repository metadata.
- All 16 direct source project references in Starling's ai-dotnet/src had the same exact tokenizer lock entry and content hash as the consumer. Only Generation.Abstractions was packed here.

## Exact comparisons

Both the managed and Native AOT consumers checked every row's default encoding, including pairs, against the same reference. They compared token IDs, UTF-16 and scalar offsets, and decoded text with special tokens kept and skipped. Chat cases also passed both modes through Starling's IncrementalDetokenizer, including Flush. The check covers the tokenizer rows, excluding separate batch and truncation variants.

| Fixture | Managed | Native AOT |
| --- | ---: | ---: |
| Starling multilingual-e5-small release | 232/232 | 232/232 |
| Starling Qwen3.5-0.8B release | 232/232 | 232/232 |
| Tokenizers xlmr-unigram-e5 development | 49/49 | 49/49 |
| Tokenizers qwen35-bpe-chat proposed development | 137/137 | 137/137 |

The managed and native summaries were identical. Using the Qwen asset with the unmodified E5 development file returned a nonzero exit with `case empty differs in ids`. No protected files or tolerances changed. The published package also passed `dotnet nuget verify --all`.

## Test tooling review

[Hosted CI for #39](https://github.com/starlinghq/tokenizers/actions/runs/48059478370) at `0335d18a8882e7247e0898d7b633c4f2466bd0d4` passed 6,008 tests on each of Linux and Windows with zero failures and skips. It updates xunit.v3 to 4.0.4. The separate Native AOT project uses xunit.v3.aot 4.0.2 and is outside the hosted solution run.

On the same PR head, with CI locked restore and all 16 verified assets required, the Release solution passed 6,008/6,008 and the published Linux x64 Native AOT test binary passed 6,004/6,004. Both had zero skips. The AOT project excludes the reflection-based IndependenceTests and PinnedAssetsTests. The independence shell check passed separately.

```bash
export CI=true STARLING_REQUIRE_ASSETS=1
tools/fetch-assets.sh
dotnet test --solution Tokenizers.slnx -c Release
p=tests/Starlings.Tokenizers.AotTests
dotnet publish "$p" -c Release -o "$p/bin/aot"
"$p/bin/aot/Starlings.Tokenizers.AotTests"
```
