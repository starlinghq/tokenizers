#!/usr/bin/env bash
# Linux x64. Pass a packed Starlings.Generation.Abstractions 0.6.0 candidate.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
candidate=$(realpath "${1:?pass the candidate nupkg}")
protected=$(realpath "${2:?pass the Starling checkout}/model-pipeline/protected")
e5_release="$protected/multilingual-e5-small/release/onnx-fp32-release/tokenizer.jsonl"
chat_release="$protected/qwen3.5-0.8b/release/tokenizer-release/tokenizer.jsonl"
echo "0469daa84f5225c4b11b63f78ba85ba0b5f7d2f3b48f96c124fafe24a868af1b  $e5_release" | sha256sum -c -
echo "2dd97c3887638e3f1b1197f73a45d4a0d196b0fc4bde82b146f86b113646b0ff  $chat_release" | sha256sum -c -
export STARLING_MODELS=$(realpath -m "${STARLING_MODELS:-$root/.models}")
"$root/tools/fetch-assets.sh"
work=$(mktemp -d)
echo "Evidence in $work"
cd "$work"
# The temporary project is outside the checkout, so SDK discovery starts here.
cp "$root/global.json" .
expected_sdk=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["sdk"]["version"])' "$root/global.json")
actual_sdk=$(dotnet --version)
echo "Consumer SDK $actual_sdk" | tee sdk.log
if [[ "$actual_sdk" != "$expected_sdk" ]]; then
    echo "Expected SDK $expected_sdk from $root/global.json, got $actual_sdk" >&2
    exit 1
fi
mkdir feed
cp "$candidate" feed/Starlings.Generation.Abstractions.0.6.0.nupkg
cp "$root/tools/train/Consumer.csproj.in" Consumer.csproj
cp "$root/tools/train/Program.cs" .
export NUGET_PACKAGES="$work/packages"
sources=(-s "$work/feed" -s https://api.nuget.org/v3/index.json)
dotnet restore --use-lock-file "${sources[@]}"
dotnet restore --locked-mode --force "${sources[@]}"
cmp "$candidate" packages/starlings.generation.abstractions/0.6.0/*.nupkg
echo "37460b4036d15cfdf344c8ed59dbf26bcefc938d00e8e547c6ae427273276c96  packages/starlings.tokenizers/0.3.6/starlings.tokenizers.0.3.6.nupkg" | sha256sum -c -
python3 - <<'PY'
import json
from pathlib import Path
from xml.etree import ElementTree

for path in Path("packages").glob("starlings.*/*/*.nuspec"):
    metadata = ElementTree.parse(path).find("{*}metadata")
    print(metadata.findtext("{*}id"), metadata.findtext("{*}version"), metadata.find("{*}repository").get("commit"))
packages = json.loads(Path("packages.lock.json").read_text())["dependencies"]["net10.0"]
candidate = packages["Starlings.Generation.Abstractions"]
if (candidate["resolved"] != "0.6.0" or candidate["dependencies"]["Starlings.Tokenizers"] != "[0.3.6]"
        or packages["Starlings.Tokenizers"]["resolved"] != "0.3.6"):
    raise SystemExit("unexpected train dependency")
PY
dotnet publish -c Release --no-restore -o pub
e5="$STARLING_MODELS/intfloat/multilingual-e5-small/614241f622f53c4eeff9890bdc4f31cfecc418b3/tokenizer.json"
chat="$STARLING_MODELS/Qwen/Qwen3.5-0.8B/2fc06364715b967f1860aea9cf38778875588b17/transformers-5.18.0/tokenizer.json"
fixtures="$root/conformance"
run_cases() {
    "$@" "$e5" "$e5_release" e5 232
    "$@" "$chat" "$chat_release" chat 232
    "$@" "$e5" "$fixtures/xlmr-unigram-e5/tokenizer.jsonl" e5 49
    "$@" "$chat" "$fixtures/qwen35-bpe-chat/tokenizer.jsonl" chat 137
}
managed=(dotnet bin/Release/net10.0/linux-x64/Consumer.dll)
run_cases "${managed[@]}" | tee managed.log
run_cases pub/Consumer | tee native.log
diff -u managed.log native.log
# Mismatched profile, deliberately using an unmodified fixture.
if "${managed[@]}" "$chat" "$fixtures/xlmr-unigram-e5/tokenizer.jsonl" e5 49 >negative.log 2>&1; then
    echo 'Unexpected success on incompatible fixture' >&2
    exit 1
fi
grep -F 'case empty differs in ids' negative.log
