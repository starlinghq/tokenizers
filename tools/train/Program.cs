using System.Text;
using System.Text.Json;
using Starlings.Generation;
using Starlings.Tokenizers;

var tokenizer = Tokenizer.FromFile(args[0]);
int count = 0;
foreach (string line in File.ReadLines(args[1]))
{
    using var document = JsonDocument.Parse(line);
    var row = document.RootElement;
    string text = row.GetProperty("text").GetString()!;
    var actual = row.TryGetProperty("pair", out var pair)
        ? tokenizer.Encode(text, pair.GetString()!)
        : tokenizer.Encode(text);
    var expected = row.GetProperty("encoding");
    void Check(bool ok, string field)
    {
        if (!ok)
        {
            Console.Error.WriteLine($"{args[1]} case {row.GetProperty("id")} differs in {field}");
            Environment.Exit(1);
        }
    }

    Check(actual.Ids.SequenceEqual(expected.GetProperty("ids").EnumerateArray().Select(n => n.GetInt32())), "ids");
    IEnumerable<TokenOffset> Offsets(string unit) =>
        expected.GetProperty("offsets").GetProperty(unit).EnumerateArray()
            .Select(x => new TokenOffset(x[0].GetInt32(), x[1].GetInt32()));
    Check(actual.Offsets.SequenceEqual(Offsets("utf16-code-units")), "UTF-16 offsets");
    Check(actual.ScalarOffsets.SequenceEqual(Offsets("unicode-scalars")), "scalar offsets");
    foreach (bool skip in new[] { false, true })
    {
        string mode = skip ? "skip_special_tokens" : "keep_special_tokens";
        string decoded = row.GetProperty("decode").GetProperty(mode).GetString()!;
        Check(tokenizer.Decode(actual.Ids.AsSpan(), skip) == decoded, mode);
        if (args[2] == "chat")
        {
            var stream = new IncrementalDetokenizer(tokenizer, skip);
            var output = new StringBuilder();
            foreach (int id in actual.Ids)
                output.Append(stream.Push(id));
            Check(output.Append(stream.Flush()).ToString() == decoded, $"incremental {mode}");
        }
    }
    count++;
}
if (count != int.Parse(args[3]))
    throw new InvalidDataException($"Expected {args[3]} rows, got {count}");
Console.WriteLine($"{args[2]} {count} exact");
