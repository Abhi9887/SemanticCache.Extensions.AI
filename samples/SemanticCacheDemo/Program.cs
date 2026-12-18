using System.Diagnostics;
using Microsoft.Extensions.AI;

var llm = new SlowFakeLlm();

// The package in action: wrap any IChatClient with .UseSemanticCache(...)
IChatClient client = new ChatClientBuilder(llm)
    .UseSemanticCache(new WordEmbeddings(), configure: o => o.SimilarityThreshold = 0.75f)
    .Build();

string[] questions =
[
    "What is your refund policy?",   // first time: model is called
    "what is the refund policy",     // different words, same meaning: cache
    "How do I reset my password?",   // different topic: model is called
    "What is your refund policy?",   // exact repeat: cache
];

foreach (var q in questions)
{
    var before = llm.Calls;
    var sw = Stopwatch.StartNew();
    var answer = await client.GetResponseAsync(q);
    var status = llm.Calls > before ? "MISS (model called)" : "HIT  (from cache)  ";
    Console.WriteLine($"{status} {sw.ElapsedMilliseconds,5} ms | {q,-30} -> {answer.Text}");
}
Console.WriteLine($"\nModel was called {llm.Calls} times for {questions.Length} questions.");

// Fake LLM: 2 seconds per answer, like a real API call.
sealed class SlowFakeLlm : IChatClient
{
    public int Calls;

    public async Task<ChatResponse> GetResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null, CancellationToken cancellationToken = default)
    {
        Calls++;
        await Task.Delay(2000, cancellationToken);
        var q = messages.Last().Text;
        var text = q.Contains("refund", StringComparison.OrdinalIgnoreCase) ? "Refund within 30 days." : "Click 'Forgot password' on login.";
        return new ChatResponse(new ChatMessage(ChatRole.Assistant, text));
    }

    public IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null, CancellationToken cancellationToken = default) =>
        throw new NotSupportedException();
    public object? GetService(Type serviceType, object? serviceKey = null) => null;
    public void Dispose() { }
}

// Toy embedding: counts words. Real apps use OpenAI / Azure / Ollama embeddings instead.
sealed class WordEmbeddings : IEmbeddingGenerator<string, Embedding<float>>
{
    public Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(IEnumerable<string> values, EmbeddingGenerationOptions? options = null, CancellationToken cancellationToken = default) =>
        Task.FromResult(new GeneratedEmbeddings<Embedding<float>>(values.Select(Embed)));

    private static Embedding<float> Embed(string text)
    {
        var v = new float[256];
        foreach (var w in text.ToLowerInvariant().Split([' ', '?', '.', ','], StringSplitOptions.RemoveEmptyEntries))
            v[(int)((uint)w.GetHashCode() % 256)]++;
        return new Embedding<float>(v);
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;
    public void Dispose() { }
}
