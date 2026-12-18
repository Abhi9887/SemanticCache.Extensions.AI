using Microsoft.Extensions.AI;

namespace SemanticCache.Extensions.AI.Tests;

public class SemanticCacheTests
{
    // Hand-made vectors: the two refund questions are ~0.995 similar, password is orthogonal.
    private static readonly Dictionary<string, float[]> Vectors = new()
    {
        ["What is the refund policy?"] = [1f, 0f, 0f],
        ["Tell me the refund policy"] = [0.99f, 0.1f, 0f],
        ["How do I reset my password?"] = [0f, 1f, 0f],
    };

    private static (IChatClient client, CountingChatClient inner) Create(ISemanticCacheStore? store = null)
    {
        var inner = new CountingChatClient();
        var client = new ChatClientBuilder(inner)
            .UseSemanticCache(new FakeEmbeddings(), store ?? new InMemorySemanticCacheStore())
            .Build();
        return (client, inner);
    }

    [Fact]
    public async Task Similar_prompt_returns_cached_answer()
    {
        var (client, inner) = Create();
        var first = await client.GetResponseAsync("What is the refund policy?");
        var second = await client.GetResponseAsync("Tell me the refund policy");

        Assert.Equal(1, inner.Calls);
        Assert.Equal(first.Text, second.Text);
    }

    [Fact]
    public async Task Different_prompt_calls_model()
    {
        var (client, inner) = Create();
        await client.GetResponseAsync("What is the refund policy?");
        var second = await client.GetResponseAsync("How do I reset my password?");

        Assert.Equal(2, inner.Calls);
        Assert.Equal("answer 2", second.Text);
    }

    [Fact]
    public async Task Different_system_prompt_or_model_does_not_share_cache()
    {
        var (client, inner) = Create();
        await client.GetResponseAsync([new(ChatRole.System, "You are support for India"), new(ChatRole.User, "What is the refund policy?")]);
        await client.GetResponseAsync([new(ChatRole.System, "You are support for US"), new(ChatRole.User, "What is the refund policy?")]);
        await client.GetResponseAsync("What is the refund policy?", new ChatOptions { ModelId = "a" });
        await client.GetResponseAsync("What is the refund policy?", new ChatOptions { ModelId = "b" });

        Assert.Equal(4, inner.Calls);
    }

    [Fact]
    public async Task Requests_with_tools_are_not_cached()
    {
        var (client, inner) = Create();
        var options = new ChatOptions { Tools = [AIFunctionFactory.Create(() => "x", "tool")] };
        await client.GetResponseAsync("What is the refund policy?", options);
        await client.GetResponseAsync("What is the refund policy?", options);

        Assert.Equal(2, inner.Calls);
    }

    [Fact]
    public async Task Streaming_miss_is_cached_and_replayed()
    {
        var (client, inner) = Create();
        var first = await client.GetStreamingResponseAsync("What is the refund policy?").ToChatResponseAsync();
        var second = await client.GetStreamingResponseAsync("Tell me the refund policy").ToChatResponseAsync();
        var third = await client.GetResponseAsync("Tell me the refund policy");

        Assert.Equal(1, inner.Calls);
        Assert.Equal("answer 1", first.Text);
        Assert.Equal("answer 1", second.Text);
        Assert.Equal("answer 1", third.Text);
    }

    [Fact]
    public async Task Entries_expire_after_ttl()
    {
        var time = new ManualTime();
        var store = new InMemorySemanticCacheStore(timeProvider: time);
        await store.SetAsync("s", new[] { 1f, 0f }, "v", TimeSpan.FromMinutes(5));

        Assert.Equal("v", await store.FindAsync("s", new[] { 1f, 0f }, 0.9f));
        time.Now += TimeSpan.FromMinutes(6);
        Assert.Null(await store.FindAsync("s", new[] { 1f, 0f }, 0.9f));
    }

    [Fact]
    public async Task Oldest_entry_is_evicted_when_scope_is_full()
    {
        var store = new InMemorySemanticCacheStore(maxEntriesPerScope: 1);
        await store.SetAsync("s", new[] { 1f, 0f }, "old", null);
        await store.SetAsync("s", new[] { 0f, 1f }, "new", null);

        Assert.Null(await store.FindAsync("s", new[] { 1f, 0f }, 0.9f));
        Assert.Equal("new", await store.FindAsync("s", new[] { 0f, 1f }, 0.9f));
    }

    private sealed class ManualTime : TimeProvider
    {
        public DateTimeOffset Now { get; set; } = DateTimeOffset.UnixEpoch;
        public override DateTimeOffset GetUtcNow() => Now;
    }

    private sealed class FakeEmbeddings : IEmbeddingGenerator<string, Embedding<float>>
    {
        public Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(IEnumerable<string> values, EmbeddingGenerationOptions? options = null, CancellationToken cancellationToken = default) =>
            Task.FromResult(new GeneratedEmbeddings<Embedding<float>>(values.Select(v => new Embedding<float>(Vectors[v]))));

        public object? GetService(Type serviceType, object? serviceKey = null) => null;
        public void Dispose() { }
    }

    private sealed class CountingChatClient : IChatClient
    {
        public int Calls;

        public Task<ChatResponse> GetResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null, CancellationToken cancellationToken = default) =>
            Task.FromResult(new ChatResponse(new ChatMessage(ChatRole.Assistant, $"answer {Interlocked.Increment(ref Calls)}")));

        public async IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null, [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            var n = Interlocked.Increment(ref Calls);
            yield return new ChatResponseUpdate(ChatRole.Assistant, "answer ");
            await Task.Yield();
            yield return new ChatResponseUpdate(ChatRole.Assistant, n.ToString());
        }

        public object? GetService(Type serviceType, object? serviceKey = null) => null;
        public void Dispose() { }
    }
}
