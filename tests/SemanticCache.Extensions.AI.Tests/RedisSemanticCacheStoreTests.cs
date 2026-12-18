using SemanticCache.Extensions.AI.Redis;
using StackExchange.Redis;

namespace SemanticCache.Extensions.AI.Tests;

/// <summary>Runs only when REDIS_CONNECTION is set, e.g. "localhost:6379" (Redis 8+ or Redis Stack).</summary>
public sealed class RedisFactAttribute : FactAttribute
{
    public RedisFactAttribute()
    {
        if (string.IsNullOrEmpty(Environment.GetEnvironmentVariable("REDIS_CONNECTION")))
            Skip = "Set REDIS_CONNECTION to run Redis tests.";
    }
}

public class RedisSemanticCacheStoreTests
{
    private static RedisSemanticCacheStore Create() =>
        // Unique prefix per test so runs don't see each other's data.
        new(ConnectionMultiplexer.Connect(Environment.GetEnvironmentVariable("REDIS_CONNECTION")!), $"test:{Guid.NewGuid():N}:");

    [RedisFact]
    public async Task Missing_index_returns_null()
    {
        Assert.Null(await Create().FindAsync("s", new[] { 1f, 0f, 0f }, 0.9f));
    }

    [RedisFact]
    public async Task Finds_similar_and_rejects_dissimilar()
    {
        var store = Create();
        await store.SetAsync("s", new[] { 1f, 0f, 0f }, "refund", TimeSpan.FromMinutes(1));
        await store.SetAsync("s", new[] { 0f, 1f, 0f }, "password", TimeSpan.FromMinutes(1));

        Assert.Equal("refund", await store.FindAsync("s", new[] { 0.99f, 0.1f, 0f }, 0.9f));
        Assert.Null(await store.FindAsync("s", new[] { 0f, 0f, 1f }, 0.9f));
    }

    [RedisFact]
    public async Task Scopes_are_isolated_including_special_characters()
    {
        var store = Create();
        await store.SetAsync("a-b:c", new[] { 1f, 0f }, "a", null);

        Assert.Equal("a", await store.FindAsync("a-b:c", new[] { 1f, 0f }, 0.9f));
        Assert.Null(await store.FindAsync("a-b", new[] { 1f, 0f }, 0.9f));
    }

    [RedisFact]
    public async Task Entries_expire()
    {
        var store = Create();
        await store.SetAsync("s", new[] { 1f, 0f }, "v", TimeSpan.FromMilliseconds(300));
        await Task.Delay(1000);

        Assert.Null(await store.FindAsync("s", new[] { 1f, 0f }, 0.9f));
    }
}
