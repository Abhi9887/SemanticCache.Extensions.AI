using System.Collections.Concurrent;
using System.Numerics.Tensors;

namespace SemanticCache.Extensions.AI;

/// <summary>Process-local <see cref="ISemanticCacheStore"/>. Entries are lost on restart and not shared between instances.</summary>
public sealed class InMemorySemanticCacheStore : ISemanticCacheStore
{
    private readonly ConcurrentDictionary<string, List<Entry>> _scopes = new();
    private readonly int _maxEntriesPerScope;
    private readonly TimeProvider _time;

    /// <param name="maxEntriesPerScope">When full, the oldest entry in the scope is evicted.</param>
    /// <param name="timeProvider">Clock used for expiry. Defaults to <see cref="TimeProvider.System"/>.</param>
    public InMemorySemanticCacheStore(int maxEntriesPerScope = 1000, TimeProvider? timeProvider = null)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(maxEntriesPerScope, 1);
        _maxEntriesPerScope = maxEntriesPerScope;
        _time = timeProvider ?? TimeProvider.System;
    }

    /// <inheritdoc />
    public Task<string?> FindAsync(string scope, ReadOnlyMemory<float> embedding, float minSimilarity, CancellationToken cancellationToken = default)
    {
        if (!_scopes.TryGetValue(scope, out var entries))
            return Task.FromResult<string?>(null);

        var now = _time.GetUtcNow();
        string? best = null;
        var bestScore = minSimilarity;
        lock (entries)
        {
            entries.RemoveAll(e => e.ExpiresAt <= now);
            // shortcut: linear scan, fine for a few thousand entries per scope; use a vector index (Redis, etc.) beyond that.
            foreach (var e in entries)
            {
                if (e.Embedding.Length != embedding.Length) continue;
                var score = TensorPrimitives.CosineSimilarity(e.Embedding.Span, embedding.Span);
                if (score >= bestScore)
                {
                    bestScore = score;
                    best = e.Value;
                }
            }
        }
        return Task.FromResult(best);
    }

    /// <inheritdoc />
    public Task SetAsync(string scope, ReadOnlyMemory<float> embedding, string value, TimeSpan? timeToLive, CancellationToken cancellationToken = default)
    {
        var now = _time.GetUtcNow();
        var entries = _scopes.GetOrAdd(scope, _ => new List<Entry>());
        lock (entries)
        {
            entries.RemoveAll(e => e.ExpiresAt <= now);
            if (entries.Count >= _maxEntriesPerScope) entries.RemoveAt(0);
            // Copy: the caller may reuse the embedding buffer.
            entries.Add(new Entry(embedding.ToArray(), value, timeToLive is { } ttl ? now + ttl : DateTimeOffset.MaxValue));
        }
        return Task.CompletedTask;
    }

    private sealed record Entry(ReadOnlyMemory<float> Embedding, string Value, DateTimeOffset ExpiresAt);
}
