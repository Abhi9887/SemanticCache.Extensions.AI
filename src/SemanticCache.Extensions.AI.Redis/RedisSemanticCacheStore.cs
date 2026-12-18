using System.Collections.Concurrent;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using NRedisStack;
using NRedisStack.RedisStackCommands;
using NRedisStack.Search;
using NRedisStack.Search.Literals.Enums;
using StackExchange.Redis;

namespace SemanticCache.Extensions.AI.Redis;

/// <summary>
/// <see cref="ISemanticCacheStore"/> backed by Redis vector search (KNN, cosine). Shared across servers and survives restarts.
/// Needs Redis 8+ or Redis Stack (the query engine). Each entry is a hash; expiry uses Redis key TTL.
/// </summary>
public sealed class RedisSemanticCacheStore : ISemanticCacheStore
{
    private readonly IConnectionMultiplexer _redis;
    private readonly string _prefix;
    // One index per embedding size, so switching embedding models never mixes vectors.
    private readonly ConcurrentDictionary<int, Lazy<Task>> _indexes = new();

    /// <param name="redis">Connection to Redis 8+ or Redis Stack.</param>
    /// <param name="keyPrefix">Prefix for keys and index names. Use different prefixes for different apps on one Redis.</param>
    public RedisSemanticCacheStore(IConnectionMultiplexer redis, string keyPrefix = "semcache:")
    {
        _redis = redis ?? throw new ArgumentNullException(nameof(redis));
        ArgumentException.ThrowIfNullOrWhiteSpace(keyPrefix);
        _prefix = keyPrefix;
    }

    /// <inheritdoc />
    public async Task<string?> FindAsync(string scope, ReadOnlyMemory<float> embedding, float minSimilarity, CancellationToken cancellationToken = default)
    {
        var query = new Query($"(@scope:{{{EscapeTag(scope)}}})=>[KNN 1 @embedding $vec AS distance]")
            .AddParam("vec", ToBytes(embedding))
            .SetSortBy("distance")
            .ReturnFields("value", "distance")
            .Dialect(2);

        SearchResult result;
        try
        {
            result = await _redis.GetDatabase().FT().SearchAsync(IndexName(embedding.Length), query).ConfigureAwait(false);
        }
        catch (RedisServerException ex) when (IsMissingIndex(ex))
        {
            return null; // Nothing stored yet for this embedding size.
        }

        var doc = result.Documents.FirstOrDefault();
        if (doc is null) return null;
        // Redis cosine distance is 1 - similarity.
        var similarity = 1 - double.Parse(doc["distance"].ToString(), CultureInfo.InvariantCulture);
        return similarity >= minSimilarity ? doc["value"].ToString() : null;
    }

    /// <inheritdoc />
    public async Task SetAsync(string scope, ReadOnlyMemory<float> embedding, string value, TimeSpan? timeToLive, CancellationToken cancellationToken = default)
    {
        await EnsureIndexAsync(embedding.Length).ConfigureAwait(false);

        var key = $"{KeyPrefix(embedding.Length)}{Guid.NewGuid():N}";
        var db = _redis.GetDatabase();
        var tx = db.CreateTransaction();
        _ = tx.HashSetAsync(key,
        [
            new("scope", scope),
            new("embedding", ToBytes(embedding)),
            new("value", value),
        ]);
        if (timeToLive is { } ttl) _ = tx.KeyExpireAsync(key, ttl);
        await tx.ExecuteAsync().ConfigureAwait(false);
    }

    private async Task EnsureIndexAsync(int dimensions)
    {
        var lazy = _indexes.GetOrAdd(dimensions, d => new Lazy<Task>(() => CreateIndexAsync(d)));
        try
        {
            await lazy.Value.ConfigureAwait(false);
        }
        catch
        {
            // Don't remember a failed attempt (e.g. Redis was down); retry next time.
            _indexes.TryRemove(new KeyValuePair<int, Lazy<Task>>(dimensions, lazy));
            throw;
        }
    }

    private async Task CreateIndexAsync(int dimensions)
    {
        var schema = new Schema()
            .AddTagField("scope")
            .AddVectorField("embedding", Schema.VectorField.VectorAlgo.HNSW, new Dictionary<string, object>
            {
                ["TYPE"] = "FLOAT32",
                ["DIM"] = dimensions,
                ["DISTANCE_METRIC"] = "COSINE",
            });
        try
        {
            await _redis.GetDatabase().FT().CreateAsync(
                IndexName(dimensions),
                new FTCreateParams().On(IndexDataType.HASH).Prefix(KeyPrefix(dimensions)),
                schema).ConfigureAwait(false);
        }
        catch (RedisServerException ex) when (ex.Message.Contains("already exists", StringComparison.OrdinalIgnoreCase))
        {
            // Another process created it first.
        }
    }

    private string IndexName(int dimensions) => $"{_prefix}idx:{dimensions}";
    private string KeyPrefix(int dimensions) => $"{_prefix}{dimensions}:";

    private static bool IsMissingIndex(RedisServerException ex) =>
        ex.Message.Contains("no such index", StringComparison.OrdinalIgnoreCase)
        || ex.Message.Contains("not found", StringComparison.OrdinalIgnoreCase);

    private static byte[] ToBytes(ReadOnlyMemory<float> embedding) => MemoryMarshal.AsBytes(embedding.Span).ToArray();

    // Scope is caller-provided; escape everything but letters and digits so it can't break the query.
    private static string EscapeTag(string value)
    {
        var sb = new StringBuilder(value.Length * 2);
        foreach (var c in value)
        {
            if (!char.IsAsciiLetterOrDigit(c)) sb.Append('\\');
            sb.Append(c);
        }
        return sb.ToString();
    }
}
