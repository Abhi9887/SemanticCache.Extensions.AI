namespace SemanticCache.Extensions.AI;

/// <summary>Storage for cached responses, looked up by embedding similarity.</summary>
public interface ISemanticCacheStore
{
    /// <summary>
    /// Returns the value of the most similar entry in <paramref name="scope"/> whose cosine similarity
    /// to <paramref name="embedding"/> is at least <paramref name="minSimilarity"/>, or null.
    /// </summary>
    Task<string?> FindAsync(string scope, ReadOnlyMemory<float> embedding, float minSimilarity, CancellationToken cancellationToken = default);

    /// <summary>Stores <paramref name="value"/> under <paramref name="embedding"/> in <paramref name="scope"/>.</summary>
    Task SetAsync(string scope, ReadOnlyMemory<float> embedding, string value, TimeSpan? timeToLive, CancellationToken cancellationToken = default);
}
