using Microsoft.Extensions.DependencyInjection;
using SemanticCache.Extensions.AI;

namespace Microsoft.Extensions.AI;

/// <summary>Adds <see cref="SemanticCachingChatClient"/> to a chat pipeline.</summary>
public static class SemanticCacheChatClientBuilderExtensions
{
    /// <summary>
    /// Adds a semantic cache. Unset arguments come from DI: the embedding generator is required there,
    /// the store falls back to a new <see cref="InMemorySemanticCacheStore"/>.
    /// </summary>
    public static ChatClientBuilder UseSemanticCache(
        this ChatClientBuilder builder,
        IEmbeddingGenerator<string, Embedding<float>>? embeddingGenerator = null,
        ISemanticCacheStore? store = null,
        Action<SemanticCacheOptions>? configure = null)
    {
        ArgumentNullException.ThrowIfNull(builder);
        return builder.Use((inner, services) =>
        {
            var options = new SemanticCacheOptions();
            configure?.Invoke(options);
            return new SemanticCachingChatClient(
                inner,
                embeddingGenerator ?? services.GetRequiredService<IEmbeddingGenerator<string, Embedding<float>>>(),
                store ?? services.GetService<ISemanticCacheStore>() ?? new InMemorySemanticCacheStore(),
                options);
        });
    }
}
