using System.Runtime.CompilerServices;
using System.Text.Json;
using Microsoft.Extensions.AI;

namespace SemanticCache.Extensions.AI;

/// <summary>Options for <see cref="SemanticCachingChatClient"/>.</summary>
public sealed class SemanticCacheOptions
{
    /// <summary>Minimum cosine similarity (0..1) for a cache hit. Higher means stricter. Default 0.92.</summary>
    public float SimilarityThreshold { get; set; } = 0.92f;

    /// <summary>How long an entry lives. Null means no expiry. Default 1 hour.</summary>
    public TimeSpan? TimeToLive { get; set; } = TimeSpan.FromHours(1);
}

/// <summary>
/// Returns a cached response when the last user message is semantically similar to one answered before.
/// The match is only made within the same scope: same earlier messages and same <see cref="ChatOptions"/>
/// (model, instructions, temperature, ...). Requests with tools or a server-side conversation are not cached.
/// </summary>
public sealed class SemanticCachingChatClient : DelegatingChatClient
{
    private readonly IEmbeddingGenerator<string, Embedding<float>> _embeddings;
    private readonly ISemanticCacheStore _store;
    private readonly SemanticCacheOptions _options;

    /// <summary>Creates the client.</summary>
    public SemanticCachingChatClient(
        IChatClient innerClient,
        IEmbeddingGenerator<string, Embedding<float>> embeddingGenerator,
        ISemanticCacheStore store,
        SemanticCacheOptions? options = null)
        : base(innerClient)
    {
        _embeddings = embeddingGenerator ?? throw new ArgumentNullException(nameof(embeddingGenerator));
        _store = store ?? throw new ArgumentNullException(nameof(store));
        _options = options ?? new SemanticCacheOptions();
        if (_options.SimilarityThreshold is < 0 or > 1)
            throw new ArgumentOutOfRangeException(nameof(options), "SimilarityThreshold must be between 0 and 1.");
    }

    /// <inheritdoc />
    public override async Task<ChatResponse> GetResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null, CancellationToken cancellationToken = default)
    {
        var list = messages as IList<ChatMessage> ?? messages.ToList();
        if (!TryGetLookup(list, options, out var scope, out var prompt))
            return await base.GetResponseAsync(list, options, cancellationToken).ConfigureAwait(false);

        var vector = await _embeddings.GenerateVectorAsync(prompt, cancellationToken: cancellationToken).ConfigureAwait(false);
        var cached = await _store.FindAsync(scope, vector, _options.SimilarityThreshold, cancellationToken).ConfigureAwait(false);
        if (cached is not null)
            return Deserialize(cached);

        var response = await base.GetResponseAsync(list, options, cancellationToken).ConfigureAwait(false);
        await StoreAsync(scope, vector, response, cancellationToken).ConfigureAwait(false);
        return response;
    }

    /// <inheritdoc />
    public override async IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null, [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var list = messages as IList<ChatMessage> ?? messages.ToList();
        if (!TryGetLookup(list, options, out var scope, out var prompt))
        {
            await foreach (var update in base.GetStreamingResponseAsync(list, options, cancellationToken).ConfigureAwait(false))
                yield return update;
            yield break;
        }

        var vector = await _embeddings.GenerateVectorAsync(prompt, cancellationToken: cancellationToken).ConfigureAwait(false);
        var cached = await _store.FindAsync(scope, vector, _options.SimilarityThreshold, cancellationToken).ConfigureAwait(false);
        if (cached is not null)
        {
            foreach (var update in Deserialize(cached).ToChatResponseUpdates())
                yield return update;
            yield break;
        }

        var updates = new List<ChatResponseUpdate>();
        await foreach (var update in base.GetStreamingResponseAsync(list, options, cancellationToken).ConfigureAwait(false))
        {
            updates.Add(update);
            yield return update;
        }
        await StoreAsync(scope, vector, updates.ToChatResponse(), cancellationToken).ConfigureAwait(false);
    }

    private static bool TryGetLookup(IList<ChatMessage> messages, ChatOptions? options, out string scope, out string prompt)
    {
        scope = prompt = "";
        // Tool calls and server-side conversations depend on state outside the prompt, so a cached answer could be wrong.
        if (messages.Count == 0 || options?.Tools is { Count: > 0 } || options?.ConversationId is not null)
            return false;

        var last = messages[^1];
        if (last.Role != ChatRole.User || string.IsNullOrWhiteSpace(last.Text) || last.Contents.Any(c => c is not TextContent))
            return false;

        prompt = last.Text;
        // Everything except the last message must match exactly: system prompt, history and options.
        var context = messages.Take(messages.Count - 1).ToList();
        scope = AIJsonUtilities.HashDataToString(["semantic-cache-v1", context, options], AIJsonUtilities.DefaultOptions);
        return true;
    }

    private Task StoreAsync(string scope, ReadOnlyMemory<float> vector, ChatResponse response, CancellationToken cancellationToken)
    {
        // Don't cache tool calls (they need the tool results) or truncated/filtered answers.
        if (response.Messages.SelectMany(m => m.Contents).Any(c => c is FunctionCallContent)
            || response.FinishReason == ChatFinishReason.Length
            || response.FinishReason == ChatFinishReason.ContentFilter)
            return Task.CompletedTask;

        var json = JsonSerializer.Serialize(response, AIJsonUtilities.DefaultOptions.GetTypeInfo(typeof(ChatResponse)));
        return _store.SetAsync(scope, vector, json, _options.TimeToLive, cancellationToken);
    }

    private static ChatResponse Deserialize(string json) =>
        (ChatResponse)JsonSerializer.Deserialize(json, AIJsonUtilities.DefaultOptions.GetTypeInfo(typeof(ChatResponse)))!;
}
