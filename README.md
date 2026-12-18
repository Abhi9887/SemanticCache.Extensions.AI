# SemanticCache.Extensions.AI

Semantic response cache for [Microsoft.Extensions.AI](https://learn.microsoft.com/dotnet/ai/microsoft-extensions-ai) `IChatClient`.

If a new question means nearly the same as one already answered (cosine similarity of embeddings), the cached answer is returned and the model is not called. This saves cost and latency. Works with any provider (OpenAI, Azure OpenAI, Ollama, ...).

## Install

```
dotnet add package SemanticCache.Extensions.AI
```

## Use

```csharp
using Microsoft.Extensions.AI;

IChatClient client = new ChatClientBuilder(innerChatClient)
    .UseSemanticCache(embeddingGenerator, configure: o =>
    {
        o.SimilarityThreshold = 0.92f;          // 0..1, higher = stricter
        o.TimeToLive = TimeSpan.FromHours(1);    // null = never expire
    })
    .Build();

await client.GetResponseAsync("What is the refund policy?");   // calls the model
await client.GetResponseAsync("Tell me the refund policy");     // served from cache
```

Runnable demo (no API key needed, fake model and embeddings): `dotnet run --project samples/SemanticCacheDemo`

With dependency injection, register an `IEmbeddingGenerator<string, Embedding<float>>` (and optionally an `ISemanticCacheStore`), then call `.UseSemanticCache()` with no arguments.

## What is matched

- Only the **last user message** is compared by similarity.
- Everything else must match **exactly**: system prompt, earlier messages and `ChatOptions` (model, temperature, instructions, ...). So "refund policy" for an India support bot never returns the US bot's answer.

## What is not cached

- Requests with tools, or with a server-side `ConversationId`.
- Last message that is not plain user text (images, files).
- Responses that contain tool calls, or that ended with `Length` or `ContentFilter`.

## Storage

`InMemorySemanticCacheStore` (default) is per process: lost on restart, not shared between servers. It scans entries linearly, so keep scopes to a few thousand entries (`maxEntriesPerScope`, default 1000, oldest evicted first).

### Redis

`dotnet add package SemanticCache.Extensions.AI.Redis`

Shared across servers and survives restarts. Uses Redis vector search (KNN, cosine), so it needs **Redis 8+ or Redis Stack** (plain Redis 7 without the query engine will fail).

```csharp
using SemanticCache.Extensions.AI.Redis;
using StackExchange.Redis;

var redis = await ConnectionMultiplexer.ConnectAsync("localhost:6379");
var store = new RedisSemanticCacheStore(redis, keyPrefix: "myapp:semcache:");

IChatClient client = new ChatClientBuilder(innerChatClient)
    .UseSemanticCache(embeddingGenerator, store)
    .Build();
```

- One index per embedding size (`{prefix}idx:{dimensions}`), created on first write. Changing embedding model never mixes old and new vectors.
- Expiry uses Redis key TTL. There is no entry limit per scope: set `TimeToLive` and a Redis `maxmemory` policy.

For other storage, implement `ISemanticCacheStore` (two methods).

## Choosing the threshold

Too low a threshold returns wrong answers for different questions. Test it with your embedding model and real questions; 0.90–0.95 is a common starting range.
