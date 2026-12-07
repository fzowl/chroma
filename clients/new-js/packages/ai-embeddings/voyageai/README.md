# Voyage AI by MongoDB Embedding Function for Chroma

This package provides a Voyage AI by MongoDB embedding provider for Chroma.

## Installation

```bash
npm install @chroma-core/voyageai
```

## Usage

```typescript
import { ChromaClient } from 'chromadb';
import { VoyageAIEmbeddingFunction } from '@chroma-core/voyageai';

// Initialize the embedder
const embedder = new VoyageAIEmbeddingFunction({
  apiKey: 'your-api-key', // Or set VOYAGE_API_KEY env var
  modelName: 'voyage-4',
});

// Create a new ChromaClient
const client = new ChromaClient({
  path: 'http://localhost:8000',
});

// Create a collection with the embedder
const collection = await client.createCollection({
  name: 'my-collection',
  embeddingFunction: embedder,
});

// Add documents
await collection.add({
  ids: ["1", "2", "3"],
  documents: ["Document 1", "Document 2", "Document 3"],
});

// Query documents
const results = await collection.query({
  queryTexts: ["Sample query"],
  nResults: 2,
});
```

## Configuration

Set your Voyage AI API key as an environment variable:

```bash
export VOYAGE_API_KEY=your-api-key
```

Get your API key from [Voyage AI](https://www.voyageai.com/). Keys that start with `al-` use the MongoDB Atlas host (`https://ai.mongodb.com/v1`), all other keys use `https://api.voyageai.com/v1`. The `voyageai` SDK (version 0.6.1 or newer) picks the host for you.

## Configuration Options

- **apiKey**: Your Voyage AI API key (or set via environment variable)
- **apiKeyEnvVar**: Environment variable name for API key (default: `VOYAGE_API_KEY`)
- **modelName**: Model to use for embeddings (required)
- **inputType**: `document` or `query` (default: none). Contextualized models embed documents when it is not set
- **truncation**: Whether to truncate inputs that are longer than the context length (default: `true`)
- **outputDimension**: `256`, `512`, `1024` or `2048` for the models that support several dimensions (default: the model default)

## Supported Models

| Model | Context length | Default dimension | Max tokens per request |
|---|---|---|---|
| `voyage-4-large` | 32K | 1024 | 120K |
| `voyage-4` | 32K | 1024 | 320K |
| `voyage-4-lite` | 32K | 1024 | 1M |
| `voyage-code-4` | 32K | 1024 | not documented |
| `voyage-3-large` | 32K | 1024 | 120K |
| `voyage-3.5` | 32K | 1024 | 320K |
| `voyage-3.5-lite` | 32K | 1024 | 1M |
| `voyage-code-3` | 32K | 1024 | 120K |
| `voyage-finance-2` | 32K | 1024 | 120K |
| `voyage-law-2` | 16K | 1024 | 120K |

The first eight models support the `outputDimension` values above. The contextualized models `voyage-context-4` and `voyage-context-3` are supported too: each input is one document that is chunked on the server side, so a document has to fit in one chunk of 32K tokens. Older models such as `voyage-large-2` still work.

Check the [Voyage AI documentation](https://docs.voyageai.com/docs/embeddings) for the complete list of available models and their specifications.

## Batching

Requests are split by the number of tokens (counted with the `voyageai` SDK) and by the limit of 1000 inputs per request. The embeddings are returned in the order of the inputs. The SDK tokenizer loads the tokenizer of the model from the Hugging Face Hub through `@huggingface/transformers`, which is why it is a dependency of this package. If the tokenizer cannot be loaded, `generate` fails with that error.

## Features

- **State-of-the-Art Quality**: High-performance embedding models optimized for retrieval
- **Domain-Specific Models**: Specialized models for code, legal, and other domains
- **Efficient**: Competitive pricing and fast inference times
