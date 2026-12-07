import {
  ChromaValueError,
  EmbeddingFunction,
  EmbeddingFunctionSpace,
  registerEmbeddingFunction,
} from "chromadb";
import { validateConfigSchema } from "@chroma-core/ai-embeddings-common";
import { VoyageAIClient } from "voyageai";
import packageJson from "../package.json";

const NAME = "voyageai";

/** Models served by the contextualized embeddings endpoint. */
export const CONTEXTUALIZED_MODELS = ["voyage-context-4", "voyage-context-3"];

/** `input_type` values accepted by the Voyage API. */
export const INPUT_TYPES = ["document", "query"];

/** `output_dimension` values accepted by the Matryoshka models. */
export const OUTPUT_DIMENSIONS = [256, 512, 1024, 2048];

/** A single request may carry at most this many inputs. */
export const MAX_INPUTS_PER_REQUEST = 1000;

/** The largest chunk, in tokens, the contextualized models accept. */
export const CONTEXTUALIZED_CHUNK_SIZE = 32_000;

const TOKENS_PER_REQUEST_DEFAULT = 120_000;

/**
 * Total tokens allowed in one request, by model. `null` means the Voyage docs do
 * not state a limit, so only the input count limit applies. Models that are not
 * listed use the default of 120K tokens.
 */
export const TOKENS_PER_REQUEST: Record<string, number | null> = {
  "voyage-4-lite": 1_000_000,
  "voyage-3.5-lite": 1_000_000,
  "voyage-4": 320_000,
  "voyage-3.5": 320_000,
  "voyage-code-4": null,
};

export function tokensPerRequest(modelName: string): number | null {
  return modelName in TOKENS_PER_REQUEST
    ? TOKENS_PER_REQUEST[modelName]
    : TOKENS_PER_REQUEST_DEFAULT;
}

/**
 * Split inputs into consecutive `[start, end)` ranges that each fit one request.
 *
 * A range holds at most `maxInputs` inputs and at most `maxTokens` tokens in
 * total. An input that is larger than `maxTokens` on its own is sent alone, the
 * API then applies its per-input truncation rules.
 */
export function splitIntoBatches(
  tokenCounts: number[],
  maxTokens: number | null,
  maxInputs: number = MAX_INPUTS_PER_REQUEST,
): Array<[number, number]> {
  const batches: Array<[number, number]> = [];
  let start = 0;
  let batchTokens = 0;
  tokenCounts.forEach((count, index) => {
    const overTokens = maxTokens !== null && batchTokens + count > maxTokens;
    if (index > start && (overTokens || index - start >= maxInputs)) {
      batches.push([start, index]);
      start = index;
      batchTokens = 0;
    }
    batchTokens += count;
  });
  if (start < tokenCounts.length) {
    batches.push([start, tokenCounts.length]);
  }
  return batches;
}

/**
 * The Voyage API reports errors as `{"detail": "<text>"}`. Surface that text
 * instead of the raw response body.
 */
function withErrorDetail(error: unknown): unknown {
  const { statusCode, body } = error as { statusCode?: number; body?: any };
  if (typeof body?.detail !== "string") {
    return error;
  }
  const status = statusCode !== undefined ? ` (status ${statusCode})` : "";
  return new Error(`Voyage AI API error${status}: ${body.detail}`);
}

export interface VoyageAIConfig {
  api_key_env_var: string;
  model_name: string;
  input_type?: string;
  truncation: boolean;
  output_dimension?: number;
}

export interface VoyageAIArgs {
  modelName: string;
  apiKeyEnvVar?: string;
  apiKey?: string;
  inputType?: string;
  truncation?: boolean;
  outputDimension?: number;
}

export class VoyageAIEmbeddingFunction implements EmbeddingFunction {
  public readonly name = NAME;
  private readonly apiKeyEnvVar: string;
  private readonly modelName: string;
  private readonly inputType?: string;
  private readonly truncation: boolean;
  private readonly outputDimension?: number;
  private client: VoyageAIClient;

  constructor(args: VoyageAIArgs) {
    const {
      apiKeyEnvVar = "VOYAGE_API_KEY",
      modelName,
      inputType,
      truncation,
      outputDimension,
    } = args;

    if (inputType !== undefined && !INPUT_TYPES.includes(inputType)) {
      throw new ChromaValueError(
        `inputType must be 'document' or 'query', got '${inputType}'.`,
      );
    }
    if (
      outputDimension !== undefined &&
      !OUTPUT_DIMENSIONS.includes(outputDimension)
    ) {
      throw new ChromaValueError(
        `outputDimension must be one of ${OUTPUT_DIMENSIONS.join(", ")}, got ${outputDimension}.`,
      );
    }

    const apiKey = args.apiKey || process.env[apiKeyEnvVar];

    if (!apiKey) {
      console.warn(
        `Voyage API key is not set. Please provide it in the constructor or set the environment variable ${apiKeyEnvVar}.`,
      );
    }

    this.modelName = modelName;
    this.apiKeyEnvVar = apiKeyEnvVar;
    this.inputType = inputType;
    this.truncation = truncation !== undefined ? truncation : true;
    this.outputDimension = outputDimension;
    this.client = new VoyageAIClient({ apiKey });
    this.client.appendClientMetadata({
      name: "chroma",
      version: packageJson.version,
    });
  }

  public async generate(texts: string[]): Promise<number[][]> {
    if (CONTEXTUALIZED_MODELS.includes(this.modelName)) {
      return this.embedContextualized(texts, this.inputType ?? "document");
    }
    return this.embedTexts(texts);
  }

  /**
   * Contextualized models need a query request for queries, the other models
   * behave as `generate`.
   */
  public async generateForQueries(texts: string[]): Promise<number[][]> {
    if (CONTEXTUALIZED_MODELS.includes(this.modelName)) {
      return this.embedContextualized(texts, "query");
    }
    return this.embedTexts(texts);
  }

  private async batches(texts: string[]): Promise<Array<[number, number]>> {
    const maxTokens = tokensPerRequest(this.modelName);
    if (texts.length <= 1 || maxTokens === null) {
      // Nothing to balance, only the input count limit applies.
      return splitIntoBatches(
        texts.map(() => 0),
        null,
      );
    }
    const tokenized = await this.client.tokenize(texts, this.modelName);
    return splitIntoBatches(
      tokenized.map((result) => result.ids.length),
      maxTokens,
    );
  }

  private async embedTexts(texts: string[]): Promise<number[][]> {
    const embeddings: number[][] = [];
    for (const [start, end] of await this.batches(texts)) {
      const response = await this.client
        .embed({
          input: texts.slice(start, end),
          model: this.modelName,
          inputType: this.inputType as "document" | "query" | undefined,
          truncation: this.truncation,
          outputDimension: this.outputDimension,
        })
        .catch((error: unknown) => {
          throw withErrorDetail(error);
        });

      if (!response.data || !response.data.every((e) => e !== undefined)) {
        throw new Error("Failed to generate Voyage AI embeddings");
      }
      embeddings.push(...response.data.map((e) => e.embedding!));
    }
    return embeddings;
  }

  private async embedContextualized(
    texts: string[],
    inputType: string,
  ): Promise<number[][]> {
    const embeddings: number[][] = [];
    for (const [start, end] of await this.batches(texts)) {
      const batch = texts.slice(start, end);
      const isDocument = inputType === "document";
      const response = await this.client
        .contextualizedEmbed({
          // Auto-chunking takes one string per document and only works for
          // documents, the API rejects it for queries.
          inputs: isDocument ? batch : batch.map((text) => [text]),
          model: this.modelName,
          inputType: inputType as "document" | "query",
          outputDimension: this.outputDimension,
          ...(isDocument
            ? {
                enableAutoChunking: true,
                chunkSize: CONTEXTUALIZED_CHUNK_SIZE,
              }
            : {}),
        })
        .catch((error: unknown) => {
          throw withErrorDetail(error);
        });

      const results = [...response.results].sort((a, b) => a.index - b.index);
      if (results.length !== batch.length) {
        throw new Error("Failed to generate Voyage AI embeddings");
      }
      results.forEach((result, offset) => {
        if (result.embeddings.length !== 1) {
          throw new ChromaValueError(
            `Input ${start + offset} was split into ${result.embeddings.length} chunks, but one embedding per input is required. Documents must fit in ${CONTEXTUALIZED_CHUNK_SIZE} tokens.`,
          );
        }
        embeddings.push(result.embeddings[0]);
      });
    }
    return embeddings;
  }

  public static buildFromConfig(
    config: VoyageAIConfig,
  ): VoyageAIEmbeddingFunction {
    return new VoyageAIEmbeddingFunction({
      modelName: config.model_name,
      apiKeyEnvVar: config.api_key_env_var,
      inputType: config.input_type,
      truncation: config.truncation,
      outputDimension: config.output_dimension,
    });
  }

  public defaultSpace(): EmbeddingFunctionSpace {
    return "cosine";
  }

  public supportedSpaces(): EmbeddingFunctionSpace[] {
    return ["cosine", "l2", "ip"];
  }

  public getConfig(): VoyageAIConfig {
    return {
      api_key_env_var: this.apiKeyEnvVar,
      model_name: this.modelName,
      input_type: this.inputType,
      truncation: this.truncation,
      ...(this.outputDimension !== undefined
        ? { output_dimension: this.outputDimension }
        : {}),
    };
  }

  public validateConfigUpdate(newConfig: Record<string, any>): void {
    if (this.getConfig().model_name !== newConfig.model_name) {
      throw new ChromaValueError("Model name cannot be updated");
    }
    if (this.getConfig().output_dimension !== newConfig.output_dimension) {
      throw new ChromaValueError("Output dimension cannot be updated");
    }
  }

  public static validateConfig(config: VoyageAIConfig): void {
    validateConfigSchema(config, NAME);
  }
}

registerEmbeddingFunction(NAME, VoyageAIEmbeddingFunction);
