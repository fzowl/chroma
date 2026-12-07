import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  jest,
} from "@jest/globals";
import {
  CONTEXTUALIZED_CHUNK_SIZE,
  VoyageAIEmbeddingFunction,
  splitIntoBatches,
} from "./index";
import packageJson from "../package.json";

type Recorded = { url: string; headers: Record<string, string>; body: any };

describe("splitIntoBatches", () => {
  it("respects the token limit", () => {
    expect(splitIntoBatches([40, 40, 40, 10], 100)).toEqual([
      [0, 2],
      [2, 4],
    ]);
    // exactly at the limit still fits
    expect(splitIntoBatches([50, 50, 1], 100)).toEqual([
      [0, 2],
      [2, 3],
    ]);
  });

  it("sends an oversized input alone", () => {
    expect(splitIntoBatches([10, 500, 10], 100)).toEqual([
      [0, 1],
      [1, 2],
      [2, 3],
    ]);
  });

  it("caps the input count and handles no inputs", () => {
    expect(splitIntoBatches(new Array(2500).fill(1), null)).toEqual([
      [0, 1000],
      [1000, 2000],
      [2000, 2500],
    ]);
    expect(splitIntoBatches([], 100)).toEqual([]);
  });
});

describe("Voyage AI requests", () => {
  const originalKey = process.env.VOYAGE_API_KEY;
  let requests: Recorded[];
  let respond: (request: Recorded) => { status: number; json: unknown };

  beforeEach(() => {
    process.env.VOYAGE_API_KEY = "pa-test";
    requests = [];
    respond = (request) => ({
      status: 200,
      json: {
        object: "list",
        data: request.body.input
          ? request.body.input.map((text: string, index: number) => ({
              object: "embedding",
              // the text is the token count, so the vectors show the order
              embedding: [Number(text) || 0, 0],
              index,
            }))
          : [],
        model: request.body.model,
        usage: { total_tokens: 1 },
      },
    });
    jest.spyOn(globalThis, "fetch").mockImplementation((async (
      url: any,
      init: any,
    ) => {
      const request = {
        url: String(url),
        headers: (() => {
          const headers: Record<string, string> = {};
          new Headers(init.headers).forEach((value, key) => {
            headers[key] = value;
          });
          return headers;
        })(),
        body: JSON.parse(init.body),
      };
      requests.push(request);
      const { status, json } = respond(request);
      return new Response(JSON.stringify(json), {
        status,
        headers: { "content-type": "application/json" },
      });
    }) as typeof fetch);
  });

  afterEach(() => {
    jest.restoreAllMocks();
    if (originalKey === undefined) {
      delete process.env.VOYAGE_API_KEY;
    } else {
      process.env.VOYAGE_API_KEY = originalKey;
    }
  });

  it("identifies chroma and the model in the headers", async () => {
    const embedder = new VoyageAIEmbeddingFunction({
      modelName: "voyage-4-lite",
    });
    await embedder.generate(["1"]);
    expect(requests[0].body.model).toBe("voyage-4-lite");
    expect(requests[0].headers["x-voyage-model"]).toBe("voyage-4-lite");
    expect(requests[0].headers["x-voyage-wrapper"]).toBe(
      `chroma/${packageJson.version}`,
    );
    expect(requests[0].headers["user-agent"]).toMatch(/^voyageai-/);
  });

  it("forwards the configured options", async () => {
    const embedder = new VoyageAIEmbeddingFunction({
      modelName: "voyage-4-lite",
      inputType: "query",
      truncation: false,
      outputDimension: 256,
    });
    await embedder.generate(["1"]);
    expect(requests[0].body).toMatchObject({
      input_type: "query",
      truncation: false,
      output_dimension: 256,
    });

    requests.length = 0;
    await new VoyageAIEmbeddingFunction({
      modelName: "voyage-4-lite",
    }).generate(["1"]);
    expect(requests[0].body).not.toHaveProperty("output_dimension");
    expect(requests[0].body).not.toHaveProperty("input_type");
  });

  it("round trips the output dimension through the config", () => {
    const config = new VoyageAIEmbeddingFunction({
      modelName: "voyage-4",
      outputDimension: 512,
    }).getConfig();
    expect(config.output_dimension).toBe(512);
    expect(() =>
      VoyageAIEmbeddingFunction.validateConfig(config),
    ).not.toThrow();
    expect(
      VoyageAIEmbeddingFunction.buildFromConfig(config).getConfig(),
    ).toEqual(config);
    expect(
      new VoyageAIEmbeddingFunction({ modelName: "voyage-4" }).getConfig(),
    ).not.toHaveProperty("output_dimension");
  });

  it("rejects a change of the output dimension", () => {
    const embedder = new VoyageAIEmbeddingFunction({
      modelName: "voyage-4",
      outputDimension: 256,
    });
    expect(() =>
      embedder.validateConfigUpdate({
        ...embedder.getConfig(),
        output_dimension: 512,
      }),
    ).toThrow("Output dimension");
    const { output_dimension, ...withoutDimension } = embedder.getConfig();
    expect(() => embedder.validateConfigUpdate(withoutDimension)).toThrow(
      "Output dimension",
    );
    expect(() =>
      embedder.validateConfigUpdate(embedder.getConfig()),
    ).not.toThrow();
  });

  it("rejects unsupported options", () => {
    expect(
      () =>
        new VoyageAIEmbeddingFunction({
          modelName: "voyage-4",
          inputType: "search",
        }),
    ).toThrow("inputType");
    expect(
      () =>
        new VoyageAIEmbeddingFunction({
          modelName: "voyage-4",
          outputDimension: 100,
        }),
    ).toThrow("outputDimension");
  });

  it("does not count tokens for voyage-code-4", async () => {
    const embedder = new VoyageAIEmbeddingFunction({
      modelName: "voyage-code-4",
    });
    const tokenize = jest.spyOn((embedder as any).client, "tokenize");
    await embedder.generate(["500000", "500000"]);
    expect(tokenize).not.toHaveBeenCalled();
    expect(requests).toHaveLength(1);
  });

  it("splits requests by tokens and keeps the input order", async () => {
    const embedder = new VoyageAIEmbeddingFunction({
      modelName: "voyage-4-large",
    });
    // each text is its own token count: at most 120k tokens per request
    jest.spyOn((embedder as any).client, "tokenize").mockImplementation((async (
      texts: string[],
    ) =>
      texts.map((text) => ({
        ids: new Array(Number(text)).fill(0),
      }))) as any);
    const texts = ["70000", "70000", "50000", "60000", "60000", "1"];
    const embeddings = await embedder.generate(texts);
    expect(requests.map((request) => request.body.input)).toEqual([
      ["70000"],
      ["70000", "50000"],
      ["60000", "60000"],
      ["1"],
    ]);
    expect(embeddings.map((embedding) => embedding[0])).toEqual(
      texts.map(Number),
    );
  });

  it("sends contextualized documents with auto-chunking", async () => {
    respond = (request) => ({
      status: 200,
      json: {
        object: "list",
        data: request.body.inputs.map((_: unknown, index: number) => ({
          object: "list",
          index,
          data: [
            { object: "embedding", embedding: [1, 2], index: 0, text: "t" },
          ],
        })),
        model: request.body.model,
        usage: { total_tokens: 1 },
      },
    });
    const embedder = new VoyageAIEmbeddingFunction({
      modelName: "voyage-context-4",
    });
    await embedder.generate(["doc one", "doc two"]);
    expect(requests[0].url).toMatch(/contextualizedembeddings$/);
    expect(requests[0].body).toMatchObject({
      // the SDK wraps each document string of a flat list into its own group
      inputs: [["doc one"], ["doc two"]],
      input_type: "document",
      enable_auto_chunking: true,
      chunk_size: CONTEXTUALIZED_CHUNK_SIZE,
    });
    expect(requests[0].headers["x-voyage-model"]).toBe("voyage-context-4");

    await embedder.generateForQueries(["what is it"]);
    expect(requests[1].body.inputs).toEqual([["what is it"]]);
    expect(requests[1].body.input_type).toBe("query");
    expect(requests[1].body).not.toHaveProperty("enable_auto_chunking");
    expect(requests[1].body).not.toHaveProperty("chunk_size");
  });

  it("rejects a contextualized document that was split into chunks", async () => {
    respond = (request) => ({
      status: 200,
      json: {
        object: "list",
        data: [
          {
            object: "list",
            index: 0,
            data: [
              { object: "embedding", embedding: [1], index: 0, text: "a" },
              { object: "embedding", embedding: [2], index: 1, text: "b" },
            ],
          },
        ],
        model: request.body.model,
        usage: { total_tokens: 1 },
      },
    });
    const embedder = new VoyageAIEmbeddingFunction({
      modelName: "voyage-context-4",
    });
    await expect(embedder.generate(["too long"])).rejects.toThrow(
      "split into 2 chunks",
    );
  });

  it("surfaces the detail of an API error", async () => {
    respond = () => ({
      status: 400,
      json: { detail: "Model voyage-nope is not supported." },
    });
    const embedder = new VoyageAIEmbeddingFunction({
      modelName: "voyage-nope",
    });
    await expect(embedder.generate(["1"])).rejects.toThrow(
      "Voyage AI API error (status 400): Model voyage-nope is not supported.",
    );
  });
});
