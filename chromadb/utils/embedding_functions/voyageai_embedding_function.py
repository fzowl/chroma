from chromadb.api.types import (
    Embeddable,
    EmbeddingFunction,
    Embeddings,
    Space,
)
from chromadb.utils.embedding_functions.schemas import validate_config_schema
from typing import List, Dict, Any, Optional, Sequence, Tuple, Union, cast
import os
import numpy as np
import warnings

# Models served by Voyage AI by MongoDB that need a dedicated endpoint.
CONTEXTUALIZED_MODELS = frozenset({"voyage-context-4", "voyage-context-3"})
MULTIMODAL_MODELS = frozenset({"voyage-multimodal-3.5", "voyage-multimodal-3"})

# Model used when the caller does not pass `model_name`. Kept for backwards
# compatibility; passing a model explicitly is recommended.
DEFAULT_MODEL_NAME = "voyage-large-2"

# `input_type` values accepted by the Voyage API.
INPUT_TYPES = frozenset({"document", "query"})

# `output_dimension` values accepted by the Matryoshka models.
OUTPUT_DIMENSIONS = frozenset({256, 512, 1024, 2048})

# A single request may carry at most this many inputs.
MAX_INPUTS_PER_REQUEST = 1000

# Total tokens allowed in one request, by model. `None` means the Voyage docs do
# not state a limit, so only the input count limit applies.
TOKENS_PER_REQUEST_LITE = 1_000_000
TOKENS_PER_REQUEST_MID = 320_000
TOKENS_PER_REQUEST_DEFAULT = 120_000
TOKENS_PER_REQUEST_MULTIMODAL = 320_000
TOKENS_PER_REQUEST: Dict[str, Optional[int]] = {
    "voyage-4-lite": TOKENS_PER_REQUEST_LITE,
    "voyage-3.5-lite": TOKENS_PER_REQUEST_LITE,
    "voyage-4": TOKENS_PER_REQUEST_MID,
    "voyage-3.5": TOKENS_PER_REQUEST_MID,
    "voyage-code-4": None,
    "voyage-multimodal-3.5": TOKENS_PER_REQUEST_MULTIMODAL,
    "voyage-multimodal-3": TOKENS_PER_REQUEST_MULTIMODAL,
}

# Contextualized embeddings: one document per input, the API chunks it server
# side. 32k tokens is the largest chunk the models accept.
CONTEXTUALIZED_CHUNK_SIZE = 32_000

MIN_SDK_VERSION = "0.6.1"


def tokens_per_request(model_name: str) -> Optional[int]:
    """Total tokens one request may carry for `model_name`, `None` if unlimited."""
    return TOKENS_PER_REQUEST.get(model_name, TOKENS_PER_REQUEST_DEFAULT)


def split_into_batches(
    token_counts: Sequence[int],
    max_tokens: Optional[int],
    max_inputs: int = MAX_INPUTS_PER_REQUEST,
) -> List[Tuple[int, int]]:
    """
    Split inputs into consecutive `(start, end)` ranges that each fit one request.

    A range holds at most `max_inputs` inputs and at most `max_tokens` tokens in
    total. An input that is larger than `max_tokens` on its own is sent alone, the
    API then applies its per-input truncation rules.
    """
    batches: List[Tuple[int, int]] = []
    start = 0
    batch_tokens = 0
    for index, count in enumerate(token_counts):
        batch_is_empty = index == start
        over_tokens = max_tokens is not None and batch_tokens + count > max_tokens
        if not batch_is_empty and (over_tokens or index - start >= max_inputs):
            batches.append((start, index))
            start = index
            batch_tokens = 0
        batch_tokens += count
    if start < len(token_counts):
        batches.append((start, len(token_counts)))
    return batches


class VoyageAIEmbeddingFunction(EmbeddingFunction[Embeddable]):
    """
    This class is used to generate embeddings for a list of texts using the
    Voyage AI by MongoDB API. Multimodal models also accept images.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        api_key_env_var: str = "CHROMA_VOYAGE_API_KEY",
        input_type: Optional[str] = None,
        truncation: bool = True,
        output_dimension: Optional[int] = None,
    ):
        """
        Initialize the VoyageAIEmbeddingFunction.

        Args:
            api_key_env_var (str, optional): Environment variable name that contains your API key for the Voyage AI API.
                Defaults to "CHROMA_VOYAGE_API_KEY".
            model_name (str, optional): The name of the model to use. Text models,
                the `voyage-context-*` contextualized models and the
                `voyage-multimodal-*` multimodal models are supported. If it is
                not passed, "voyage-large-2" is used and a DeprecationWarning is
                emitted: pass a model explicitly.
            api_key (str, optional): API key for the Voyage AI API. If not provided, will look for it in the environment variable.
            input_type (str, optional): "document" or "query". Defaults to None.
                Contextualized models embed documents when it is None.
            truncation (bool): Whether to truncate the input text.
                Defaults to True.
            output_dimension (int, optional): Number of dimensions of the embeddings:
                256, 512, 1024 or 2048, for the models that support it. Defaults to
                None, which sends no value so the model default applies.
        """
        try:
            import voyageai
        except ImportError:
            raise ValueError(
                "The voyageai python package is not installed. "
                f'Please install it with `pip install "voyageai>={MIN_SDK_VERSION}"`'
            )

        if api_key is not None:
            warnings.warn(
                "Direct api_key configuration will not be persisted. "
                "Please use environment variables via api_key_env_var for persistent storage.",
                DeprecationWarning,
            )

        if model_name is None:
            warnings.warn(
                f"No model_name was passed, defaulting to '{DEFAULT_MODEL_NAME}'. "
                "Pass model_name explicitly: the default will be removed in a "
                "future version.",
                DeprecationWarning,
                stacklevel=2,
            )
            model_name = DEFAULT_MODEL_NAME

        if input_type is not None and input_type not in INPUT_TYPES:
            raise ValueError(
                f"input_type must be 'document' or 'query', got '{input_type}'."
            )
        if output_dimension is not None and output_dimension not in OUTPUT_DIMENSIONS:
            raise ValueError(
                f"output_dimension must be one of {sorted(OUTPUT_DIMENSIONS)}, "
                f"got {output_dimension}."
            )

        if os.getenv("VOYAGE_API_KEY") is not None:
            self.api_key_env_var = "VOYAGE_API_KEY"
        else:
            self.api_key_env_var = api_key_env_var

        self.api_key = api_key or os.getenv(self.api_key_env_var)
        if not self.api_key:
            raise ValueError(
                f"The {self.api_key_env_var} environment variable is not set."
            )

        self.model_name = model_name
        self.input_type = input_type
        self.truncation = truncation
        self.output_dimension = output_dimension
        self._client = voyageai.Client(api_key=self.api_key)

        if not hasattr(self._client, "append_client_metadata"):
            raise ValueError(
                f"voyageai>={MIN_SDK_VERSION} is required, please upgrade it with "
                f'`pip install -U "voyageai>={MIN_SDK_VERSION}"`'
            )
        import chromadb

        self._client.append_client_metadata("chroma", chromadb.__version__)

    def __call__(self, input: Embeddable) -> Embeddings:
        """
        Generate embeddings for the given documents (or images, for multimodal models).

        Args:
            input: Documents or images to generate embeddings for.

        Returns:
            Embeddings for the inputs, in the order of the inputs.
        """
        if self.model_name in CONTEXTUALIZED_MODELS:
            return self._embed_contextualized(
                self._texts(input), self.input_type or "document"
            )
        return self._embed(input)

    def embed_query(self, input: Embeddable) -> Embeddings:
        """
        Generate embeddings for queries. Contextualized models need a query
        request for queries, the other models behave as in `__call__`.
        """
        if self.model_name in CONTEXTUALIZED_MODELS:
            return self._embed_contextualized(self._texts(input), "query")
        return self._embed(input)

    def _embed(self, input: Embeddable) -> Embeddings:
        if self.model_name in MULTIMODAL_MODELS:
            return self._embed_multimodal(input)
        return self._embed_texts(self._texts(input))

    def _texts(self, input: Embeddable) -> List[str]:
        """Check that the input is a flat list of strings."""
        for item in input:
            if not isinstance(item, str):
                raise ValueError(
                    f"Model '{self.model_name}' only embeds a flat list of strings, "
                    f"got {type(item).__name__}. Images need a "
                    f"voyage-multimodal model, and every document must be one string."
                )
        return cast(List[str], list(input))

    def _batches(self, texts: List[str]) -> List[Tuple[int, int]]:
        """Split texts into requests that fit the limits of the model."""
        max_tokens = tokens_per_request(self.model_name)
        if len(texts) <= 1 or max_tokens is None:
            # Nothing to balance, only the input count limit applies.
            return split_into_batches([0] * len(texts), None)
        token_counts = [
            len(tokens)
            for tokens in self._client.tokenize(texts, model=self.model_name)
        ]
        return split_into_batches(token_counts, max_tokens)

    def _embed_texts(self, texts: List[str]) -> Embeddings:
        embeddings: List[Any] = []
        for start, end in self._batches(texts):
            kwargs: Dict[str, Any] = {}
            if self.output_dimension is not None:
                kwargs["output_dimension"] = self.output_dimension
            result = self._client.embed(
                texts=texts[start:end],
                model=self.model_name,
                input_type=self.input_type,
                truncation=self.truncation,
                **kwargs,
            )
            embeddings.extend(result.embeddings)
        return [np.array(embedding, dtype=np.float32) for embedding in embeddings]

    def _embed_contextualized(self, texts: List[str], input_type: str) -> Embeddings:
        embeddings: List[Any] = []
        for start, end in self._batches(texts):
            batch = texts[start:end]
            kwargs: Dict[str, Any] = {}
            if self.output_dimension is not None:
                kwargs["output_dimension"] = self.output_dimension
            if input_type == "document":
                # Auto-chunking takes one string per document and only works for
                # documents, the API rejects it for queries.
                kwargs["enable_auto_chunking"] = True
                kwargs["chunk_size"] = CONTEXTUALIZED_CHUNK_SIZE
                inputs: Union[List[str], List[List[str]]] = batch
            else:
                inputs = [[text] for text in batch]
            result = self._client.contextualized_embed(
                inputs=inputs,
                model=self.model_name,
                input_type=input_type,
                **kwargs,
            )
            for offset, document in enumerate(result.results):
                if len(document.embeddings) != 1:
                    raise ValueError(
                        f"Input {start + offset} was split into "
                        f"{len(document.embeddings)} chunks, but one embedding per "
                        f"input is required. Documents must fit in "
                        f"{CONTEXTUALIZED_CHUNK_SIZE} tokens."
                    )
                embeddings.append(document.embeddings[0])
        return [np.array(embedding, dtype=np.float32) for embedding in embeddings]

    def _embed_multimodal(self, input: Embeddable) -> Embeddings:
        items = [[self._multimodal_item(item)] for item in input]
        if len(items) <= 1:
            # Nothing to balance.
            token_counts = [0] * len(items)
        else:
            # Text and images are counted by the SDK, one item at a time.
            token_counts = [
                self._client.count_usage([item], model=self.model_name)["total_tokens"]
                for item in items
            ]
        embeddings: List[Any] = []
        for start, end in split_into_batches(
            token_counts, tokens_per_request(self.model_name)
        ):
            kwargs: Dict[str, Any] = {}
            if self.output_dimension is not None:
                kwargs["output_dimension"] = self.output_dimension
            result = self._client.multimodal_embed(
                inputs=items[start:end],
                model=self.model_name,
                input_type=self.input_type,
                truncation=self.truncation,
                **kwargs,
            )
            embeddings.extend(result.embeddings)
        return [np.array(embedding, dtype=np.float32) for embedding in embeddings]

    @staticmethod
    def _multimodal_item(item: Any) -> Any:
        if isinstance(item, str):
            return item
        if isinstance(item, np.ndarray):
            try:
                from PIL import Image
            except ImportError:
                raise ValueError(
                    "The PIL python package is not installed. Please install it with `pip install pillow`"
                )
            return Image.fromarray(item.astype(np.uint8))
        raise ValueError(
            f"Multimodal models embed strings and images, got {type(item).__name__}."
        )

    @staticmethod
    def name() -> str:
        return "voyageai"

    def default_space(self) -> Space:
        return "cosine"

    def supported_spaces(self) -> List[Space]:
        return ["cosine", "l2", "ip"]

    @staticmethod
    def build_from_config(config: Dict[str, Any]) -> "EmbeddingFunction[Embeddable]":
        api_key_env_var = config.get("api_key_env_var")
        model_name = config.get("model_name")
        input_type = config.get("input_type")
        truncation = config.get("truncation")
        output_dimension = config.get("output_dimension")

        if api_key_env_var is None or model_name is None:
            assert False, "This code should not be reached"

        return VoyageAIEmbeddingFunction(
            api_key_env_var=api_key_env_var,
            model_name=model_name,
            input_type=input_type,
            truncation=truncation if truncation is not None else True,
            output_dimension=output_dimension,
        )

    def get_config(self) -> Dict[str, Any]:
        config: Dict[str, Any] = {
            "api_key_env_var": self.api_key_env_var,
            "model_name": self.model_name,
            "input_type": self.input_type,
            "truncation": self.truncation,
        }
        if self.output_dimension is not None:
            config["output_dimension"] = self.output_dimension
        return config

    def validate_config_update(
        self, old_config: Dict[str, Any], new_config: Dict[str, Any]
    ) -> None:
        if "model_name" in new_config:
            raise ValueError(
                "The model name cannot be changed after the embedding function has been initialized."
            )
        if old_config.get("output_dimension") != new_config.get("output_dimension"):
            raise ValueError(
                "The output dimension cannot be changed after the embedding function has been initialized."
            )

    @staticmethod
    def validate_config(config: Dict[str, Any]) -> None:
        """
        Validate the configuration using the JSON schema.

        Args:
            config: Configuration to validate

        Raises:
            ValidationError: If the configuration does not match the schema
        """
        validate_config_schema(config, "voyageai")
