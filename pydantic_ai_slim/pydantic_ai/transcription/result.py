from dataclasses import KW_ONLY, dataclass, field
from datetime import datetime
from typing import Any, Literal

from genai_prices import types as genai_types

from pydantic_ai._genai_prices import calculate_price_for_usage
from pydantic_ai._utils import now_utc as _now_utc
from pydantic_ai.messages import BinaryContent, SpeechPart, SpeechTimestamp
from pydantic_ai.usage import RequestUsage


@dataclass
class TranscriptionResult:
    """The result of a transcription operation.

    Example:
    ```python
    from pydantic_ai import BinaryContent, Transcriber

    transcriber = Transcriber('openai:gpt-transcribe')


    async def main():
        audio = BinaryContent(data=b'...', media_type='audio/ogg')
        result = await transcriber.transcribe(audio, settings={'languages': ['en']})
        print(result.text)
        #> Hi, I'd like to book a table for two tonight at seven.
        print(result.model_name)
        #> gpt-transcribe
    ```
    """

    text: str
    """The full transcribed text."""

    _: KW_ONLY

    model_name: str
    """The name of the model that produced the transcript (may differ from the requested model when the provider resolves an alias such as a `-latest` id to a specific snapshot)."""

    provider_name: str
    """The name of the provider (e.g. `'openai'`)."""

    language: str | None = None
    """Primary detected or reported language normalized to ISO-639-1 / BCP-47 when mappable (e.g. `'en'`, `'en-US'`, `'yue'`), if available.

    Provider language names (like `'english'`) and three-letter ISO-639-3 codes with an ISO-639-1 equivalent
    (like `'eng'`) are normalized to canonical lowercase ISO-639-1, `'auto'` maps to `None`, and
    ISO-639-3-only or region-tagged values pass through unchanged. The raw provider value is preserved in
    `provider_details` when returned by the provider.
    """

    timestamps: list[SpeechTimestamp] = field(default_factory=list[SpeechTimestamp])
    """Timed spans of the transcript, if the provider returned them.

    Each entry is a [`SpeechTimestamp`][pydantic_ai.messages.SpeechTimestamp] carrying millisecond offsets,
    a `'segment'` or `'word'` granularity, and an optional
    [`speaker_id`][pydantic_ai.messages.SpeechTimestamp.speaker_id] when diarization is enabled. Empty when
    the provider or requested settings don't produce timestamps.
    """

    timestamp: datetime = field(default_factory=_now_utc)
    """When the transcription request was made."""

    usage: RequestUsage = field(default_factory=RequestUsage)
    """Usage statistics for this request.

    Token-billed models report `input_tokens`, `output_tokens` and `input_audio_tokens`; models billed by
    audio duration report billed audio-seconds in `audio_seconds` (for multichannel billing, `duration * channels`).
    """

    provider_details: dict[str, Any] | None = None
    """Provider-specific details from the response, such as language probabilities or extra metadata."""

    provider_response_id: str | None = None
    """Unique identifier for this response from the provider, if available."""

    provider_url: str | None = None
    """Provider API URL, if available."""

    def cost(self) -> genai_types.PriceCalculation:
        """Calculate the cost of the transcription request.

        Uses [`genai-prices`](https://github.com/pydantic/genai-prices) for pricing data, which covers
        both models billed by audio duration (like `gpt-transcribe`) and token-billed models.

        Returns:
            A price calculation object with `total_price`, `input_price`, and other cost details.

        Raises:
            ValueError: If `model_name` is empty or the response omitted usage (`usage.unmeasured_requests` is non-zero).
            LookupError: If pricing data is not available for this model/provider.
        """
        if not self.model_name:
            raise ValueError('Model name is required to calculate price')
        if self.usage.unmeasured_requests:
            raise ValueError(
                'Cannot calculate the price of a response that omitted usage information '
                '(`usage.unmeasured_requests` is non-zero)'
            )
        return calculate_price_for_usage(
            self.usage,
            model_name=self.model_name,
            provider_api_url=self.provider_url,
            provider_name=self.provider_name,
            genai_request_timestamp=self.timestamp,
            price_context=self.provider_details,
        )

    def to_speech_part(
        self,
        *,
        audio: BinaryContent | None = None,
        speaker: Literal['user', 'assistant'] = 'user',
    ) -> SpeechPart:
        """Convert this transcription result into a [`SpeechPart`][pydantic_ai.messages.SpeechPart] for message history."""
        provider_details = dict(self.provider_details) if self.provider_details is not None else None
        if self.provider_response_id is not None:
            provider_details = {'response_id': self.provider_response_id, **(provider_details or {})}
        return SpeechPart(
            speaker=speaker,
            transcript=self.text,
            audio=audio,
            timestamps=list(self.timestamps) or None,
            # Leave id unset: provider_response_id is a request id, not a replayable conversation item id.
            provider_name=self.provider_name or None,
            provider_details=provider_details,
        )
