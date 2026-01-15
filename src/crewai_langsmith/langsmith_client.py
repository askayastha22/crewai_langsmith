import logging
from functools import cache

from langsmith.integrations.otel import OtelSpanProcessor
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from openinference.instrumentation.crewai import CrewAIInstrumentor
from openinference.instrumentation.openai import OpenAIInstrumentor
from azure.ai.inference.tracing import AIInferenceInstrumentor
from azure.core.settings import settings

@cache
def get_langsmith_client():
    """
    Returns a LangSmith client instance, instrumenting libraries on the first call.
    The lru_cache decorator ensures this function is executed only once.
    """

    # Get or create tracer provider
    try:
        tracer_provider = trace.get_tracer_provider()
        if not isinstance(tracer_provider, TracerProvider):
            tracer_provider = TracerProvider()
            trace.set_tracer_provider(tracer_provider)

        # Add OtelSpanProcessor to the tracer provider
        tracer_provider.add_span_processor(OtelSpanProcessor())

        # Enable Azure SDK tracing
        settings.tracing_implementation = "opentelemetry"

        # Instrument CrewAI, OpenAI, and Azure AI Inference
        CrewAIInstrumentor().instrument()
        OpenAIInstrumentor().instrument()
        AIInferenceInstrumentor().instrument()
        print("LangSmith client is authenticated and ready!")
        print(tracer_provider)

        return tracer_provider
    except Exception as e:
        logging.error(f"Error initializing LangSmith client: {e}")

    return None
