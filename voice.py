# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "strands-agents[bidi,bidi-aec,bidi-google,bidi-io,bidi-openai,bidi-pyaudio] @ git+https://github.com/pgrayy/strands-harness-sdk@bidi-voice-test#subdirectory=strands-py",
# ]
# ///
"""Talk to a bidi model with a weather tool. Type or speak. Say goodbye or press Ctrl+C to quit.

Usage: uv run voice.py nova|gemini|openai
"""

import asyncio
import sys

from strands import ToolContext, tool
from strands.bidi import BidiAgent
from strands.bidi.io import AudioIO, ConsoleIO
from strands.bidi.models import BedrockNovaSonicModel, GoogleGeminiLiveModel, OpenAIRealtimeModel

MODELS = {
    "nova": lambda: BedrockNovaSonicModel(model_id="amazon.nova-2-5-sonic", region="us-east-1"),
    "gemini": lambda: GoogleGeminiLiveModel(model_id="gemini-3.8-live"),
    "openai": lambda: OpenAIRealtimeModel(model_id="gpt-realtime-2.1", transcription_model_id="gpt-4o-transcribe"),
}


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"It is 72°F and sunny in {city}."


@tool(context=True)
def end_conversation(tool_context: ToolContext[BidiAgent]) -> str:
    """End the conversation when the user says goodbye or asks to stop."""
    tool_context.agent.cancel()
    return "Ending the conversation."


async def main(name: str) -> None:
    agent = BidiAgent(
        model=MODELS[name](),
        tools=[get_weather, end_conversation],
        system_prompt=(
            "You are a friendly voice assistant. Keep replies short. "
            "When the user says goodbye, call end_conversation."
        ),
    )
    console_io = ConsoleIO(placeholder="Type or speak…")
    audio_io = AudioIO(console=console_io, audio_processor=True)
    await agent.run(inputs=[console_io.input(), audio_io.input()], outputs=[audio_io.output()])


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in MODELS:
        sys.exit(__doc__)
    asyncio.run(main(sys.argv[1]))
